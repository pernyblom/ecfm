"""Evaluate the same fixed checkpoints on FRED and on paired counterfactual scenes."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from .fit import model_for, predict, distance, histories
from .formats import FORMATS, SEEDS, base, encode, transform, source_paths, cache_images
from .intervene import masks, cycling, permute_counts
from .prepare import OUT, FIELDS
from ..models.kalman_filter import ConfiguredBoxKalmanFilter
from ..models.kalman_residual import last_four_constant_velocity_forecast

VARIANTS = ("full", "body", "blades", "empty", "phase", "fixed", "slow", "fast", "left", "right")
SHUFFLE = ("log_stack", "peak_stack", "cstr3_fixed")
PROBE = ("slow", "fast", "left", "right")


def load_models(out, cfg, name, seeds=SEEDS):
    models = []
    for seed in seeds:
        model = model_for(cfg, name)
        ckpt = torch.load(out/"fits"/f"{name}_{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        models.append(model.eval())
    return models


def iou(pred, truth):
    def corners(x):
        return x[..., :2]-x[..., 2:]/2, x[..., :2]+x[..., 2:]/2
    p0, p1 = corners(pred)
    t0, t1 = corners(truth)
    inter = (torch.minimum(p1, t1)-torch.maximum(p0, t0)).clamp_min(0).prod(-1)
    union = pred[..., 2:].prod(-1)+truth[..., 2:].prod(-1)-inter
    return (inter/union.clamp_min(1.e-12)).mean(-1)


@torch.no_grad()
def ensemble(models, data, x, records=None, key=None, features=False):
    preds, pooled = [], []
    for model in models:
        if features:
            chunks = []
            hook = model.encoders[model.representations[0]].register_forward_hook(
                lambda module, args, output: chunks.append(output.pooled))
        preds.append(predict(model, data, x))
        if features:
            hook.remove()
            pooled.append(torch.cat(chunks))
    pred = torch.stack(preds)
    if records is not None:
        records[key+"_seeds"] = distance(pred[:, :, -1], data[3][:, -1]).T.cpu().numpy()
    if features:
        records[key+"_features"] = torch.cat(pooled, dim=1).cpu().numpy()
    return pred.mean(0)


def score(records, key, pred, truth):
    error = distance(pred, truth)
    records[key+"_ade"] = error.mean(-1).cpu().numpy()
    records[key+"_fde"] = error[:, -1].cpu().numpy()
    records[key+"_iou"] = iou(pred, truth).cpu().numpy()
    records[key+"_xy"] = pred[:, -1, :2].cpu().numpy()*[1280, 720]


def real_masks(path, subset, past):
    rng = np.random.default_rng(907+int(path.stem))
    with np.load(path) as a:
        events, offsets = a["events"], a["offsets"]
        pairs = [masks(events[offsets[i]:offsets[i+1]], past[i, -1], rng) for i in subset]
    mask, stats = map(np.stack, zip(*pairs))
    assert np.array_equal(stats[:, 3], stats[:, 4])
    return torch.as_tensor(mask, device="cuda"), stats


@torch.no_grad()
def evaluate_recording(out, path, models, cfg):
    dest = out/"real"/path.name
    if dest.exists():
        return
    cache_images(path)
    with np.load(path) as a:
        meta = {k: a[k] for k in FIELDS}
        n = len(a["ends"])
        records = dict(ends=a["ends"], track=a["track"], folder=np.full(n, int(path.stem)),
                       event_count=np.diff(a["offsets"]),
                       width=meta["past_boxes"][:, -1, 2]*1280)
    data = histories(meta, cfg)
    truth = data[3]
    kalman = ConfiguredBoxKalmanFilter(cfg["kalman"]).cuda()
    score(records, "kalman", kalman(*data[:3]), truth)
    score(records, "last4", last_four_constant_velocity_forecast(*data[:3]), truth)
    y = ensemble(models["boxes"], data, None, records, "boxes")
    score(records, "boxes", y, truth)

    subset = np.sort(np.random.default_rng(300+int(path.stem)).choice(n, min(n, 384), replace=False))
    mask, records["stats"] = real_masks(path, subset, meta["past_boxes"])
    records["subset"] = subset
    sub = [v[subset] for v in data]
    for name in FORMATS:
        array = np.load(out/"images"/"test"/f"{path.stem}_{base(name)}.npy")
        x = transform(torch.as_tensor(array, device="cuda").float(), name)
        x = x.contiguous(memory_format=torch.channels_last)
        pred = ensemble(models[name], data, x, records, name)
        score(records, name, pred, truth)
        variants = dict(blank=torch.zeros_like(x[subset]), cycle=x[subset].masked_fill(mask[:, :1], 0),
                        control=x[subset].masked_fill(mask[:, 1:], 0))
        if name in SHUFFLE:
            shuffled = permute_counts(x[subset].cpu().numpy(), name, np.random.default_rng(600+int(path.stem)))
            variants["shuffle"] = torch.from_numpy(shuffled).cuda()
        for kind, modified in variants.items():
            alt = ensemble(models[name], sub, modified)
            records[f"{name}_{kind}_move"] = distance(alt[:, -1], pred[subset, -1]).cpu().numpy()
            records[f"{name}_{kind}_cost"] = (distance(alt[:, -1], truth[subset, -1]) -
                                              distance(pred[subset, -1], truth[subset, -1])).cpu().numpy()
        del variants, array, x
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, **records)
    tmp.replace(dest)


@torch.no_grad()
def evaluate_scenes(out, paths, models, cfg):
    scenes = []
    for p in paths:
        with np.load(p) as f:
            scenes.append({k: f[k] for k in (*FIELDS, *VARIANTS, "target")})
    data = histories({k: np.stack([s[k] for s in scenes]) for k in FIELDS}, cfg)
    records = dict(scene=np.array([int(p.stem) for p in paths]), target=np.array([s["target"] for s in scenes]))
    score(records, "boxes", ensemble(models["boxes"], data, None), data[3])
    complete = {}
    for key in VARIANTS:
        print(key, flush=True)
        records[key+"_count"] = np.array([len(s[key]) for s in scenes])
        records[key+"_cycle"] = np.array([cycling(s[key]).sum() for s in scenes])
        for rep in ("event_stack", "cstr3_fixed", "time_surface"):
            raw = np.stack([encode(s[key], rep) for s in scenes]).astype(np.float16)
            if key == "full":
                complete[rep] = raw.copy()
            elif key in ("body", "blades"):
                records[key+"_input_l1_"+rep] = np.abs(raw.astype(float)-complete[rep]).sum((1, 2, 3))
            for name in FORMATS:
                if base(name) != rep:
                    continue
                x = transform(torch.as_tensor(raw, device="cuda").float(), name)
                x = x.contiguous(memory_format=torch.channels_last)
                prefix = name+"_"+key
                pred = ensemble(models[name], data, x, records, prefix, features=key in PROBE)
                score(records, prefix, pred, data[3])
    np.savez(out/"simulation.npz", **records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--replay-root", type=Path, help="Parent of the replay directory")
    parser.add_argument("--mode", choices=["real", "replay", "both"], default="both")
    args = parser.parse_args()
    out = args.out
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cfg = yaml.safe_load((out/"config.yaml").read_text())
    models = {name: load_models(out, cfg, name) for name in ("boxes", *FORMATS)}
    if args.mode in ("replay", "both"):
        evaluate_scenes(out, source_paths(args.replay_root or out, "replay"), models, cfg)
    if args.mode in ("real", "both"):
        (out/"real").mkdir(exist_ok=True)
        start = time.monotonic()
        for path in source_paths(out, "test"):
            evaluate_recording(out, path, models, cfg)
            print(path.stem, round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    main()

"""Matched single-branch ResNet18 Kalman residual fits with CUDA graph replay."""
import argparse
import copy
import json
from pathlib import Path
import time

import torch
import yaml
import numpy as np
from torch.nn.functional import smooth_l1_loss

from ..models.factory import build_model
from ..models.kalman_filter import ConfiguredBoxKalmanFilter
from .formats import FORMATS, SEEDS, base, cache_images, images, metadata, source_paths
from .prepare import OUT, FIELDS


def model_for(cfg, name):
    cfg = copy.deepcopy(cfg)
    rep = base(name)
    cfg["data"].update(representations=[] if name == "boxes" else [rep], cstr_max_count=20.)
    cfg["data"]["image_sizes"][rep] = [1280, 720]
    return build_model(cfg, torch.device("cuda")).to(memory_format=torch.channels_last)


def histories(meta, cfg):
    batch = [torch.as_tensor(meta[k], device="cuda") for k in FIELDS]
    kalman = ConfiguredBoxKalmanFilter(cfg["kalman"]).cuda()
    filtered = [kalman.filter_history(x, t) for x, t in zip(batch[0].split(2048), batch[1].split(2048))]
    return batch + [torch.cat(parts) for parts in zip(*filtered)]


def forward(model, batch, x):
    inputs = {} if x is None else {model.representations[0]: x}
    return model(inputs, *batch[:3], filtered_history=tuple(batch[4:]))


def distance(pred, truth):
    return ((pred[..., :2]-truth[..., :2])*pred.new_tensor([1280, 720])).norm(dim=-1)


@torch.no_grad()
def predict(model, data, x, size=640):
    model.eval()
    preds = []
    for i in range(0, len(data[0]), size):
        sel = slice(i, min(i+size, len(data[0])))
        preds.append(forward(model, [v[sel] for v in data], None if x is None else x[sel]))
    return torch.cat(preds)


def train_one(out, cfg, name, seed, train, val, train_x, val_x, epochs, batch_size):
    start = time.monotonic()
    torch.manual_seed(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    model = model_for(cfg, name)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True, capturable=True)
    static = [torch.empty_like(v[:batch_size]) for v in train]
    x = None if train_x is None else torch.empty_like(train_x[:batch_size])
    assert len(train[0]) % batch_size == 0

    def step():
        opt.zero_grad(set_to_none=True)
        loss = smooth_l1_loss(forward(model, static, x), static[3], beta=.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        opt.step()
        return loss.detach()

    graph = None
    best, rows = float("inf"), []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train[0]), device="cuda", generator=generator)
        losses = []
        for i, index in enumerate(order.split(batch_size)):
            for buf, v in zip(static, train):
                torch.index_select(v, 0, index, out=buf)
            if x is not None:
                x.copy_(train_x[index])
            if graph is None and i < 4:
                losses.append(step())
            else:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        loss = step()
                graph.replay()
                losses.append(loss.clone())
        y = predict(model, val, val_x)
        metric = smooth_l1_loss(y, val[3], beta=.05).item()
        fde = distance(y[:, -1], val[3][:, -1]).mean().item()
        row = dict(name=name, seed=seed, epoch=epoch+1, train=torch.stack(losses).mean().item(),
                   validation=metric, fde=fde, elapsed=round(time.monotonic()-start, 1))
        print(row, flush=True)
        rows.append(row)
        if not np.isfinite(metric):
            raise RuntimeError(row)
        if metric < best:
            best = metric
            torch.save(dict(model=model.state_dict(), row=row), out/f"{name}_{seed}.pt")
    (out/f"{name}_{seed}.json").write_text(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--formats", nargs="+", default=["boxes", *FORMATS], choices=["boxes", *FORMATS])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=160)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cfg = yaml.safe_load((args.out/"config.yaml").read_text())
    output = args.out / ("smoke" if args.smoke else "fits")
    output.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        splits = ("train", "train" if args.smoke else "train_eval")
        data = []
        for split in splits:
            meta = metadata(args.out, split)
            if not args.smoke:
                assert len(meta["folder"]) == cfg["data"][f"max_samples_{split}"]
            for path in source_paths(args.out, split):
                cache_images(path)
            data.append(histories(meta, cfg))
        if args.smoke:
            data = [[v[:1600] for v in d] for d in data]
        for name in args.formats:
            xs = [images(args.out, split, name) for split in splits]
            for seed in args.seeds:
                if not args.smoke and (output/f"{name}_{seed}.json").exists():
                    continue
                train_one(output, cfg, name, seed, *data, *xs, args.epochs, args.batch)
            del xs


if __name__ == "__main__":
    main()

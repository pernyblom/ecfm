"""Spatial sensitivity of the ensemble endpoint using overlapping patch deletion."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

from .prepare import OUT, SIZE, FIELDS
from .formats import FORMATS, base, encode, transform, source_paths
from .fit import histories
from .evaluate import load_models, ensemble
from .intervene import cycling
from .summarize import REPORT

LABELS = ["Log counts", "Binary stack", "CSTR3 fixed", "CSTR2", "Time surface", "Peak counts"]


def png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, "PNG")
    return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()


def display(x):
    # Display gain only. Values used for inference remain unaltered.
    rgb = np.sqrt(np.clip(x.transpose(1, 2, 0), 0, 1))
    return np.rint(12+243*rgb).astype(np.uint8)


def examples(out):
    """Use one real window per recording, chosen before seeing model outputs."""
    for p in source_paths(out, "real"):
        with np.load(p) as result, np.load(out/"test"/p.name) as a:
            # Prefer visible activity. Choose closest to the 75th percentile
            # of active ROI pixels among the intervention subset.
            active = result["stats"][:, 0]
            idx = result["subset"][np.argmin(abs(active-np.quantile(active, .75)))]
            lo, hi = a["offsets"][idx:idx+2]
            events = a["events"][lo:hi]
            title = f"FRED {p.stem} / track {a['track'][idx]} / {a['ends'][idx]/1e6:.3f} s"
            yield title, {k: a[k][idx] for k in FIELDS}, events, {}
    with np.load(out/"simulation.npz") as sim:
        selected = []
        for target in np.unique(sim["target"]):
            ids = np.where(sim["target"] == target)[0]
            # Three input-defined strata per airframe.
            order = ids[np.argsort(sim["blades_count"][ids], kind="stable")]
            selected.extend(order[round((len(ids)-1)*q)] for q in (.5, .8, .95))
        for idx in selected:
            scene = sim["scene"][idx]
            with np.load(out/"replay"/f"{scene}.npz") as a:
                title = f"Replay {scene} / {a['target'].item().replace('_proxy', '')}"
                yield title, {k: a[k] for k in FIELDS}, a["full"], {k: a[k] for k in ("body", "blades")}


def patches():
    keep = np.ones((226, 1, SIZE, SIZE), bool)
    for i in range(225):
        y, x = divmod(i, 15)
        keep[1+i, :, 4*y:4*y+8, 4*x:4*x+8] = False
    return torch.from_numpy(keep)


@torch.no_grad()
def effects(models, batch, x, keep, replacement=None):
    if replacement is None:
        replacement = 0.
    masked = torch.where(keep, x, replacement).contiguous(memory_format=torch.channels_last)
    y = ensemble(models, batch, masked)
    error = (y[:, -1, :2]-batch[3][:, -1, :2]).cpu().numpy()*[1280, 720]
    movement = np.linalg.norm(error[1:]-error[0], axis=1)
    fde = np.linalg.norm(error, axis=1)
    maps = np.stack([movement, fde[1:]-fde[0]]).reshape(2, 15, 15)
    values = dict(shift=maps[0].round(2).ravel().tolist(), cost=maps[1].round(2).ravel().tolist())
    return maps, round(fde[0], 2), values


@torch.no_grad()
def build(out):
    cfg = yaml.safe_load((out/"config.yaml").read_text())
    models = {n: load_models(out, cfg, n) for n in FORMATS}
    keep = patches().cuda()
    cases, raw = [], []
    for title, meta, events, components in examples(out):
        batch = histories({k: v[None] for k, v in meta.items()}, cfg)
        batch = [v.expand(len(keep), *v.shape[1:]) for v in batch]
        row = dict(title=title, count=len(events), cycles=int(cycling(events).sum()), models=[], references=[])
        for key, e in {"All events": events, **components}.items():
            img = np.log1p(encode(e, "event_stack"))/np.log(21)
            row["references"].append([key, png(display(img))])
        maps, images = [], []
        for name in FORMATS:
            arr = encode(events, base(name)).astype(np.float16)
            x = transform(torch.from_numpy(arr).float(), name)
            img = display(x.numpy())
            images.append(img)
            x = x.cuda()
            heat, fde, blank = effects(models[name], batch, x, keep)
            maps.append(heat)
            entry = dict(name=name, image=png(img), fde=fde, blank=blank)
            for key, e in components.items():
                arr = encode(e, base(name)).astype(np.float16)
                replacement = transform(torch.from_numpy(arr).cuda().float(), name)
                _, _, entry[key] = effects(models[name], batch, x, keep, replacement)
            row["models"].append(entry)
        raw.append((np.stack(images), np.stack(maps)))
        cases.append(row)
        print(title, flush=True)
    (out/"gallery.json").write_text(json.dumps(cases, separators=(",", ":")))
    np.savez_compressed(out/"maps.npz", images=np.stack([r[0] for r in raw]), maps=np.stack([r[1] for r in raw]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if not args.render_only:
        build(args.out)
    args.report.mkdir(exist_ok=True, parents=True)
    template = Path(__file__).with_name("gallery.html").read_text(encoding="utf-8")
    page = template.replace("/*CASES*/", (args.out/"gallery.json").read_text())
    (args.report/"heatmaps.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()

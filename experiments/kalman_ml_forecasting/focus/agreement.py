"""Compare spatial agreement across formats with variation across training seeds."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import yaml

from .evaluate import load_models
from .fit import histories
from .formats import FORMATS, SEEDS, base, encode, transform
from .heatmaps import examples, effects, patches
from .prepare import OUT
from .summarize import Bootstrap, REPORT


def correlations(a, b):
    """Mean map correlation per recording across distinct initialization pairs."""
    return np.mean([(x*y).sum(-1) for i, x in enumerate(a) for j, y in enumerate(b) if i != j], axis=0)


def compare(maps, report):
    # Shape [format, seed, recording, 15, 15].
    x = maps.reshape(*maps.shape[:3], -1)
    x = x - x.mean(-1, keepdims=True)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    keep = (norms > 1e-6).all((0, 1, 3))
    bs = Bootstrap(np.flatnonzero(keep))
    normalized = x[:, :, keep] / norms[:, :, keep]
    within = []
    for name, a in zip(FORMATS, normalized):
        within.append(correlations(a, a))
        bs.add(name, "within", within[-1])
    for i, j in combinations(range(len(FORMATS)), 2):
        name = FORMATS[i]+"-"+FORMATS[j]
        cross = correlations(normalized[i], normalized[j])
        bs.add(name, "between", cross)
        bs.add(name, "within_minus_between", (within[i]+within[j])/2-cross)
    bs.save(report/"agreement.csv")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cfg = yaml.safe_load((args.out/"config.yaml").read_text())
    models = {n: load_models(args.out, cfg, n) for n in FORMATS}
    keep = patches().cuda()
    maps = []
    for title, meta, events, components in examples(args.out):
        if components:
            break
        batch = histories({k: v[None] for k, v in meta.items()}, cfg)
        batch = [v.expand(len(keep), *v.shape[1:]) for v in batch]
        row = []
        for name in FORMATS:
            arr = encode(events, base(name)).astype(np.float16)
            x = transform(torch.from_numpy(arr).float(), name).cuda()
            row.append([effects([model], batch, x, keep)[0][0] for model in models[name]])
        maps.append(row)
        print(title, flush=True)
    maps = np.stack(maps, axis=2)
    assert maps.shape == (len(FORMATS), len(SEEDS), 47, 15, 15)
    np.save(args.out/"seed_maps.npy", maps)
    compare(maps, args.report)


if __name__ == "__main__":
    main()

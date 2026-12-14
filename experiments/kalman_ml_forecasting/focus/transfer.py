"""Compare the archived V15 events and new renders at the identical box anchors."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
import yaml

from ecfm.utils.evt3_index import IndexedRawReader
from .prepare import OUT, DURATION, FIELDS, crop
from .evaluate import load_models, histories, ensemble, distance
from .formats import FORMATS, base, encode, transform, source_paths, SEEDS
from .summarize import Bootstrap, REPORT, write


def archived(root, path):
    with np.load(path) as a:
        records = {k: a[k] for k in FIELDS}
        center = a["past_boxes"][-1]
        end = round(float(a["past_times_s"][-1])*1.e6)
    raw = IndexedRawReader(root/path.stem/"Event/events.raw").read_window(end-DURATION, end)
    return records, crop(raw, center, end)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    out = args.out
    root = Path(yaml.safe_load((out/"synthetic/config.yaml").read_text())["data"]["labels_root"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    paths = source_paths(out, "replay")
    meta, events = zip(*(archived(root, p) for p in paths))
    bs = Bootstrap([int(p.stem) for p in paths])
    rows = []
    for cohort, directory in [("real", out), ("synthetic", out/"synthetic")]:
        cfg = yaml.safe_load((directory/"config.yaml").read_text())
        data = histories({k: np.stack([m[k] for m in meta]) for k in FIELDS}, cfg)
        with np.load(directory/"simulation.npz") as sim:
            assert np.array_equal(sim["scene"], [int(p.stem) for p in paths])
            for name in ("boxes", *FORMATS):
                models = load_models(directory, cfg, name)
                x = None
                if name != "boxes":
                    raw = np.stack([encode(e, base(name)) for e in events]).astype(np.float16)
                    x = transform(torch.tensor(raw, device="cuda").float(), name).contiguous(
                        memory_format=torch.channels_last)
                pred = ensemble(models, data, x)
                error = distance(pred[:, -1], data[3][:, -1]).cpu().numpy()
                key = name if name == "boxes" else name+"_full"
                fresh = sim[key+"_fde"]
                bs.add(cohort+"_"+name, "archived", error)
                bs.add(cohort+"_"+name, "replay", fresh)
                bs.add(cohort+"_"+name, "change", fresh-error)
                bs.add(cohort+"_"+name, "replay_vs_boxes", fresh-sim["boxes_fde"])
                bs.add(cohort+"_"+name, "archived_vs_boxes", error-sim["boxes_fde"])
                if cohort == "synthetic":
                    for i, seed in enumerate(SEEDS):
                        epochs = json.loads((directory/"fits"/f"{name}_{seed}.json").read_text())
                        best = min(epochs, key=lambda row: row["validation"])
                        rows.append(dict(model=name, seed=seed, epoch=best["epoch"], val_loss=best["validation"],
                                         val_fde=best["fde"]))
                print(cohort, name, error.mean(), fresh.mean(), flush=True)
                del models
    bs.save(args.report/"transfer.csv")
    write(args.report/"synthetic/seeds.csv", rows)


if __name__ == "__main__":
    main()

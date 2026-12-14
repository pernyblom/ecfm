"""Paired, cluster-resampled uncertainty; keep folds and training seeds fixed."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import yaml

from .prepare import OUT
from .formats import FORMATS, SEEDS, source_paths
from .evaluate import SHUFFLE

REPORT = Path(__file__).parent / "results"
PAIRS = [("log_stack", "binary"), ("peak_stack", "binary"), ("cstr3_fixed", "cstr2"),
         ("log_stack", "peak_stack"), ("log_stack", "time_surface")]


class Bootstrap:
    def __init__(self, group, sampling=5000):
        self.groups, self.index = np.unique(group, return_inverse=True)
        n = len(self.groups)
        rng = np.random.default_rng(108)
        self.weights = rng.multinomial(n, np.full(n, 1/n), sampling).astype(float)
        self.count = np.bincount(self.index)
        self.rows = []

    def reduce(self, x):
        sums = np.bincount(self.index, weights=x)
        return x.mean(), (self.weights@sums)/(self.weights@self.count)

    def add(self, name, metric, x, denominator=None):
        value, reps = self.reduce(x)
        if denominator is not None:
            v, r = self.reduce(denominator)
            value, reps = value/v, reps/r
        low, high = np.quantile(reps, [.025, .975])
        self.rows.append(dict(model=name, metric=metric, mean=value, low=low, high=high,
                              n=len(x), groups=len(self.groups)))

    def save(self, path):
        write(path, self.rows)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def real(out, report, original):
    all_rows, subs = [], []
    for path in source_paths(out, "real"):
        with np.load(path) as a:
            full = {k: a[k] for k in a if k.endswith(("_ade", "_fde", "_iou", "_seeds"))
                    or k in ("folder", "width", "event_count")}
            sub = {k: a[k] for k in a if k.endswith(("_move", "_cost")) or k == "stats"}
            sub["folder"] = a["folder"][a["subset"]]
            all_rows.append(full)
            subs.append(sub)
    x = {k: np.concatenate([r[k] for r in all_rows]) for k in all_rows[0]}
    sub = {k: np.concatenate([r[k] for r in subs]) for k in subs[0]}
    assert len(x["folder"]) == 101937 and len(np.unique(x["folder"])) == 47
    cleaned = np.isin(x["folder"], original)
    assert cleaned.sum() == 75975
    names = ("kalman", "last4", "boxes", *FORMATS)
    width = x["width"]
    for label, keep in [("test", np.ones_like(cleaned)), ("cleaned", cleaned), ("converted", ~cleaned),
                        ("nonempty", x["event_count"] > 0),
                        ("small", width < 32), ("medium", (width >= 32) & (width <= 64)), ("large", width > 64)]:
        bs = Bootstrap(x["folder"][keep])
        for name in names:
            for metric in ("ade", "fde", "iou"):
                bs.add(name, metric, x[name+"_"+metric][keep])
            if name in FORMATS:
                bs.add(name, "vs_boxes", (x[name+"_fde"]-x["boxes_fde"])[keep])
        for a, b in PAIRS:
            bs.add(a+"-"+b, "fde", (x[a+"_fde"]-x[b+"_fde"])[keep])
        bs.save(report/f"{label}.csv")

    jackknife = []
    for a, b in PAIRS:
        diff = x[a+"_fde"]-x[b+"_fde"]
        folders = np.unique(x["folder"])
        leave_out = [diff[x["folder"] != f].mean() for f in folders]
        jackknife.append(dict(contrast=a+"-"+b, mean=diff.mean(), min_without_one=min(leave_out),
                              max_without_one=max(leave_out), without_195=diff[x["folder"] != 195].mean(),
                              recording_mean=np.mean([diff[x["folder"] == f].mean() for f in folders])))
    write(report/"sensitivity.csv", jackknife)

    rows = []
    for name in ("boxes", *FORMATS):
        for i, seed in enumerate(SEEDS):
            epochs = json.loads((out/"fits"/f"{name}_{seed}.json").read_text())
            best = min(epochs, key=lambda row: row["validation"])
            rows.append(dict(model=name, seed=seed, epoch=best["epoch"], val_loss=best["validation"],
                             val_fde=best["fde"], test_fde=x[name+"_seeds"][:, i].mean()))
    write(report/"seeds.csv", rows)
    write(report/"recordings.csv", [
        dict(folder=f, n=int((x["folder"] == f).sum()), source="original" if f in original else "converted",
             **{k: x[k+"_fde"][x["folder"] == f].mean() for k in names})
        for f in np.unique(x["folder"])])

    stats = sub["stats"]
    keep = stats[:, 2] >= 8
    print("subset and matched", len(keep), keep.sum(), stats[keep].mean(0))
    bs, matched = Bootstrap(sub["folder"]), Bootstrap(sub["folder"][keep])
    for name in FORMATS:
        for unit in ("move", "cost"):
            bs.add(name, "blank_"+unit, sub[name+"_blank_"+unit])
            if name in SHUFFLE:
                bs.add(name, "shuffle_"+unit, sub[name+"_shuffle_"+unit])
            for kind in ("cycle", "control"):
                matched.add(name, kind+"_"+unit, sub[f"{name}_{kind}_{unit}"][keep])
            matched.add(name, "difference_"+unit,
                        (sub[name+"_cycle_"+unit]-sub[name+"_control_"+unit])[keep])
    for a, b in PAIRS:
        for unit in ("move", "cost"):
            def diff(name):
                return sub[name+"_cycle_"+unit]-sub[name+"_control_"+unit]
            matched.add(a+"-"+b, "difference_"+unit, (diff(a)-diff(b))[keep])
    bs.save(report/"ablations.csv")
    matched.save(report/"matched.csv")


def simulation(out, report):
    with np.load(out/"simulation.npz") as f:
        data = {k: f[k] for k in f if not k.endswith("_features")}
    assert len(data["scene"]) == 450
    summary = Bootstrap(data["scene"])
    # One common subset, based on count changes before representation encoding.
    blade_l1, body_l1 = (data[key+"_input_l1_event_stack"] for key in ("body", "blades"))
    similar = (np.minimum(blade_l1, body_l1) >= 20) & (np.maximum(blade_l1, body_l1) <= 2*np.minimum(blade_l1, body_l1))
    balanced = Bootstrap(data["scene"][similar])
    summary.add("full", "blade_l1", blade_l1)
    summary.add("full", "body_l1", body_l1)
    for key in ("full", "body", "blades", "empty"):
        for metric in ("count", "cycle"):
            summary.add(key, metric, data[key+"_"+metric])
    summary.add("boxes", "fde", data["boxes_fde"])
    metrics = {}
    for name in FORMATS:
        def col(key, metric="xy"):
            return data[f"{name}_{key}_{metric}"]
        def shift(a, b="full"):
            return np.linalg.norm(col(a)-col(b), axis=-1)
        def cost(a):
            return col(a, "fde")-col("full", "fde")
        m = dict(fde=col("full", "fde"), remove_blades=shift("body"), remove_body=shift("blades"),
                 remove_both=shift("empty"), phase=shift("phase"), fixed=shift("fixed"),
                 common=shift("fast", "slow"), side=shift("right", "left"),
                 blade_cost=cost("body"), body_cost=cost("blades"), both_cost=cost("empty"),
                 phase_cost=cost("phase"), fixed_cost=cost("fixed"),
                 fixed_vs_phase=cost("fixed")-cost("phase"), fixed_move_vs_phase=shift("fixed")-shift("phase"),
                 blade_shapley=(cost("body")+cost("empty")-cost("blades"))/2,
                 body_shapley=(cost("blades")+cost("empty")-cost("body"))/2)
        for key, x in m.items():
            summary.add(name, key, x)
            balanced.add(name, key, x[similar])
        balanced.add(name, "blade_body_ratio", m["remove_blades"][similar], m["remove_body"][similar])
        balanced.add(name, "movement_gap", (m["remove_blades"]-m["remove_body"])[similar])
        summary.add(name, "blade_body_ratio", m["remove_blades"], m["remove_body"])
        metrics[name] = m
    for a, b in PAIRS:
        for key in metrics[a]:
            summary.add(a+"-"+b, key, metrics[a][key]-metrics[b][key])
        def relative(name):
            m = metrics[name]
            numerator, num_samples = summary.reduce(m["remove_blades"])
            denominator, den_samples = summary.reduce(m["remove_body"])
            return numerator/denominator, num_samples/den_samples
        left, ls = relative(a)
        right, rs = relative(b)
        value, reps = left-right, ls-rs
        low, high = np.quantile(reps, [.025, .975])
        summary.rows.append(dict(model=a+"-"+b, metric="blade_body_ratio", mean=value, low=low, high=high,
                                 n=len(data["scene"]), groups=len(data["scene"])))
    summary.save(report/"simulation.csv")
    balanced.save(report/"similar_input_change.csv")

    with np.load(out/"rpm.npz") as f:
        assert np.array_equal(f["scene"], data["scene"])
        bs = Bootstrap(f["scene"])
        for task in ("common", "side"):
            for name in (*FORMATS, "unscaled", "spectral"):
                key = f"{task}_{name}"
                bs.add(name, task, f[key])
                bs.add(name, task+"_tie", (f[key] == .5).astype(float))
                if name in FORMATS:
                    bs.add(name, task+"_probe", f[key+"_probe"])
            for a, b in PAIRS:
                for suffix in ("", "_probe"):
                    bs.add(a+"-"+b, task+suffix, f[task+"_"+a+suffix]-f[task+"_"+b+suffix])
        bs.save(report/"rpm.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--simulation-only", action="store_true")
    args = parser.parse_args()
    args.report.mkdir(exist_ok=True, parents=True)

    if not args.simulation_only:
        root = Path(yaml.safe_load((args.out/"config.yaml").read_text())["data"]["labels_root"])
        real(args.out, args.report, [int(p.stem) for p in source_paths(args.out, "test")
                                     if (root/p.stem/"cleaned_tracks.txt").is_file()])
    simulation(args.out, args.report)


if __name__ == "__main__":
    main()

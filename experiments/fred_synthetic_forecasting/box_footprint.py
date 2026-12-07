"""Compare FRED annotation margins with native instantaneous and swept boxes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import yaml

from experiments.kalman_ml_forecasting.train import _build_dataset, _split_train_eval_folders
from .audit import summarize
from .study import validation_dataset


WINDOW_US = 33333


def footprint(events, guide, boxes):
    """Measure a common event cloud against each label on the same anchor."""
    if len(events) < 40 or min(guide[2:]) < 3:
        return {}
    offset = np.abs(events[:, :2] - guide[:2]) / guide[2:]
    core = (offset <= .68).all(axis=1)
    outer = (offset <= 1.32).all(axis=1)
    ring = outer & ~core
    ratio = (core.sum() / 1.36**2) / ((ring.sum() + 1) / (2.64**2 - 1.36**2))
    if core.sum() < 40 or ratio < 4:
        return {}
    activity = events[core, :2]
    lower, upper = np.quantile(activity, [.05, .95], axis=0)
    span = upper - lower
    return {
        key: {
            "box_wh_px": box[2:],
            "support_wh_px": span,
            "support_fraction_of_box_wh": span / box[2:],
            "margin_per_side_px": (box[2:] - span) / 2,
            "fraction_of_core_events_in_box": (np.abs(activity - box[:2]) <= box[2:] / 2).all(axis=1).mean(),
            "signal_to_ring": ratio,
        }
        for key, box in boxes.items()
        if np.isfinite(box).all() and min(box[2:]) >= 3
    }


def aggregate(records):
    return {
        name: {"anchors": len(rows), **{
            key: summarize([row[key] for row in rows]) for key in rows[0]
        }}
        for name, rows in records.items()
        if rows
    }


def indexed(config, training, samples, seed):
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    train, _ = _split_train_eval_folders(cfg)
    dataset = (_build_dataset(cfg, "train", folders_override=train) if training else validation_dataset(cfg))
    source = dataset._indexed_events()
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(dataset), min(len(dataset), samples), replace=False))
    rows = []
    for i in chosen:
        sample = dataset.samples[i]
        folder = sample["folder"]
        end = sample["input_paths"]["event_stack"]["time_us"]
        size = source.sequence_info[folder]
        events = source.events(folder, end - WINDOW_US, end)
        box = sample["past_boxes"][-1] * np.tile((size["width"], size["height"]), 2)
        measure = footprint(events, box, {"annotated": box})
        if measure:
            rows.append(measure["annotated"])
    return {"samples": len(chosen), "counts": aggregate({"annotated": rows})}


def native_box(row):
    for obj in row["objects"]:
        if obj["track_id"] == "vehicle:target":
            return np.asarray(obj["bbox_swept_xywhn"])
    return np.full(4, np.nan)


def native(root, cases, samples_per_case, seed):
    rng = np.random.default_rng(seed)
    results = defaultdict(list)
    for case in cases:
        path = root / "captures" / case
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        rgb = manifest["rgb"]
        scale = np.tile(manifest["camera"]["image_size_px"], 2)
        instant = [json.loads(row) for row in (path / rgb["instant_annotations_path"]).read_text(
            encoding="utf-8").splitlines()]
        swept = [json.loads(row) for row in (path / rgb["annotations_path"]).read_text(
            encoding="utf-8").splitlines()]
        chosen = sorted(rng.choice(np.arange(12, len(instant) - 24), samples_per_case, replace=False))
        with np.load(path / manifest["events"]["path"]) as archive:
            events = archive[manifest["events"].get("array", "events")]
            times = events["t"]
            for i in chosen:
                box = native_box(instant[i]) * scale
                sweep = native_box(swept[i]) * scale
                if not np.isfinite(sweep).all():
                    continue
                end = swept[i]["reference_timestamp_ns"] // 1000
                left, right = np.searchsorted(times, (end - WINDOW_US, end))
                part = events[left:right]
                selected = np.column_stack((part["x"], part["y"]))
                padding = np.array([1., 1., 1.06, 1.20])
                labels = {
                    "instantaneous": box, "padded_instantaneous": box * padding,
                    "swept": sweep, "padded_swept": sweep * padding,
                }
                for name, values in footprint(selected, sweep, labels).items():
                    results[name].append(values)
    return {"cases": cases, "samples": len(cases) * samples_per_case, "counts": aggregate(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--native", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--samples", type=int, default=360)
    parser.add_argument("--seed", type=int, default=5928)
    parser.add_argument("--cases", nargs="+", default=["lateral_wide", "lateral_tele", "lateral_near",
                        "vertical_wide", "axial_wide", "turn_wide", "turn_far"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (indexed(args.config, args.train, args.samples, args.seed) if args.config
              else native(args.native, args.cases, max(1, args.samples // len(args.cases)), args.seed))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

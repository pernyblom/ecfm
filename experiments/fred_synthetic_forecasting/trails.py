"""Measure event spacing and motion-aligned trail extent from indexed recordings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import yaml

from experiments.kalman_ml_forecasting.train import _build_dataset, _split_train_eval_folders
from .study import validation_dataset


GAP_EDGES_US = np.array([0, 1, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 500, 750,
                         1000, 1500, 2000, 3000, 5000, 10000, 20000, 50000, 100001])


def pixel_gaps(events, sensor_width):
    x, y, t, p = events.T
    address = y * sensor_width + x
    order = np.lexsort((t, address))
    repeated = np.diff(address[order]) == 0
    same_polarity = np.diff(p[order]) == 0
    gaps = np.diff(t[order])
    return {
        "all": gaps[repeated],
        "same_on": gaps[repeated & same_polarity & (p[order][1:] > 0)],
        "same_off": gaps[repeated & same_polarity & (p[order][1:] <= 0)],
        "opposite": gaps[repeated & ~same_polarity],
    }


def temporal_centers(events, target, end_us):
    centers = []
    relative = events[:, 2] - end_us
    edges = np.linspace(-100000, 0, 4)
    for lower, upper in zip(edges, edges[1:]):
        present = target & (relative >= lower) & (relative < upper)
        positive = present & (events[:, 3] > 0)
        negative = present & ~positive
        if min(positive.sum(), negative.sum()) < 8:
            return None
        centers.append((np.median(events[positive, :2], axis=0) + np.median(events[negative, :2], axis=0)) / 2)
    return np.stack(centers)


def trail_window(events, boxes, times_us, width, height):
    """Track event locations relative to the annotated 2D motion of the UAV."""
    events = np.asarray(events, dtype=np.int64)
    if not len(events):
        return {}, {name: np.empty(0, dtype=np.int64) for name in ("all", "same_on", "same_off", "opposite")}
    pixels = boxes * np.tile((width, height), 2)
    at_event = np.stack([np.interp(events[:, 2], times_us, values) for values in pixels.T], axis=1)
    offset = events[:, :2] - at_event[:, :2]
    target_roi = (np.abs(offset) <= .70 * at_event[:, 2:]).all(axis=1)
    near = (np.abs(offset) <= 1.6 * at_event[:, 2:]).all(axis=1)
    gaps = pixel_gaps(events[target_roi], width)
    velocity = (pixels[-1, :2] - pixels[-4, :2]) / ((times_us[-1] - times_us[-4]) / 1e6)
    speed = np.linalg.norm(velocity)
    result = {"events_near": int(near.sum()), "events_target": int(target_roi.sum()),
              "unique_target_pixels": len(np.unique(events[target_roi, 0] + width * events[target_roi, 1])),
              "target_on_fraction": float((events[target_roi, 3] > 0).mean()) if target_roi.any() else None,
              "speed_px_s": float(speed)}
    if speed < 50 or near.sum() < 30:
        return result, gaps
    direction = velocity / speed
    centers = temporal_centers(events, target_roi, times_us[-1])
    result["temporal_motion_valid"] = float(centers is not None)
    if centers is not None:
        step = centers[-1] - centers[0]
        observed_speed = np.linalg.norm(step) / (2 / 30)
        result["temporal_motion_along_speed_ratio"] = float(step @ direction / (speed * 2 / 30))
        result["temporal_motion_alignment"] = float(step @ direction / max(np.linalg.norm(step), 1e-6))
        result["temporal_motion_speed_px_s"] = float(observed_speed)
        result["temporal_motion_second_difference_px"] = float(np.linalg.norm(centers[2] - 2 * centers[1] + centers[0]))
    span = .5 * np.dot(pixels[-1, 2:], np.abs(direction))
    raw_offset = events[:, :2] - pixels[-1, :2]
    corrected = offset @ direction
    raw = raw_offset @ direction
    on = target_roi & (events[:, 3] > 0)
    off = target_roi & (events[:, 3] <= 0)
    if min(on.sum(), off.sum()) >= 10:
        # Taking the midpoint of the two polarities reduces the shift caused
        # by a dark silhouette's leading and trailing edges.
        center = (np.median(corrected[on]) + np.median(corrected[off])) / 2
        result["event_center_offset_along_track_px"] = float(center)
        result["event_center_offset_time_equivalent_ms"] = float(1000 * center / speed)
    for window in (10, 100):
        within = near & (events[:, 2] >= times_us[-1] - window * 1000 - .5)
        if within.sum() < 30:
            continue
        prefix = f"{window}ms"
        result[f"{prefix}_raw_span_px"] = float(np.diff(np.quantile(raw[within], [.05, .95]))[0])
        result[f"{prefix}_aligned_span_px"] = float(np.diff(np.quantile(corrected[within], [.05, .95]))[0])
        for polarity, select in (("on", events[:, 3] > 0), ("off", events[:, 3] <= 0)):
            active = within & select
            if active.sum() < 10:
                continue
            result[f"{prefix}_{polarity}_behind_fraction"] = float((corrected[active] < -span).mean())
            result[f"{prefix}_{polarity}_ahead_fraction"] = float((corrected[active] > span).mean())
    return result, gaps


def aggregate(records, gaps):
    summaries = {}
    keys = sorted({key for row in records for key in row})
    for key in keys:
        values = [row[key] for row in records if row.get(key) is not None]
        if values:
            summaries[key] = {"mean": float(np.mean(values)), "samples": len(values),
                              **dict(zip(("q10", "median", "q90"), np.quantile(values, [.1, .5, .9]).tolist()))}
    lag_summaries = {}
    for key, arrays in gaps.items():
        dt = np.concatenate(arrays)
        positive = dt[dt > 0]
        if not len(dt):
            continue
        lag_summaries[key] = {
            "pairs": len(dt), "zero_us": int((dt == 0).sum()),
            "positive_q001_q01_q05_q50_us": np.quantile(positive, [.001, .01, .05, .5]).tolist()
            if len(positive) else None,
            "histogram": np.histogram(dt, bins=GAP_EDGES_US)[0].tolist(),
            "fraction_below": {threshold: float((dt < threshold).mean()) for threshold in (20, 50, 100, 200, 500)},
        }
    return {"anchors": len(records), "summaries": summaries,
            "gap_edges_us": GAP_EDGES_US.tolist(), "same_pixel_gaps": lag_summaries}


def analyze_indexed(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_folders, _ = _split_train_eval_folders(cfg)
    dataset = (_build_dataset(cfg, "train", folders_override=train_folders)
               if args.train else validation_dataset(cfg))
    rng = np.random.default_rng(args.seed)
    indices = sorted(rng.choice(len(dataset), min(args.samples, len(dataset)), replace=False))
    reader = dataset._indexed_events()
    records, gaps = [], defaultdict(list)
    folder_short = defaultdict(lambda: [0, 0])
    for i in indices:
        row = dataset.samples[i]
        folder = row["folder"]
        end = int(row["input_paths"]["event_stack"]["time_us"])
        info = reader.sequence_info[folder]
        events = reader.events(folder, end - 100000, end)
        stats, observed = trail_window(events, row["past_boxes"], row["past_times_s"] * 1e6,
                                      info["width"], info["height"])
        records.append(stats)
        for key, values in observed.items():
            gaps[key].append(values)
        off = observed["same_off"]
        folder_short[folder][0] += int(np.count_nonzero(off <= 2))
        folder_short[folder][1] += len(off)
    result = aggregate(records, gaps)
    result["folders"] = len({dataset.samples[i]["folder"] for i in indices})
    result["same_off_pairs_at_most_2us_by_folder"] = dict(
        sorted(folder_short.items(), key=lambda row: row[1][0], reverse=True)
    )
    return result


def analyze_sweep(path):
    result = {}
    records = defaultdict(list)
    gaps = defaultdict(lambda: defaultdict(list))
    for archive in sorted(path.glob("*.npz")):
        with np.load(archive) as data:
            boxes, times = data["boxes"], data["label_times_us"]
            width, height = data["image_size"].tolist()
            for name in data.files:
                if not name.startswith("events_"):
                    continue
                label = name.removeprefix("events_")
                sequence = data[name]
                for anchor in data["anchor_indices"]:
                    end = times[anchor]
                    first = max(0, anchor - 11)
                    events = sequence[(sequence[:, 2] >= end - 100000) & (sequence[:, 2] < end)]
                    row, lag = trail_window(events, boxes[first:anchor + 1], times[first:anchor + 1], width, height)
                    records[label].append(row)
                    for kind, values in lag.items():
                        gaps[label][kind].append(values)
    for label, rows in records.items():
        result[label] = aggregate(rows, gaps[label])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Event forecasting configuration")
    source.add_argument("--sweep", type=Path, help="Folder produced by trail_capture.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--samples", type=int, default=280)
    parser.add_argument("--seed", type=int, default=5928)
    args = parser.parse_args()
    result = analyze_indexed(args) if args.config else analyze_sweep(args.sweep)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

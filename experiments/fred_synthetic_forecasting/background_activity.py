"""Calibrate peripheral event activity without changing a replay's target observations."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from ecfm.utils.evt3_index import IndexedRawReader
from .mix_capture import resolved_scenario, split_names
from .retime_labels import link_or_copy


def peripheral_sources(events, centers, segment, size, rng, peak_counts):
    width, height = size
    crop_half = np.asarray([33 / 640, 33 / 360])
    lower = centers.min(axis=0) - crop_half
    upper = centers.max(axis=0) + crop_half
    width_height = np.array(size)
    locations = rng.integers(0, width_height, size=(128, 2))
    relative = locations / width_height
    outside = ~((relative >= lower) & (relative <= upper)).all(axis=1)
    occupied = events[:, 1] * width + events[:, 0]
    free = ~np.isin(locations[:, 1] * width + locations[:, 0], np.unique(occupied))
    available = locations[outside & free]
    _, first = np.unique(available, axis=0, return_index=True)
    available = available[np.sort(first)]
    count = int(rng.integers(1, 4))
    point_strength = np.ones(count)
    point_strength[1:] = rng.uniform(.25, .65, count - 1)
    packets = []
    start, stop = segment
    for (x, y), strength in zip(available, point_strength):
        period = max(120., 1e5 / (3 * peak_counts * strength))
        intervals = 100 + rng.gamma(4, (period - 100) / 4, int(2 * (stop - start) / period) + 32)
        times = start + np.cumsum(intervals).astype(np.int64)
        times = times[times < stop]
        polarity = (np.arange(len(times)) + int(rng.integers(2))) % 2
        packets.append(np.column_stack((np.full(len(times), x), np.full(len(times), y), times, polarity)))
    return np.concatenate(packets) if packets else np.empty((0, 4), dtype=np.int64)


def thin_target_bursts(events, observations, size, source_counts, real_counts, rng):
    """Retain complete bursts while adjusting the crop event-count distribution."""
    selected = np.zeros(len(events), dtype=bool)
    centers = observations[:, [2, 3]] + observations[:, [4, 5]] / 2
    counts = []
    crop = np.asarray(size) / (640, 360)
    for row, center in zip(observations[12:-24], centers[12:-24]):
        end = round(row[0] * 1_000_000)
        lo = np.round(center / crop - 32) * crop
        hi = lo + 64 * crop
        within = ((events[:, 2] >= end - 100000) & (events[:, 2] < end) &
                  (events[:, :2] >= lo).all(axis=1) & (events[:, :2] < hi).all(axis=1))
        selected |= within
        counts.append(int(within.sum()))
    if not selected.any():
        return events
    ratio = float(np.interp(np.log1p(np.median(counts)), np.log1p(source_counts), real_counts / source_counts))
    if ratio >= 1.:
        return events

    address = events[:, 1] * size[0] + events[:, 0]
    order = np.lexsort((events[:, 2], address))
    burst_start = np.r_[True, (np.diff(address[order]) != 0) | (np.diff(events[order, 2]) > 3000)]
    burst = np.cumsum(burst_start) - 1
    active = np.bincount(burst, weights=selected[order])
    eligible = np.flatnonzero(active)
    # Short bursts get a higher chance of surviving so single edge crossings remain visible.
    priority = rng.random(len(eligible)) * active[eligible] ** .22
    eligible = eligible[np.argsort(priority)]
    running = active[eligible].cumsum()
    stop = np.searchsorted(running, ratio * running[-1]) + 1
    keep_burst = np.ones(len(active), dtype=bool)
    keep_burst[eligible[stop:]] = False
    keep = np.empty(len(events), dtype=bool)
    keep[order] = keep_burst[burst]
    return events[keep]


def build_sequence(base, output, folder, simulator, seed, quantiles, target_counts):
    simulator_source = str(simulator / "src")
    if simulator_source not in sys.path:
        sys.path.insert(0, simulator_source)
    from uavsim.synthetic_dataset.evt3 import write_evt3

    source = base / folder
    destination = output / folder
    path = source / "Event/events.raw"
    meta = json.loads((path.parent / "capture.json").read_text(encoding="utf-8"))
    end = round(meta["duration_s"] * 1_000_000)
    interval = [round(stamp * 1_000_000) for stamp in meta.get("rendered_segment_s", (0., meta["duration_s"]))]
    reader = IndexedRawReader(path)
    events = reader.read_window(0, end)
    original_count = len(events)
    spec = resolved_scenario(base / "scenarios" / f"{folder}.yaml")
    replay = spec["forecasting_replay"]
    boxes = np.asarray(replay["boxes_cxcywh"])
    frame_times = np.arange(len(boxes)) / replay["label_rate_hz"] * 1_000_000
    boxes = boxes[(frame_times >= interval[0] - 40000) & (frame_times <= interval[1] + 40000)]
    size = (meta["width"], meta["height"])
    observed = np.loadtxt(source / "cleaned_tracks.txt", delimiter=",", ndmin=2)
    observed_xy = (observed[:, 2:4] + observed[:, 4:] / 2) / size
    centers = np.concatenate((boxes[:, :2], observed_xy))
    rng = np.random.default_rng(seed ^ int(folder))
    if target_counts is not None:
        thinning_rng = np.random.default_rng(seed ^ int(folder) ^ 0xD17E)
        events = thin_target_bursts(events, observed, size, *target_counts, thinning_rng)
    peak = float(np.exp(np.interp(rng.random(), [0., .1, .5, .9, 1.], np.log(quantiles))))
    injected = peripheral_sources(events, centers, interval, size, rng, peak)
    combined = np.concatenate((events, injected))
    combined = combined[np.argsort(combined[:, 2], kind="stable")]
    (destination / "Event_YOLO").mkdir(parents=True)
    for label in (source / "Event_YOLO").glob("*.txt"):
        link_or_copy(label, destination / "Event_YOLO" / label.name)
    link_or_copy(source / "cleaned_tracks.txt", destination / "cleaned_tracks.txt")
    (output / "scenarios" / f"{folder}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    (destination / "Event").mkdir()
    write_evt3(destination / "Event/events.raw", combined[:, [0, 1, 3, 2]], meta["width"], meta["height"], end)
    meta.update(events=len(combined), background_activity_events=len(injected),
                target_density_events_removed=original_count - len(events),
                background_activity_max_per_bin=peak, positive_fraction=float(combined[:, 3].mean()) if len(combined) else None)
    (destination / "Event/capture.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return len(injected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--real-peak-audit", type=Path, required=True)
    parser.add_argument("--match-target-density-from", type=Path,
                        help="Synthetic training audit for matching FRED's crop count distribution")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--seed", type=int, default=176114)
    args = parser.parse_args()
    base, output, simulator = (path.resolve() for path in (args.base, args.output, args.simulator))
    if args.workers < 1 or any(n is not None and n < 1 for n in (args.train_limit, args.val_limit)):
        parser.error("Workers and optional split limits must be positive.")
    if output.exists() and any(output.iterdir()):
        parser.error("The output directory must be empty.")
    audit = json.loads(args.real_peak_audit.read_text(encoding="utf-8"))
    if audit["split"] != "train":
        parser.error("Use a sensor peak audit from real training folders.")
    q = audit["events"]["sensor_peaks"]["outside_max_count"]
    quantiles = np.maximum(1., [q["q10"] * .45, q["q10"], q["q50"], q["q90"], q["q90"] * 1.6]).tolist()
    target_counts = None
    if args.match_target_density_from:
        synthetic = json.loads(args.match_target_density_from.read_text(encoding="utf-8"))
        if synthetic["split"] != "train":
            parser.error("Use a target density audit from synthetic training scenarios.")
        target_counts = tuple(np.maximum(1., [report["events"]["events_crop"][key] for key in ("q10", "q50", "q90")])
                              for report in (synthetic, audit))
    (output / "scenarios").mkdir(parents=True)
    splits = output / "dataset_splits"
    splits.mkdir()
    additions = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for split, limit in (("train", args.train_limit), ("val", args.val_limit)):
            folders = [name for name in split_names(base, split)
                       if (base / name / "Event/capture.json").exists()][:limit]
            tasks = [executor.submit(build_sequence, base, output, name, simulator, args.seed, quantiles, target_counts)
                     for name in folders]
            step = max(1, len(tasks) // 10)
            for i, task in enumerate(tasks, 1):
                additions[split] += task.result()
                if i % step == 0 or i == len(tasks):
                    print(f"{split} {i}/{len(tasks)}", flush=True)
            path = base / "dataset_splits" / f"{split}_motion_sources.txt"
            link_or_copy(path, splits / path.name)
            (splits / f"{split}.txt").write_text("".join(f"{name}/\n" for name in folders), encoding="utf-8")
    manifest = {"base": str(base), "real_peak_audit": str(args.real_peak_audit.resolve()),
                "peak_quantiles": quantiles, "added_events": additions, "seed": args.seed}
    if target_counts is not None:
        manifest["target_density_quantiles"] = [counts.tolist() for counts in target_counts]
    (output / "background_activity.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

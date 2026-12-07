"""Summarize box-motion and indexed event distributions on forecasting anchors."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from experiments.kalman_ml_forecasting.train import _build_dataset, _split_train_eval_folders
from experiments.fred_synthetic_forecasting.study import validation_dataset


def summarize(values):
    values = np.asarray(values)
    if not len(values):
        return {}
    return {
        "mean": np.mean(values, axis=0).tolist(),
        "q10": np.quantile(values, .1, axis=0).tolist(),
        "q50": np.quantile(values, .5, axis=0).tolist(),
        "q90": np.quantile(values, .9, axis=0).tolist(),
    }


def box_statistics(samples, frame_size):
    scale = np.tile(frame_size, 2)
    past = np.stack([sample["past_boxes"] for sample in samples]) * scale
    future = np.stack([sample["future_boxes"] for sample in samples]) * scale
    anchor = past[:, -1]
    center = past[..., :2]
    center_diff = np.diff(center, axis=1)
    displacement = future[..., :2] - anchor[:, None, :2]
    dt = np.stack([sample["past_times_s"] for sample in samples])
    future_dt = np.stack([sample["future_times_s"] for sample in samples]) - dt[:, -1:]
    fitting_time = dt[:, -4:] - np.mean(dt[:, -4:], axis=1, keepdims=True)
    velocity = np.sum(fitting_time[..., None] * center[:, -4:], axis=1) / (
        fitting_time**2
    ).sum(axis=1, keepdims=True)
    errors = displacement - velocity[:, None, :] * future_dt[..., None]
    last4 = np.linalg.norm(errors, axis=2)
    edge = (anchor[:, :2] - np.asarray(frame_size) / 2) / np.asarray(frame_size)
    correction = errors[:, -1]
    time = np.concatenate((dt - dt[:, -1:], future_dt), axis=1).astype(np.float64)
    design = np.stack((np.ones_like(time), time, .5 * time**2), axis=-1)
    path = np.concatenate((center, future[..., :2]), axis=1)
    transpose = design.transpose(0, 2, 1)
    fitted_position, fitted_velocity, fitted_acceleration = np.linalg.solve(
        transpose @ design, transpose @ path,
    ).transpose(1, 0, 2)
    return {
        "anchor_cxcywh_px": summarize(anchor),
        "aspect_ratio": summarize(anchor[:, 2] / anchor[:, 3]),
        "history_median_step_px": summarize(np.median(np.linalg.norm(center_diff, axis=2), axis=1)),
        "history_median_curvature_px": summarize(np.median(np.linalg.norm(np.diff(center_diff, axis=1), axis=2), axis=1)),
        "history_median_size_step_px": summarize(np.median(np.linalg.norm(np.diff(past[..., 2:], axis=1), axis=2), axis=1)),
        "last4_speed_px_s": summarize(np.linalg.norm(velocity, axis=1)),
        "displacement_800ms_px": summarize(np.linalg.norm(displacement[:, -1], axis=1)),
        "last4_ade_center_px": summarize(last4.mean(axis=1)),
        "last4_fde_center_px": summarize(last4[:, -1]),
        "position_to_correction_correlation_xy": [
            float(np.corrcoef(edge[:, axis], correction[:, axis])[0, 1]) for axis in (0, 1)
        ],
        "velocity_to_correction_correlation_xy": [
            float(np.corrcoef(velocity[:, axis], correction[:, axis])[0, 1]) for axis in (0, 1)
        ],
        "fitted_acceleration_px_s2": summarize(np.linalg.norm(fitted_acceleration, axis=1)),
        "position_to_acceleration_correlation_xy": [
            float(np.corrcoef(fitted_position[:, axis], fitted_acceleration[:, axis])[0, 1]) for axis in (0, 1)
        ],
        "velocity_to_acceleration_correlation_xy": [
            float(np.corrcoef(fitted_velocity[:, axis], fitted_acceleration[:, axis])[0, 1]) for axis in (0, 1)
        ],
        "future_time_ms": summarize(future_dt[:, -1] * 1000),
    }


def event_statistics(dataset, indices, window_ms, by_width=False, sensor_peaks=False):
    source = dataset._indexed_events()
    counts = []
    widths = []
    peaks = []
    for i in indices:
        sample = dataset.samples[i]
        folder = sample["folder"]
        end = sample["input_paths"]["event_stack"]["time_us"]
        events = source.events(folder, end - round(window_ms * 1000), end)
        info = source.sequence_info[folder]
        width, height = info["width"], info["height"]
        x = events[:, 0] / width
        y = events[:, 1] / height
        cx, cy, w, h = sample["past_boxes"][-1]
        crop = (np.abs(x - cx) < 32 / 640) & (np.abs(y - cy) < 32 / 360)
        inside = (np.abs(x - cx) < w / 2) & (np.abs(y - cy) < h / 2)
        tensor = dataset[i].inputs["event_stack"].numpy()
        widths.append(w * width)
        counts.append([len(events), int(crop.sum()), int(inside.sum()),
                       float((events[:, 3] > 0).mean()) if len(events) else 0.,
                       np.count_nonzero(tensor) / tensor.size, float(tensor.max()),
                       float(tensor.mean()), 1e6 * len(events) / (width * height)])
        if sensor_peaks:
            duration = round(window_ms * 1000)
            time_bin = (events[:, 2] - (end - duration)) * 3 // duration
            address = (events[:, 1] * width + events[:, 0]) * 3 + time_bin
            extent = []
            for selection in (crop, ~crop):
                _, activity = np.unique(address[selection], return_counts=True)
                extent.append(int(activity.max(initial=0)))
            peaks.append((extent[0], extent[1], extent[0] / max(1, *extent)))
    names = ("events_full", "events_crop", "events_in_anchor_box", "on_fraction",
             "stack_occupancy", "stack_peak", "stack_mean", "events_per_megapixel")
    counts = np.asarray(counts)
    result = {name: summarize(col) for name, col in zip(names, counts.T)}
    if sensor_peaks:
        result["sensor_peaks"] = {
            key: summarize(col) for key, col in zip(("crop_max_count", "outside_max_count", "crop_to_global_ratio"),
                                                    np.asarray(peaks).T)
        }
    if by_width:
        result["by_anchor_width_px"] = []
        width = np.asarray(widths)
        for left, right in ((0, 21), (21, 56), (56, np.inf)):
            group = counts[(width >= left) & (width < right)]
            if len(group):
                result["by_anchor_width_px"].append({
                    "range": [left, None if np.isinf(right) else right], "samples": len(group),
                    "statistics": {name: summarize(col) for name, col in zip(names, group.T)},
                })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", action="store_true", help="Audit training folders instead of validation")
    parser.add_argument("--event-samples", type=int, default=0)
    parser.add_argument("--event-width-groups", action="store_true", help="Summarize event statistics by annotated box width")
    parser.add_argument("--sensor-peaks", action="store_true", help="Audit full-frame event-stack normalization peaks")
    parser.add_argument("--seed", type=int, default=2861)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.train:
        folders, _ = _split_train_eval_folders(cfg)
        dataset = _build_dataset(cfg, "train", folders_override=folders)
    else:
        dataset = validation_dataset(cfg)
    result = {
        "config": str(args.config.resolve()), "split": "train" if args.train else "train_eval",
        "samples": len(dataset), "folders": len({sample["folder"] for sample in dataset.samples}),
        "boxes": box_statistics(dataset.samples, cfg["data"]["frame_size"]),
    }
    if args.event_samples:
        rng = np.random.default_rng(args.seed)
        indices = sorted(rng.choice(len(dataset), min(len(dataset), args.event_samples), replace=False))
        result["event_samples"] = len(indices)
        result["events"] = event_statistics(dataset, indices, cfg["data"]["image_window_ms"],
                                             args.event_width_groups, args.sensor_peaks)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

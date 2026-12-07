"""Plot raw event trails and same-pixel interval distributions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from experiments.kalman_ml_forecasting.train import _build_dataset, _split_train_eval_folders


def scatter(ax, events, boxes, times, width, height, rng, title):
    pixels = boxes * np.tile((width, height), 2)
    centers = np.stack([np.interp(events[:, 2], times, column) for column in pixels[:, :2].T], axis=1)
    direction = pixels[-1, :2] - pixels[-4, :2]
    direction /= max(np.linalg.norm(direction), 1e-8)
    half_span = .5 * pixels[-1, 2:] @ np.abs(direction)
    close = (np.abs(events[:, :2] - centers) < 1.4 * pixels[-1, 2:]).all(axis=1)
    visible = np.flatnonzero(close)
    if len(visible) > 4000:
        visible = np.sort(rng.choice(visible, 4000, replace=False))
    selected = events[visible]
    relative_x = (selected[:, :2] - pixels[-1, :2]) @ direction / max(half_span, 1)
    relative_time = (selected[:, 2] - times[-1]) / 1000
    on = selected[:, 3] > 0
    ax.scatter(relative_time[~on], relative_x[~on], s=3, c="#c85a28", alpha=.30, linewidth=0, label="OFF")
    ax.scatter(relative_time[on], relative_x[on], s=3, c="#1d72a5", alpha=.32, linewidth=0, label="ON")
    center_trajectory = (pixels[:, :2] - pixels[-1, :2]) @ direction / max(half_span, 1)
    ax.plot((times[-4:] - times[-1]) / 1000, center_trajectory[-4:], color="#2a2a2a", lw=1.1)
    ax.axhline(0, color="#888888", lw=.65, alpha=.5)
    ax.set(xlim=(-100, 0), ylim=(-3.25, 2.75), xlabel="Time before anchor (ms)",
           ylabel="Along-track position (box half-widths)",
           title=title)


def real_example(cfg, rng):
    train, _ = _split_train_eval_folders(cfg)
    dataset = _build_dataset(cfg, "train", folders_override=train)
    reader = dataset._indexed_events()
    indices = rng.choice(len(dataset), min(len(dataset), 120), replace=False)
    candidates = []
    for i in indices:
        sample = dataset.samples[i]
        scale = np.asarray(cfg["data"]["frame_size"])
        width = sample["past_boxes"][-1, 2] * scale[0]
        speed = 10 * np.linalg.norm((sample["past_boxes"][-1, :2] - sample["past_boxes"][-4, :2]) * scale)
        if 28 < width < 85 and 110 < speed < 300:
            candidates.append(sample)
        if len(candidates) >= 12:
            break
    for sample in candidates:
        folder = sample["folder"]
        end = sample["input_paths"]["event_stack"]["time_us"]
        event = reader.events(folder, end - 100000, end)
        info = reader.sequence_info[folder]
        if 600 <= len(event) <= 25000:
            return event, sample["past_boxes"], sample["past_times_s"] * 1e6, info["width"], info["height"]
    raise ValueError("No representative real trail was found in the candidate sample.")


def plot(args):
    rng = np.random.default_rng(5507)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    real = json.loads(args.real_stats.read_text(encoding="utf-8"))
    synthetic = json.loads(args.sweep_stats.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), layout="constrained")
    scatter(axes[0, 0], *real_example(cfg, rng), rng, "FRED example")
    axes[0, 0].legend(loc="upper left", frameon=False, ncol=2)
    with np.load(args.sweep_example) as example:
        boxes, times = example["boxes"], example["label_times_us"]
        end_index = int(example["anchor_indices"][1])
        end = times[end_index]
        start = end_index - 11
        width, height = example["image_size"].tolist()
        for ax, name, title in (
            (axes[1, 0], "120hz_100us_props", "Simulator, 120 Hz source"),
            (axes[1, 1], "3000hz_50us_off1000us_props", "Same scene, 3 kHz source and slow OFF response"),
        ):
            events = example[f"events_{name}"]
            events = events[(events[:, 2] >= end - 100000) & (events[:, 2] < end)]
            scatter(ax, events, boxes[start:end_index + 1], times[start:end_index + 1], width, height, rng, title)
    ax = axes[0, 1]
    for name, result, color in (
        ("FRED", real, "#151515"),
        ("120 Hz source", synthetic["120hz_100us_props"], "#86756a"),
        ("3 kHz source", synthetic["3000hz_50us_props"], "#44937b"),
        ("3 kHz with slow OFF response", synthetic["3000hz_50us_off1000us_props"], "#1d72a5"),
    ):
        gaps = result["same_pixel_gaps"]["opposite"]
        ax.step(np.asarray(result["gap_edges_us"])[1:], np.cumsum(gaps["histogram"]) / gaps["pairs"],
                label=name, where="post", linewidth=1.7, color=color)
    ax.set(xscale="log", xlim=(20, 20000), ylim=(0, 1.01),
           xlabel="Opposite-polarity event gap at one pixel (µs)", ylabel="Cumulative fraction",
           title="Same-pixel timing")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(which="major", linewidth=.5, alpha=.25)
    fig.savefig(args.output, dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--real-stats", type=Path, required=True)
    parser.add_argument("--sweep-stats", type=Path, required=True)
    parser.add_argument("--sweep-example", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args())


if __name__ == "__main__":
    main()

"""Compare native synthetic boxes with canonical FRED input annotations."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

from ecfm.data.fred_dataset import FREDDataset
from experiments.kalman_ml_forecasting.utils.config import read_split_file

from .data import PoseTracklets
from .synthetic_audit import FRAME
from .viewer import nearest_rgb_box


CASES = ("lateral_wide", "lateral_tele", "lateral_near")
PIXELS = np.tile(FRAME, 2)


def draw_crop(ax, image_path: Path, box: np.ndarray, title: str, color: str) -> None:
    x, y, w, h = box
    ax.set_title(f"{title}\n{w:.0f} × {h:.0f} px · H/W {h/w:.2f}", loc="left", fontsize=10)
    with Image.open(image_path) as image:
        ax.imshow(image.convert("RGB"), extent=(0, FRAME[0], FRAME[1], 0), interpolation="nearest")
    ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, fill=False, linewidth=1.6, edgecolor=color))
    ax.set_xlim(x-78, x+78)
    ax.set_ylim(y+52, y-52)
    ax.axis("off")


def export(args: argparse.Namespace) -> None:
    audit = json.loads((args.audit / "report.json").read_text(encoding="utf-8"))
    synthetic = {}
    for case in audit["pooled_static_with_rotors"]["cases"]:
        with np.load(args.audit / f"{case}.npz") as data:
            synthetic[case] = (data["time_s"], data["anchor_boxes_xywhn"] * PIXELS)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = copy.deepcopy(checkpoint["config"]["data"])
    config["forecast_ms"] = 800
    config["max_samples_per_sequence"]["test"] = 12
    folders = read_split_file(config["split_files"]["test"])
    dataset = PoseTracklets(config, folders, checkpoint["scenes"], split="test",
                            seed=checkpoint["config"]["train"]["seed"] + 2, use_events=False)
    rgb = FREDDataset(config["labels_root"], sequences=folders, modalities=(), rgb_match="nearest", rgb_tolerance_us=30000)
    samples = dataset.forecast.samples
    fred_boxes = np.stack([sample["past_boxes"][-1] for sample in samples]) * PIXELS
    synthetic_boxes = np.concatenate([box for _, box in synthetic.values()])
    figure, axes = plt.subplots(3, 3, figsize=(10.7, 8.2), layout="constrained",
                               gridspec_kw={"height_ratios": [1, 1, .9]})
    figure.suptitle("Synthetic and FRED target annotations", fontsize=16)
    used = set()
    for col, case in enumerate(CASES):
        times, boxes = synthetic[case]
        index = int(np.abs(times - 2.75).argmin())
        root = args.dataset / "captures" / case
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        frame = next(frame for frame in manifest["rgb"]["frames"] if frame["sensor_timestamp_ns"] == round(times[index]*1e9))
        box = boxes[index]
        draw_crop(axes[0, col], root / "rgb" / frame["path"], box, f"Synthetic · {case.split('_')[-1]} view", "#ffa63d")
        # Match width and prefer real RGB annotations close to the event track location.
        for j in np.argsort(np.abs(np.log(fred_boxes[:, 2] / box[2]))):
            sample = samples[j]
            folder, time = sample["folder"], sample["anchor_time_s"]
            if folder in used:
                continue
            aligned = rgb.rgb_at(folder, round(time * 1e6), "padded_rgb", load=False)
            if aligned is None:
                continue
            native, distance = nearest_rgb_box(rgb, folder, time, fred_boxes[j], FRAME)
            if native is None or distance > min(12, .24 * fred_boxes[j, 2]):
                continue
            used.add(folder)
            title = f"FRED {folder} · event box on RGB ({aligned['offset_us']/1000:+.0f} ms)"
            draw_crop(axes[1, col], Path(aligned["path"]), fred_boxes[j], title, "#59d0d0")
            break
        else:
            raise ValueError(f"No matching FRED RGB example for {case}")

    fields = (("Width (px)", synthetic_boxes[:, 2], fred_boxes[:, 2]),
              ("Height (px)", synthetic_boxes[:, 3], fred_boxes[:, 3]),
              ("Height / width", synthetic_boxes[:, 3] / synthetic_boxes[:, 2], fred_boxes[:, 3] / fred_boxes[:, 2]))
    for ax, (label, syn, real) in zip(axes[2], fields):
        for color, name, values in (("#c87912", "Synthetic", syn), ("#137981", "FRED", real)):
            ax.step(np.sort(values), np.arange(1, len(values)+1) / len(values), where="post", color=color,
                    label=f"{name} median {np.median(values):.2f}")
        ax.set_xlabel(label)
        ax.set_xlim(0, np.percentile(np.concatenate((syn, real)), 99) * 1.03)
        ax.grid(alpha=.18)
        ax.legend(loc="lower right", fontsize=8)
    axes[2, 0].set_ylabel("Fraction of anchor boxes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

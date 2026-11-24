"""Plot estimated and true flight states alongside synchronized simulator RGB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


STYLE = {
    "truth": ("Simulator truth", "#263745", "-"),
    "script_with_history": ("Events + box history", "#c24720", "-"),
    "script_anchor_only": ("Events + anchor box", "#2866a4", "--"),
}


def plot_case(dataset: Path, output: Path, case_name: str) -> Path:
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))["cases"][case_name]
    capture = dataset / "captures" / case_name
    manifest = json.loads((capture / "manifest.json").read_text(encoding="utf-8"))
    frames = {frame["sensor_timestamp_ns"]: frame for frame in manifest["rgb"]["frames"]}
    width, height = manifest["camera"]["image_size_px"]
    focal = report["focal_px_at_1280_width"] * width / 1280
    center = np.array([width / 2, height / 2])
    with np.load(output / f"{case_name}.npz") as data:
        t = data["time_s"]
        relative_time = t - report["start_s"]
        rotation = data["camera_rdf_to_ned"]
        states = {
            name: {k: data[f"{name}_{k}"] for k in ("position", "up", "velocity", "acceleration", "omega", "thrust")}
            for name in STYLE if f"{name}_position" in data
        }
    figure, axes = plt.subplots(3, 3, figsize=(12, 8.7), layout="constrained")
    figure.suptitle(f"Frozen FRED pose audit · {case_name.replace('_', ' ')}", fontsize=16)
    # The east component changes sign with the lateral maneuver while remaining
    # in the same physical frame across camera perspectives.
    for name, state in states.items():
        east = lambda key: np.einsum("bi,bi->b", rotation[:, 1], state[key])
        data_series = (
            ("Camera-axis depth (m)", state["position"][:, 2]),
            ("Eastward velocity (m/s)", east("velocity")),
            ("Eastward acceleration (m/s²)", east("acceleration")),
            ("Up tilt toward east (°)", np.rad2deg(np.arcsin(east("up").clip(-1, 1)))),
            ("Tilt angular speed (°/s)", np.rad2deg(np.linalg.norm(state["omega"], axis=-1))),
            ("Specific thrust (m/s²)", state["thrust"][:, 0]),
        )
        label, color, line = STYLE[name]
        for ax, (title, signal) in zip(axes[:2].flat, data_series):
            ax.plot(relative_time, signal, line, color=color, label=label, lw=1.5)
            ax.set_title(title, loc="left", fontsize=10)
            ax.grid(alpha=.22)
    for ax in axes[1]:
        ax.set_xlabel("Capture time (s)")
    axes[0, 0].legend(frameon=True, fontsize=8)

    truth = states["truth"]
    east_up = np.einsum("bi,bi->b", rotation[:, 1], truth["up"])
    extreme = [int(east_up.argmin()), int(east_up.argmax())]
    remaining = int(np.abs(t[:, None] - t[extreme]).min(axis=1).argmax())
    picks = sorted({*extreme, remaining})
    if len(picks) < 3:
        picks = list(np.linspace(0, len(t) - 1, 3, dtype=int))
    for ax, i in zip(axes[2], picks):
        frame = frames[round(t[i] * 1e9)]
        with Image.open(capture / "rgb" / frame["path"]) as image:
            ax.imshow(image.convert("RGB"))
        anchor_px = None
        for name, state in states.items():
            pos, up = state["position"][i], state["up"][i]
            endpoints = np.stack((pos, pos + .6 * up))
            points = focal * endpoints[:, :2] / endpoints[:, 2:3] + center
            if name == "truth":
                anchor_px = points[0]
            _, color, line = STYLE[name]
            ax.annotate("", points[1], points[0], arrowprops={"arrowstyle": "->", "color": color,
                                                             "linestyle": line, "linewidth": 2.3})
            ax.scatter(*points[0], s=10, color=color, edgecolor="white", linewidth=.4)
        ax.set_xlim(anchor_px[0] - 73, anchor_px[0] + 73)
        ax.set_ylim(anchor_px[1] + 65, anchor_px[1] - 82)
        ax.set_title(f"{relative_time[i]:.2f} s · 0.6 m up axes", fontsize=10)
        ax.axis("off")
        for signal_ax in axes[:2].flat:
            signal_ax.axvline(relative_time[i], color=".7", lw=.6, zorder=0)
    destination = output / f"{case_name}_state.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", nargs="+", default=["lateral_wide", "lateral_tele"])
    args = parser.parse_args()
    for name in args.case:
        print(plot_case(args.dataset, args.output, name))


if __name__ == "__main__":
    main()

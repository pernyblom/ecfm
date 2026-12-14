"""Report graphics from paired bootstrap tables and unrounded sensitivity maps."""
import argparse
import base64
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image

from .prepare import OUT
from .summarize import FORMATS, REPORT
from .heatmaps import LABELS

INK = "#162c40"
NAVY = "#23588d"
RUST = "#be4f29"
TEAL = "#007d75"
GRAY = "#516375"
BG = "#fbfcfa"
HEAT = LinearSegmentedColormap.from_list("heat", ["#10172c", "#492981", "#b43776", "#ef7953", "#fff0a0"])


def read(path):
    with path.open() as f:
        return {(r["model"], r["metric"]): np.array([float(r[k]) for k in ("mean", "low", "high")])
                for r in csv.DictReader(f)}


def point(ax, triplet, y, color):
    x, lo, hi = triplet
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.scatter([x], [y], s=55, facecolor=color, edgecolor=BG, zorder=3)


def summary(report):
    test = read(report/"test.csv")
    sim = read(report/"simulation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.9))
    fig.subplots_adjust(left=.147, right=.98, bottom=.16, top=.705, wspace=.22)
    fig.text(.028, .902, "Forecast error and sensitivity to UAV parts", fontsize=22, weight="bold")
    fig.text(.028, .832, "FRED test recordings", weight="bold", color=TEAL, fontsize=13)
    fig.text(.428, .832, "Matched simulator replays", weight="bold", color=INK, fontsize=13)
    fig.text(.73, .832, "Body removed", color=NAVY, weight="bold")
    fig.text(.856, .832, "Blades removed", color=RUST, weight="bold")
    for j, (ax, title) in enumerate(zip(axes, ["Endpoint error (px)", "Endpoint movement (px)",
                                             "Change in error (px)"])):
        ax.set_title(title, fontsize=12, color=GRAY, pad=8, loc="left")
        ax.set_ylim(5.5, -.5)
        ax.set_yticks(range(6), LABELS if j == 0 else [""]*6)
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dbe2e4", lw=.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
        for i, name in enumerate(FORMATS):
            ax.axhline(i+.5, color="#e1e6e5", lw=.8)
            if j == 0:
                point(ax, test[name, "fde"], i, TEAL)
            else:
                point(ax, sim[name, "remove_body" if j == 1 else "body_cost"], i-.13, NAVY)
                point(ax, sim[name, "remove_blades" if j == 1 else "blade_cost"], i+.13, RUST)
        if j == 2:
            ax.axvline(0, color=GRAY, lw=1, ls="--")
    fig.text(.028, .033, "Three-seed ensemble at 800 ms. Lines show paired 95% bootstrap intervals over 47 recordings or 450 scenes. Positive error change means removal hurt.", fontsize=10, color=GRAY)
    fig.savefig(report/"comparison.png", dpi=160)
    plt.close(fig)


def gallery(out, report):
    cases = json.loads((out/"gallery.json").read_text())
    with np.load(out/"maps.npz") as a:
        images, maps = a["images"], a["maps"]
    # Show low, medium and high cycling counts among the 47 FRED examples.
    real = np.argsort([r["cycles"] for r in cases[:47]], kind="stable")
    show = [real[i] for i in (5, 23, 41)]
    fig = plt.figure(figsize=(13, 13))
    grid = fig.add_gridspec(3, 1, left=.04, right=.96, top=.872, bottom=.055, hspace=.29)
    fig.text(.04, .952, "Which patches move the 800 ms forecast?", fontsize=23, weight="bold")
    fig.text(.04, .921, "Each pair shows the event input above its sensitivity map. One square represents an 8 x 8 pixel deletion.", fontsize=12, color=GRAY)
    for row, i in enumerate(show):
        case = cases[i]
        inner = grid[row].subgridspec(2, 6, wspace=.055, hspace=.035)
        for j in range(6):
            ax = fig.add_subplot(inner[0, j])
            ax.imshow(images[i, j], interpolation="nearest")
            ax.set_title(LABELS[j], fontsize=11, pad=6)
            ax.axis("off")
            if j == 0:
                fig.text(.04, ax.get_position().y1+.027,
                         f"{case['title']}    /    {case['count']:,} events    /    {case['cycles']} cycling pixels",
                         fontsize=12, weight="bold")
            ax = fig.add_subplot(inner[1, j])
            heat = ax.imshow(maps[i, j, 0], vmin=0, vmax=15, cmap=HEAT, interpolation="nearest")
            ax.axis("off")
    fig.text(.04, .014, "Endpoint movement (px)     Brighter patches have a larger effect. The shared scale clips at 15 px.", fontsize=11, color=GRAY)
    fig.colorbar(heat, cax=fig.add_axes([.72, .024, .226, .012]), orientation="horizontal", ticks=[0, 5, 10, 15])
    fig.savefig(report/"heatmaps.png", dpi=150)
    plt.close(fig)


def parts(out, report):
    cases = json.loads((out/"gallery.json").read_text())
    # Middle of the three preselected examples per family (80th percentile).
    examples = [case for case in cases if case["title"].startswith("Replay")][1::3]
    fig, axes = plt.subplots(len(examples), 7, figsize=(13.2, 10.1))
    fig.subplots_adjust(left=.128, right=.985, bottom=.105, top=.818, hspace=.08, wspace=.02)
    fig.text(.028, .938, "Which part changes the forecast at each location?", fontsize=22, weight="bold")
    fig.text(.028, .897, "One replay per airframe. Each heatmap cell replaces one 8 x 8 patch with that region from a part-hidden render.",
             color=GRAY, fontsize=12)
    for j, title in enumerate(["Event crops", "Log counts", "Binary stack"]):
        ax = axes[0, (1, 3, 5)[j]].get_position()
        x = (ax.x0+ax.x1)/2 if not j else ax.x1
        fig.text(x, .858, title, fontsize=13, weight="bold", color=TEAL, ha="center")
    for i, case in enumerate(examples):
        scene, family = case["title"].split(" / ")
        pos = axes[i, 0].get_position()
        fig.text(.026, (pos.y0+pos.y1)/2, family+"\n"+scene.split()[1], va="center", weight="bold")
        for j, ax in enumerate(axes[i]):
            ax.axis("off")
            if j < 3:
                url = case["references"][j][1]
                img = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
                ax.imshow(img, interpolation="nearest")
                label = ["Full", "Body only", "Blades only"][j]
            else:
                model = case["models"][(j-3)//2]
                key = "body" if j % 2 else "blades"
                values = np.reshape(model[key]["shift"], (15, 15))
                heat = ax.imshow(values, cmap=HEAT, vmin=0, vmax=15, interpolation="nearest")
                label = "Hide blades" if key == "body" else "Hide body"
            if i == 0:
                ax.set_title(label, fontsize=11, color=GRAY, pad=5)
    fig.text(.028, .05, "Endpoint movement (px) for FRED-trained models. All event crops use log counts for display.",
             fontsize=10, color=GRAY)
    fig.colorbar(heat, cax=fig.add_axes([.72, .055, .24, .014]), orientation="horizontal", ticks=[0, 5, 10, 15])
    fig.savefig(report/"parts.png", dpi=130)
    plt.close(fig)


def response(report):
    sensors = read(report/"sensor.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=.22, right=.965, bottom=.22, top=.68, wspace=.17)
    fig.text(.035, .88, "Does the faster rotor group produce more events?", fontsize=20, weight="bold")
    fig.text(.035, .792, "Same 96 scenes at two source rates. Points show the fraction of paired trials ordered correctly by raw counts.",
             color=GRAY)
    for j, (ax, task) in enumerate(zip(axes, ["common", "side"])):
        ax.set_title(["All rotors change together", "Left and right swap speeds"][j], loc="left", fontsize=12)
        ax.set_xlim(0, 100)
        ax.set_ylim(3.55, -.55)
        ax.set_yticks(range(4), ["Delayed, 4,800 Hz", "Delayed, 9,600 Hz",
                                "Instant, 4,800 Hz", "Instant, 9,600 Hz"] if not j else [""]*4)
        ax.xaxis.set_major_formatter(ticker.PercentFormatter(100))
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dbe2e4", lw=.8)
        ax.axvline(50, color=GRAY, ls="--", lw=1.2)
        ax.axhline(1.5, color="#dbe2e4")
        for i, setting in enumerate(("replay", "fast", "instant", "instant_fast")):
            values = sensors[setting, "unscaled_"+task]*100
            point(ax, values, i, RUST if i < 2 else TEAL)
            x = values[2]+2 if values[0] < 50 else values[1]-2
            ax.text(x, i, f"{values[0]:.1f}%", ha="left" if values[0] < 50 else "right", va="center")
    fig.text(.035, .048, "Delayed uses a nominal 180 microsecond falling response. Ties count half. Lines show 95% scene bootstrap intervals.",
             fontsize=10, color=GRAY)
    fig.savefig(report/"response.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": INK,
                         "axes.titlecolor": INK, "xtick.color": GRAY, "ytick.color": INK,
                         "font.size": 11})
    summary(args.report)
    gallery(args.out, args.report)
    parts(args.out, args.report)
    response(args.report)


if __name__ == "__main__":
    main()

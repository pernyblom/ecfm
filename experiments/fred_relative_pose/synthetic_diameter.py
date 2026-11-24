"""Replay the frozen synthetic audit with alternative reference diameters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.kalman_ml_forecasting.metrics import summarize_forecast_metrics

from .flight import FlightState, rollout_flight
from .model import project_body, project_points
from .synthetic_audit import FRAME, FUTURE, load_capture, physical_errors, project_to_cameras
from .synthetic_swept import sweep_projected_endpoints
from .train import write_json


BALANCED = ("position_mae_m", "velocity_vector_rmse", "acceleration_vector_rmse", "800_ade_3d_m",
            "800_ade_center_px", "800_ade_bbox_px", "800_iou_loss")
PHYSICAL = ("position_mae_m", "bearing_mean_deg", "depth_mean_abs_rel", "up_mean_deg",
            "up_when_tilted_mean_deg", "velocity_vector_rmse", "velocity_forward_rmse_m_s",
            "velocity_transverse_rmse_m_s", "acceleration_vector_rmse", "omega_vector_rmse", "thrust_mae_m_s2",
            "image_velocity_vector_rmse", "image_acceleration_vector_rmse")


def inputs(dataset: Path, audit: Path, spec: dict, box_mode: str = "instant", *, paired: bool = False) -> dict:
    name = spec["case"]
    _, times, truth, boxes, camera_position, camera_rotation, _ = load_capture(dataset / "captures" / name, spec,
                                                                              box_mode, paired=paired)
    with np.load(audit / f"{name}.npz") as archive:
        arrays = dict(archive.items())
    anchor_times = np.rint(arrays["time_s"] * 1e9).astype(np.int64)
    anchors = np.searchsorted(times, anchor_times)
    np.testing.assert_array_equal(times[anchors], anchor_times)
    indices = anchors[:, None] + np.arange(FUTURE + 1)
    arrays.update(query=(times[indices] - times[anchors, None]) * 1e-9,
                  future_boxes=boxes[indices[:, 1:]], future_ned=truth["position_ned"][indices[:, 1:]],
                  future_camera_truth=truth["position"][indices[:, 1:]],
                  future_cam_pos=camera_position[indices[:, 1:]], future_cam_rot=camera_rotation[indices[:, 1:]])
    return arrays


def cohort(data: dict, names: list[str], device: torch.device) -> dict:
    return {key: torch.as_tensor(np.concatenate([data[name][key] for name in names]), dtype=torch.float32, device=device)
            for key in data[names[0]] if key != "time_s"}


def score(data: dict, model: str, config: dict, diameter: float, *, swept: bool = False) -> dict:
    original = config["reference_diameter_m"]
    read = lambda field: data[f"{model}_{field}"]
    state = FlightState(read("position") / original, read("up"), read("velocity") / original,
                        read("omega"), read("thrust") / diameter)
    # Diameter changes metric position/velocity and gravity in diameter units.
    # The frozen head's up, angular velocity, and thrust-to-gravity ratio are unchanged.
    trajectory = rollout_flight(state, data["query"], data["truth_gravity_up"], 9.81 / diameter,
                                config["linear_drag_per_s"])
    focal = data["camera_focal_px"]
    camera = {"focal": focal, "center": focal.new_tensor(FRAME)[None] * .5}
    physical = {"position": state.position * diameter, "velocity": state.velocity * diameter,
                "acceleration": trajectory.acceleration[:, 0] * diameter, "up": state.up,
                "omega": state.angular_velocity, "thrust": read("thrust")}
    truth = {key: data[f"truth_{key}"] for key in (*physical, "gravity_up")}
    metrics = physical_errors(physical, truth, focal)
    result = {key: metrics[key] for key in PHYSICAL if key in metrics}
    p, up, world = project_to_cameras(trajectory.position[:, 1:], trajectory.up[:, 1:], data["camera_pos_ned"],
                                      data["camera_rdf_to_ned"], data["future_cam_pos"], data["future_cam_rot"], diameter)
    prediction = project_body(p, up, camera, config["body_half_height"]) / focal.new_tensor(FRAME * 2)
    if swept:
        anchor = project_body(state.position[:, None], state.up, camera, config["body_half_height"]) / focal.new_tensor(FRAME * 2)
        swept_prediction = sweep_projected_endpoints(torch.cat((anchor, prediction), dim=1))
    distance = (world - data["future_ned"]).norm(dim=-1)
    center_distance = (project_points(p, camera) - project_points(data["future_camera_truth"], camera)).norm(dim=-1)
    for horizon, steps in ((400, 12), (800, 24)):
        values = summarize_forecast_metrics(prediction[:, :steps], data["future_boxes"][:, :steps], FRAME)
        if swept:
            swept_values = summarize_forecast_metrics(swept_prediction[:, :steps], data["future_boxes"][:, :steps], FRAME)
            values.update({f"swept_projection_{key}": value for key, value in swept_values.items()})
        result.update({f"{horizon}_{key}": value for key, value in values.items()})
        result[f"{horizon}_ade_3d_m"] = float(distance[:, :steps].mean())
        result[f"{horizon}_fde_3d_m"] = float(distance[:, steps - 1].mean())
        result[f"{horizon}_ade_true_center_px"] = float(center_distance[:, :steps].mean())
        result[f"{horizon}_fde_true_center_px"] = float(center_distance[:, steps - 1].mean())
    result["800_iou_loss"] = 1 - result["800_miou"]
    return result


def best_by_metric(scores: list[dict]) -> dict:
    best = {}
    for key in scores[0]["metrics"]:
        values = np.array([row["metrics"][key] for row in scores])
        if np.allclose(values, values[0], rtol=1e-5, atol=1e-6):
            best[key] = {"invariant": True, "value": float(values[0])}
            continue
        i = int(values.argmax() if key.endswith("_miou") else values.argmin())
        best[key] = {"diameter_m": scores[i]["diameter_m"], "value": float(values[i])}
    return best


@torch.inference_mode()
def run(dataset: Path, audit: Path, diameters: list[float], device: torch.device) -> dict:
    source = json.loads((audit / "report.json").read_text(encoding="utf-8"))
    specs = {s["case"]: s for s in json.loads((dataset / "suite.json").read_text(encoding="utf-8"))}
    names = source["pooled_static_with_rotors"]["cases"]
    wide = [name for name in names if specs[name]["camera"] == "wide"]
    other = [name for name in names if name not in wide]
    groups = {"static": names, "fit_wide": wide, "test_other_views": other}
    for group, name in (("racer", "axial_near_racer"), ("moving", "turn_wide_moving_camera")):
        if name in source["cases"]:
            groups[group] = [name]
    if not wide or not other:
        raise ValueError("The diameter sweep requires wide and other static views")
    mode, paired = source.get("box_mode", "instant"), source.get("paired_box_modes", False)
    arrays = {name: inputs(dataset, audit, specs[name], mode, paired=paired) for name in dict.fromkeys(sum(groups.values(), []))}
    batches = {group: cohort(arrays, selected, device) for group, selected in groups.items()}
    report = {"candidate_diameters_m": diameters, "groups": groups, "box_mode": mode,
              "balanced_metrics": list(BALANCED), "models": {}}
    for model, row in source["checkpoints"].items():
        checkpoint = torch.load(row["path"], map_location="cpu", weights_only=True)
        config = checkpoint["config"]["model"]
        original = config["reference_diameter_m"]
        published = source["pooled_static_with_rotors"]["results"][model]
        def replay(batch: dict, diameter: float) -> dict:
            return score(batch, model, config, diameter, swept=mode == "swept")

        baseline = replay(batches["static"], original)
        for key, value in baseline.items():
            parts = key.split("_", 1)
            expected = published[parts[0]].get(parts[1]) if parts[0] in ("400", "800") else published.get(key)
            if expected is not None:
                np.testing.assert_allclose(value, expected, rtol=1e-5, atol=1e-6, err_msg=key)
        curves = {group: [{"diameter_m": d, "metrics": replay(batch, d)} for d in diameters]
                  for group, batch in batches.items()}
        base_fit = replay(batches["fit_wide"], original)
        index = min(range(len(diameters)), key=lambda i: np.mean([
            curves["fit_wide"][i]["metrics"][metric] / base_fit[metric] for metric in BALANCED
        ]))
        report["models"][model] = {"original_diameter_m": original, "balanced_diameter_m": diameters[index],
                                  "other_view_original": replay(batches["test_other_views"], original),
                                  "other_view_at_balanced": curves["test_other_views"][index]["metrics"],
                                  "best_per_metric": {group: best_by_metric(curve) for group, curve in curves.items()},
                                  "curves": curves}
        velocity = batches["static"][f"{model}_velocity"] / original
        truth = batches["static"]["truth_velocity"]
        optimum = ((velocity * truth).sum() / velocity.square().sum()).clamp_min(0)
        report["models"][model]["static_velocity_only_optimum"] = {
            "diameter_m": float(optimum), "velocity_vector_rmse": float((optimum * velocity - truth).square().sum(-1).mean().sqrt()),
        }
        print(f"{model}: wide-view compromise {diameters[index]:.3f} m", flush=True)
    return report


def plot(report: dict, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    fields = (("depth_mean_abs_rel", "Relative depth error (%)", 100),
              ("velocity_vector_rmse", "Velocity RMSE (m/s)", 1),
              ("acceleration_vector_rmse", "Acceleration RMSE (m/s²)", 1),
              ("800_ade_center_px", "800 ms center ADE (px)", 1),
              ("800_fde_3d_m", "800 ms 3D endpoint error (m)", 1),
              ("800_miou", "800 ms mean IoU", 1))
    figure, axes = plt.subplots(2, 3, figsize=(11.8, 6.4), layout="constrained")
    figure.suptitle(f"Assumed target diameter · {len(report['groups']['static'])} static views · {report.get('box_mode', 'instant')} boxes", fontsize=15)
    labels = {"script_with_history": "Events + box history", "script_anchor_only": "Events + anchor box"}
    for ax, (key, label, factor) in zip(axes.flat, fields):
        for i, (name, model) in enumerate(report["models"].items()):
            color = ("#bc431e", "#2866a4")[i] if i < 2 else f"C{i % 10}"
            curve = model["curves"]["static"]
            ax.plot([r["diameter_m"] for r in curve], [factor * r["metrics"][key] for r in curve],
                    color=color, label=labels.get(name, name))
            best = model["best_per_metric"]["static"][key]
            ax.scatter(best["diameter_m"], factor * best["value"], color=color, s=18, zorder=3)
        ax.axvline(.6, color=".4", linewidth=.9, ls="--", label="Original 0.60 m")
        ax.set_title(label, fontsize=11, loc="left")
        ax.grid(alpha=.22)
    axes[1, 0].set_yscale("log")
    ticks = [value for value in (20, 30, 50, 100, 200, 400) if axes[1, 0].get_ylim()[0] <= value <= axes[1, 0].get_ylim()[1]]
    axes[1, 0].set_yticks(ticks)
    axes[1, 0].yaxis.set_major_formatter(ScalarFormatter())
    for ax in axes[1]:
        ax.set_xlabel("Reference diameter (m)")
    axes[0, 1].legend(fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    diameters = [centimeters / 100 for centimeters in range(5, 151)]
    report = run(args.dataset, args.audit, diameters, torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    if args.plot:
        plot(report, args.plot)


if __name__ == "__main__":
    main()

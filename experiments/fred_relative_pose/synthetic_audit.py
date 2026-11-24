"""Evaluate frozen single-crop checkpoints against native UAV simulator truth."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import torch

from ecfm.utils.event_representations import render_event_tensor
from experiments.kalman_ml_forecasting.data.track_dataset import _prepare_event_tensor
from experiments.kalman_ml_forecasting.metrics import summarize_forecast_metrics
from experiments.kalman_ml_forecasting.models.kalman_residual import last_four_constant_velocity_forecast
from experiments.kalman_ml_forecasting.utils.config import (
    resolve_representation_image_sizes, resolve_representation_source_image_sizes,
)

from .flight import FlightState, rollout_flight
from .model import RelativePoseModel, project_body, project_points
from .synthetic_swept import SWEEP_NS, sweep_projected_endpoints, swept_target_boxes
from .train import write_json


HISTORY = 12
FUTURE = 24
FRAME = (1280, 720)
UP_NED = np.array([0., 0., -1.])


def rotation(q: np.ndarray) -> np.ndarray:
    """Unit wxyz quaternion to active rotation matrix."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q.T
    return np.stack((1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
                     2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
                     2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)), axis=-1).reshape(-1, 3, 3)


def rows_at_rgb(path: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "uavsim-multimodal-sequence-v2" or manifest["capture"]["motion_blur"]:
        raise ValueError("Use native v2 captures with instantaneous RGB labels")
    if manifest["events"]["timestamp_unit"] != "us":
        raise ValueError("Expected microsecond event timestamps")
    if manifest["capture"]["rgb_rate_hz"] != 30:
        raise ValueError("Expected 30 Hz RGB annotations for 12- and 24-frame horizons")
    timestamps = [frame["sensor_timestamp_ns"] for frame in manifest["rgb"]["frames"]]
    wanted = set(timestamps)
    rows = {}
    with (path / manifest["annotations"]["path"]).open(encoding="utf-8") as stream:
        for line in stream:
            # The native writer places the timestamp first in every compact JSON object.
            if line.startswith('{"timestamp_ns":'):
                if int(line.split(",", 1)[0].split(":", 1)[1]) not in wanted:
                    continue
            row = json.loads(line)
            if row["timestamp_ns"] in wanted:
                rows[row["timestamp_ns"]] = row
    return manifest, [rows[t] for t in timestamps]


def truth_from_rows(rows: list[dict], spec: dict) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    camera = [row["camera_pose_global_ned"] for row in rows]
    vehicles = [row["vehicle_states"]["target"] for row in rows]
    objects = [next((o for o in row["objects"] if o["track_id"] == "vehicle:target"), None) for row in rows]
    camera_position = np.array([c["position_ned_m"] for c in camera])
    camera_rotation = rotation(np.array([c["quaternion_camera_frd_to_ned_wxyz"] for c in camera]))[..., [1, 2, 0]]
    body_rotation = rotation(np.array([v["quaternion_body_to_ned_wxyz"] for v in vehicles]))
    position = np.array([v["position_ned_m"] for v in vehicles])
    velocity = np.array([v["velocity_ned_m_s"] for v in vehicles])
    acc = np.array([v["acceleration_ned_m_s2"] for v in vehicles])
    up_ned = -body_rotation[..., 2]
    angular_ned = np.einsum("bij,bj->bi", body_rotation, np.array([v["angular_velocity_body_rad_s"] for v in vehicles]))
    angular_ned -= (angular_ned * up_ned).sum(-1, keepdims=True) * up_ned
    motor_rad_s = np.array([v["motor_rpm"] for v in vehicles]) * (2 * np.pi / 60)
    thrust = (spec["thrust_coeff"] / spec["mass_kg"]) * (motor_rad_s**2).sum(1, keepdims=True)
    # These cases all use standard quad-X rotors parallel to body up.
    implied = (thrust * up_ned - 9.80665 * UP_NED
               - spec["drag_n_per_m_s"] / spec["mass_kg"] * velocity)
    np.testing.assert_allclose(acc, implied, atol=.02, rtol=.001)
    in_camera = lambda xyz: np.einsum("bi,bij->bj", xyz, camera_rotation)
    truth = {"position": in_camera(position - camera_position), "position_ned": position,
             "up": in_camera(up_ned), "omega": in_camera(angular_ned), "velocity": in_camera(velocity),
             "acceleration": in_camera(acc), "thrust": thrust,
             "gravity_up": in_camera(np.broadcast_to(UP_NED, position.shape))}
    boxes = np.array([item["bbox_xywhn"] if item is not None and item["truncation"] < .01 else [np.nan] * 4
                      for item in objects])
    selected = [i for i, obj in enumerate(objects) if obj is not None]
    if selected:
        native = np.array([objects[i]["pose_relative_observer"]["position_observer_frd_m"] for i in selected])
        np.testing.assert_allclose(truth["position"][selected], native[:, [1, 2, 0]], atol=1e-6)
    return truth, boxes, camera_position, camera_rotation


def event_crop_windows(events: np.ndarray, boxes: np.ndarray, times_ns: np.ndarray, frame: tuple[int, int], data: dict):
    """Yield each model crop with the representation before cropping and its time bounds."""
    rep = "event_stack"
    window_us = round(data["event_window_ms"] * 1000)
    source_size = resolve_representation_source_image_sizes(data)[rep]
    crop_size = resolve_representation_image_sizes(data)[rep]
    event_t = events["t"].copy()
    if (event_t[1:] < event_t[:-1]).any():
        raise ValueError("Expected native events ordered by timestamp")
    for box, time_ns in zip(boxes, times_ns):
        end = time_ns // 1000
        start = end - window_us
        left, right = np.searchsorted(event_t, (start, end))
        chunk = events[left:right]
        mini = np.stack([chunk[k] for k in ("x", "y", "t", "p")], axis=-1).astype(np.int64, copy=False)
        full = render_event_tensor(mini, rep, width=frame[0], height=frame[1], start_us=start, end_us=end,
                                   output_size=source_size, options=data["representation_options"][rep])
        crop = _prepare_event_tensor(full, crop_size, source_size=source_size, rep=rep,
                                     frame_size=FRAME, anchor_box=box, spatial_cutout=data["spatial_cutout"])
        yield crop, full, (int(start), int(end)), len(chunk)


def make_crops(events: np.ndarray, boxes: np.ndarray, times_ns: np.ndarray, frame: tuple[int, int],
               data: dict) -> tuple[torch.Tensor, list[int]]:
    crops, counts = [], []
    for crop, _, _, count in event_crop_windows(events, boxes, times_ns, frame, data):
        crops.append(crop)
        counts.append(count)
    return torch.stack(crops), counts


def angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1)).rad2deg()


def load_capture(path: Path, spec: dict, box_mode: str = "instant", *, paired: bool = False):
    manifest, rows = rows_at_rgb(path)
    truth, instant, camera_position, camera_rotation = truth_from_rows(rows, spec)
    label_path, label_manifest = path, manifest
    if not spec["propellers"]:
        # Use the identical simulation with visible propellers as the box input.
        donor = path.with_name(path.name.removesuffix("_no_props"))
        label_path = donor
        label_manifest, donor_rows = rows_at_rgb(donor)
        donor_truth, instant, _, _ = truth_from_rows(donor_rows, spec)
        assert [r["timestamp_ns"] for r in rows] == [r["timestamp_ns"] for r in donor_rows]
        np.testing.assert_allclose(truth["position_ned"], donor_truth["position_ned"], atol=1e-8, rtol=0.)
        np.testing.assert_allclose(truth["up"], donor_truth["up"], atol=1e-8, rtol=0.)
    boxes = instant if box_mode == "instant" else swept_target_boxes(label_path, label_manifest)
    anchor_size_valid = (boxes[:, 2:] * FRAME >= 6).all(-1)
    if paired:
        other = swept_target_boxes(label_path, label_manifest) if box_mode == "instant" else instant
        # Both boxes must be visible throughout the window and large enough at the anchor.
        anchor_size_valid &= (other[:, 2:] * FRAME >= 6).all(-1)
        boxes[~np.isfinite(other).all(-1)] = np.nan
    times = np.array([r["timestamp_ns"] for r in rows], dtype=np.int64)
    return manifest, times, truth, boxes, camera_position, camera_rotation, anchor_size_valid


def calibrated_focal(manifest: dict) -> float:
    return FRAME[0] / (2 * math.tan(math.radians(manifest["camera"]["horizontal_fov_deg"] / 2)))


def project_to_cameras(position, up, anchor_position, anchor_rotation, camera_position, camera_rotation, diameter):
    world = (position * diameter) @ anchor_rotation.transpose(-1, -2) + anchor_position[:, None]
    world_up = up @ anchor_rotation.transpose(-1, -2)
    view_position = ((world - camera_position).unsqueeze(-2) @ camera_rotation).squeeze(-2) / diameter
    view_up = (world_up.unsqueeze(-2) @ camera_rotation).squeeze(-2)
    return view_position, view_up, world


@torch.inference_mode()
def evaluate_case(path: Path, spec: dict, models: dict, configs: dict, device: torch.device,
                  stride: int, box_mode: str = "instant", *, paired: bool = False) -> tuple[dict, dict[str, np.ndarray]]:
    manifest, times, truth, boxes, camera_position, camera_rotation, anchor_size_valid = load_capture(path, spec, box_mode, paired=paired)

    valid = np.isfinite(boxes).all(-1)
    anchors = np.array([i for i in range(HISTORY - 1, len(times) - FUTURE, stride)
                        if valid[i-HISTORY+1:i+FUTURE+1].all()
                        and anchor_size_valid[i]], dtype=int)
    if not len(anchors):
        raise ValueError(f"No visible 400/800 ms windows in {path}")
    past, future = anchors[:, None] + np.arange(-HISTORY + 1, 1), anchors[:, None] + np.arange(1, FUTURE + 1)
    frames = tuple(manifest["camera"]["image_size_px"])
    if frames[0] * FRAME[1] != frames[1] * FRAME[0]:
        raise ValueError("Expected a 16:9 field of view for the FRED model")
    with np.load(path / manifest["events"]["path"]) as data:
        events = data[manifest["events"]["array"]]
        crops, counts = make_crops(events, boxes[anchors], times[anchors], frames, next(iter(configs.values()))["data"])
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    t_past, t_future = [tensor((times[idx] - times[anchors, None]) * 1e-9) for idx in (past, future)]
    box_past, box_target = tensor(boxes[past]), tensor(boxes[future])
    query = torch.cat((torch.zeros_like(t_future[:, :1]), t_future), dim=1)
    focal_px = calibrated_focal(manifest)
    n = len(anchors)
    camera = {"focal": tensor([focal_px, focal_px]).expand(n, -1), "center": tensor([640., 360.]).expand(n, -1),
              "gravity_up": tensor(truth["gravity_up"][anchors])}
    a_pos, a_rot = tensor(camera_position[anchors]), tensor(camera_rotation[anchors])
    f_pos, f_rot = tensor(camera_position[future]), tensor(camera_rotation[future])
    reference = {key: tensor(val[anchors]) for key, val in truth.items() if key != "position_ned"}
    if spec["moving_camera"]:
        clock = (times - times[0]) * 1e-9
        camera_velocity = np.gradient(camera_position, clock, axis=0, edge_order=2)
        translation = torch.einsum("bi,bij->bj", tensor(camera_velocity[anchors]), a_rot)
        relative_velocity = reference["velocity"] - translation
        apparent_velocity = tensor(np.gradient(truth["position"], clock, axis=0, edge_order=2)[anchors])
    future_ned = tensor(truth["position_ned"][future])
    center_truth = project_points(tensor(truth["position"][future]), camera)
    pixel_scale = tensor(FRAME * 2)
    box_sizes = boxes[anchors, 2:] * FRAME
    visible = np.flatnonzero(valid)
    runs = np.split(visible, np.flatnonzero(np.diff(visible) > 1) + 1)
    longest = max(runs, key=len)
    adjacent = valid[:-2] & valid[1:-1] & valid[2:]
    size_change = np.diff(np.log(boxes[:, 2:]), n=2, axis=0)[adjacent]
    target_speed = np.linalg.norm(truth["velocity"][anchors], axis=-1)
    pixel_speed = np.linalg.norm((boxes[anchors + 1, :2] - boxes[anchors - 1, :2]) * FRAME, axis=1) / (
        (times[anchors + 1] - times[anchors - 1]) * 1e-9
    )
    audit = {"anchors": n, "observed_frames": len(times), "native_event_count": manifest["events"]["count"],
             "longest_valid_track_frames": len(longest),
             "longest_valid_track_s": float((times[longest[-1]] - times[longest[0]]) * 1e-9),
             "target_speed_m_s_median": float(np.median(target_speed)), "target_speed_m_s_p95": float(np.percentile(target_speed, 95)),
             "log_box_size_second_difference_rmse": np.sqrt(np.mean(size_change**2, axis=0)).tolist(),
             "source_rate_hz": manifest["capture"]["source_rate_hz"], "focal_px_at_1280_width": focal_px,
             "event_count_per_window_median": float(np.median(counts)),
             "nonzero_crop_fraction_median": float((crops != 0).float().mean(dim=(1, 2, 3)).median()),
             "box_size_px_median": np.median(box_sizes, axis=0).tolist(),
             "box_height_to_width_median": float(np.median(box_sizes[:, 1] / box_sizes[:, 0])),
             "center_speed_px_s_median": float(np.median(pixel_speed)),
             "camera_displacement_m_max": float(np.linalg.norm(camera_position - camera_position[0], axis=-1).max()),
             "true_tilt_deg_mean": float(angle(reference["up"], camera["gravity_up"]).mean()),
             "true_tilt_deg_max": float(angle(reference["up"], camera["gravity_up"]).max()), "results": {}}
    out = {f"truth_{k}": v.cpu().numpy() for k, v in reference.items()}
    out["time_s"] = times[anchors] / 1e9
    out["camera_rdf_to_ned"] = camera_rotation[anchors]
    out["camera_pos_ned"] = camera_position[anchors]
    out["camera_focal_px"] = camera["focal"].cpu().numpy()
    out["anchor_boxes_xywhn"] = boxes[anchors]
    base_boxes = last_four_constant_velocity_forecast(box_past, t_past, t_future)
    baseline_distance = (base_boxes[..., :2] * pixel_scale[:2] - center_truth).norm(dim=-1)
    audit["results"]["last4"] = {
        str(h): {**summarize_forecast_metrics(base_boxes[:, :s], box_target[:, :s], FRAME),
                 "ade_true_center_px": float(baseline_distance[:, :s].mean()),
                 "fde_true_center_px": float(baseline_distance[:, s - 1].mean())}
        for h, s in ((400, 12), (800, 24))
    }

    def record(name: str, state: FlightState, model: RelativePoseModel, diameter: float,
               *, simulator_dynamics: bool = False) -> None:
        if simulator_dynamics:
            prediction = rollout_flight(state, query, camera["gravity_up"], 9.80665 / diameter,
                                        spec["drag_n_per_m_s"] / spec["mass_kg"])
        else:
            prediction = model.propagate(state, query, camera["gravity_up"])
        fields = {"position": state.position * diameter, "up": state.up, "velocity": state.velocity * diameter,
                  "acceleration": prediction.acceleration[:, 0] * diameter, "omega": state.angular_velocity,
                  "thrust": state.thrust * diameter}
        err = physical_errors(fields, reference, camera["focal"])
        if spec["moving_camera"]:
            err["velocity_relative_translation_rmse_m_s"] = float(
                (fields["velocity"] - relative_velocity).square().sum(-1).mean().sqrt()
            )
            err["velocity_rotating_camera_rmse_m_s"] = float(
                (fields["velocity"] - apparent_velocity).square().sum(-1).mean().sqrt()
            )
        # Use known simulated future extrinsics to score the projection in each image.
        proj_p, proj_up, pred_world = project_to_cameras(prediction.position[:, 1:], prediction.up[:, 1:],
                                                        a_pos, a_rot, f_pos, f_rot, diameter)
        pred_box = project_body(proj_p, proj_up, camera, model.half_height) / pixel_scale
        if box_mode == "swept":
            anchor_box = project_body(state.position[:, None], state.up, camera, model.half_height) / pixel_scale
            swept_prediction = sweep_projected_endpoints(torch.cat((anchor_box, pred_box), dim=1))
        distances = (pred_world - future_ned).norm(dim=-1)
        center_distance = (project_points(proj_p, camera) - center_truth).norm(dim=-1)
        for h, s in ((400, 12), (800, 24)):
            err[str(h)] = summarize_forecast_metrics(pred_box[:, :s], box_target[:, :s], FRAME)
            if box_mode == "swept":
                swept_scores = summarize_forecast_metrics(swept_prediction[:, :s], box_target[:, :s], FRAME)
                err[str(h)].update({f"swept_projection_{key}": value for key, value in swept_scores.items()})
            err[str(h)].update(
                ade_3d_m=float(distances[:, :s].mean()), fde_3d_m=float(distances[:, s-1].mean()),
                ade_true_center_px=float(center_distance[:, :s].mean()),
                fde_true_center_px=float(center_distance[:, s-1].mean()),
                projection_depth_clamped_anchor_fraction=float((proj_p[:, :s, 2] < .6).any(dim=1).float().mean()),
            )
        audit["results"][name] = err
        out.update({f"{name}_{k}": value.cpu().numpy() for k, value in fields.items()})

    crops = crops.to(device)
    reverse_time = crops.unflatten(1, (2, -1)).flip(2).flatten(1, 2)
    batch = {"past": box_past, "past_time": t_past, "events": {"event_stack": crops}}
    reversed_batch = {**batch, "events": {"event_stack": reverse_time}}
    rays = (box_past[..., :2] * pixel_scale[:2] - camera["center"][:, None]) / camera["focal"][:, None]
    vertical = tensor(truth["gravity_up"][past])
    for name, model in models.items():
        diameter = configs[name]["model"]["reference_diameter_m"]
        state, _ = model._estimate_state(batch, camera, mask_events=False)
        record(name, state, model, diameter)
        true_position_state = replace(state, position=reference["position"] / diameter)
        record(name + "_true_position", true_position_state, model, diameter)
        record(name + "_true_position_velocity", replace(true_position_state, velocity=reference["velocity"] / diameter),
               model, diameter)
        state, _ = model._estimate_state(batch, camera, mask_events=True)
        record(name + "_masked", state, model, diameter)
        # Reverse only the temporal bins within each polarity. Spatial counts,
        # event features' scale, camera, and the box history are held fixed.
        state, _ = model._estimate_state(reversed_batch, camera, mask_events=False)
        record(name + "_reversed_bins", state, model, diameter)
        _, motion = model._box_features(box_past, t_past)
        state = model._decode_state(box_past[:, -1], motion,
                                    box_past.new_zeros((n, model.head[-1].out_features)), camera)
        record(name + "_geometric_prior", state, model, diameter)
        # Preserve the measured center and width. Set height from the upright
        # ellipsoid aspect ratio in this camera, without target pose labels.
        support = .25 * (1 + rays.square()) + (model.half_height**2 - .25) * (
            vertical[..., :2] - rays * vertical[..., 2:]
        ).square()
        image_support = support.clamp_min(1e-6).sqrt() * camera["focal"][:, None] / pixel_scale[:2]
        upright_boxes = box_past.clone()
        upright_boxes[..., 3] = box_past[..., 2] * image_support[..., 1] / image_support[..., 0]
        state, _ = model._estimate_state({**batch, "past": upright_boxes}, camera, mask_events=False)
        record(name + "_width_conditioned_boxes", state, model, diameter)
        # This intervention aligns box geometry with the model's assumed shape.
        oracle_boxes = project_body(tensor(truth["position"][past]) / diameter, tensor(truth["up"][past]),
                                    camera, model.half_height) / pixel_scale
        state, _ = model._estimate_state({**batch, "past": oracle_boxes}, camera, mask_events=False)
        record(name + "_oracle_boxes", state, model, diameter)

    name, model = next(iter(models.items()))
    diameter = configs[name]["model"]["reference_diameter_m"]
    true_state = FlightState(reference["position"] / diameter, reference["up"], reference["velocity"] / diameter,
                             reference["omega"], reference["thrust"] / diameter)
    record("truth_state_rollout", true_state, model, diameter)
    record("truth_state_simulator_drag", true_state, model, diameter, simulator_dynamics=True)
    true_boxes = project_body(tensor(truth["position"][future]) / diameter, tensor(truth["up"][future]),
                              camera, model.half_height) / pixel_scale
    audit["true_pose_reprojection"] = {str(h): summarize_forecast_metrics(true_boxes[:, :s], box_target[:, :s], FRAME)
                                       for h, s in ((400, 12), (800, 24))}
    return audit, out


def projected_motion(state: dict, focal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    position, velocity, acceleration = (state[key] for key in ("position", "velocity", "acceleration"))
    depth = position[:, 2:]
    ray = position[:, :2] / depth
    ray_velocity = (velocity[:, :2] - ray * velocity[:, 2:]) / depth
    ray_acc = (acceleration[:, :2] - ray * acceleration[:, 2:] - 2 * ray_velocity * velocity[:, 2:]) / depth
    return focal * ray_velocity, focal * ray_acc


def physical_errors(predicted: dict, target: dict, focal: torch.Tensor) -> dict:
    tilt = angle(target["up"], target["gravity_up"])
    up_err = angle(predicted["up"], target["up"])
    result = {"position_mae_m": float((predicted["position"] - target["position"]).norm(dim=-1).mean()),
              "bearing_mean_deg": float(angle(predicted["position"], target["position"]).mean()),
              "depth_mean_abs_rel": float(((predicted["position"][:, 2] - target["position"][:, 2]).abs()
                                           / target["position"][:, 2]).mean()),
              "depth_bias_m": float((predicted["position"][:, 2] - target["position"][:, 2]).mean()),
              "up_mean_deg": float(up_err.mean()), "up_upright_baseline_deg": float(tilt.mean()),
              "thrust_mae_m_s2": float((predicted["thrust"] - target["thrust"]).abs().mean()),
              "hover_thrust_baseline_mae_m_s2": float((9.80665 - target["thrust"]).abs().mean())}
    selected = tilt >= 10
    result["tilt_ge10_samples"] = int(selected.sum())
    if selected.any():
        result["up_when_tilted_mean_deg"] = float(up_err[selected].mean())
        result["up_upright_when_tilted_deg"] = float(tilt[selected].mean())
        vertical = target["gravity_up"][selected]
        predicted_up = predicted["up"][selected]
        true_up = target["up"][selected]
        predicted_horizontal = predicted_up - (predicted_up * vertical).sum(-1, keepdims=True) * vertical
        true_horizontal = true_up - (true_up * vertical).sum(-1, keepdims=True) * vertical
        result["predicted_tilt_when_tilted_mean_deg"] = float(angle(predicted_up, vertical).mean())
        result["tilt_horizontal_direction_correct_fraction"] = float(
            ((predicted_horizontal * true_horizontal).sum(-1) > 1e-8).float().mean()
        )
    for key in ("velocity", "acceleration", "omega"):
        result[f"{key}_vector_rmse"] = float((predicted[key] - target[key]).square().sum(-1).mean().sqrt())
        result[f"{key}_zero_baseline_rmse"] = float(target[key].square().sum(-1).mean().sqrt())
    true_motion = projected_motion(target, focal)
    result["image_velocity_true_over_230_px_s_fraction"] = float((true_motion[0].abs().amax(dim=-1) > 230).float().mean())
    result["omega_true_over_120_deg_s_fraction"] = float((target["omega"].norm(dim=-1).rad2deg() > 120).float().mean())
    for key, estimate, real in zip(("velocity", "acceleration"), projected_motion(predicted, focal), true_motion):
        result[f"image_{key}_vector_rmse"] = float((estimate - real).square().sum(-1).mean().sqrt())
        result[f"image_{key}_zero_baseline_rmse"] = float(real.square().sum(-1).mean().sqrt())
        if key == "velocity":
            moving = real.norm(dim=-1) >= 100.
            result["image_velocity_direction_samples"] = int(moving.sum())
            if moving.any():
                dot = (estimate[moving] * real[moving]).sum(-1)
                norm = estimate[moving].norm(dim=-1) * real[moving].norm(dim=-1)
                result["image_velocity_direction_agreement"] = float((dot > 0).float().mean())
                result["image_velocity_direction_mean_cosine"] = float((dot / norm.clamp_min(1.e-8)).mean())
    error_v = predicted["velocity"] - target["velocity"]
    result["velocity_forward_rmse_m_s"] = float(error_v[:, 2].square().mean().sqrt())
    result["velocity_transverse_rmse_m_s"] = float(error_v[:, :2].square().sum(-1).mean().sqrt())
    return result


def matched_diagnostics(captures: dict, models: dict) -> dict:
    """Compare identical physical flight times across render interventions."""
    pairs = [("lateral_wide", "lateral_wide_no_props"), ("lateral_wide", "lateral_tele"),
             ("lateral_wide", "lateral_near"), ("turn_wide", "turn_far"), ("vertical_wide", "vertical_tele"),
             ("yaw_wide", "yaw_near"), ("turn_wide", "turn_wide_moving_camera")]
    results = {}
    for left, right in pairs:
        if left not in captures or right not in captures:
            continue
        a, b = captures[left], captures[right]
        timestamps, i, j = np.intersect1d(a["time_s"], b["time_s"], return_indices=True)
        if not len(timestamps):
            continue
        to_ned = lambda row, key, indices: np.einsum(
            "bij,bj->bi", row["camera_rdf_to_ned"][indices], row[key][indices],
        )
        then = {"paired_anchors": len(timestamps), "models": {}}
        real_pos_a = to_ned(a, "truth_position", i) + a["camera_pos_ned"][i]
        real_pos_b = to_ned(b, "truth_position", j) + b["camera_pos_ned"][j]
        np.testing.assert_allclose(real_pos_a, real_pos_b, atol=1e-5, rtol=0.)
        for name in models:
            up_a, up_b = (to_ned(row, f"{name}_up", ids) for row, ids in ((a, i), (b, j)))
            p_a = to_ned(a, f"{name}_position", i) + a["camera_pos_ned"][i]
            p_b = to_ned(b, f"{name}_position", j) + b["camera_pos_ned"][j]
            then["models"][name] = {
                "up_disagreement_deg": float(angle(torch.from_numpy(up_a), torch.from_numpy(up_b)).mean()),
                "position_disagreement_m": float(np.linalg.norm(p_a - p_b, axis=-1).mean()),
            }
        results[f"{left} / {right}"] = then
    return results


def range_scale_transfer(captures: dict, cases: dict, models: dict) -> dict:
    """Fit one multiplicative scale on wide views and test other static cameras."""
    fit = [name for name, spec in cases.items() if spec["camera"] == "wide"]
    held_out = [name for name in cases if name not in fit]
    if not fit or not held_out:
        return {}

    def values(names: list[str], field: str) -> np.ndarray:
        return np.concatenate([captures[name][field] for name in names])

    truth_fit = values(fit, "truth_position")
    truth_test = values(held_out, "truth_position")
    variants = [*models, *(name + "_geometric_prior" for name in models)]
    result = {"scale_fit_cases": fit, "test_cases": held_out,
              "scale_fit_anchors": len(truth_fit), "test_anchors": len(truth_test), "models": {}}
    for name in variants:
        position_fit = values(fit, f"{name}_position")
        position_test = values(held_out, f"{name}_position")
        scale = float(np.median(truth_fit[:, 2] / position_fit[:, 2]))
        result["models"][name] = {
            "scale": scale,
            "depth_relative_mae_before": float(np.abs(position_test[:, 2] / truth_test[:, 2] - 1).mean()),
            "depth_relative_mae_after": float(np.abs(scale * position_test[:, 2] / truth_test[:, 2] - 1).mean()),
            "position_mae_m_before": float(np.linalg.norm(position_test - truth_test, axis=-1).mean()),
            "position_mae_m_after": float(np.linalg.norm(scale * position_test - truth_test, axis=-1).mean()),
        }
    def depth_per_width_m(names: list[str]) -> np.ndarray:
        width_px = values(names, "anchor_boxes_xywhn")[:, 2] * FRAME[0]
        return values(names, "camera_focal_px")[:, 0] / width_px

    depth_fit, depth_test = depth_per_width_m(fit), depth_per_width_m(held_out)
    width_m = float(np.median(truth_fit[:, 2] / depth_fit))
    result["width_only_geometry"] = {
        "fitted_effective_width_m": width_m,
        "depth_relative_mae_nominal_0_6m_width": float(np.abs(.6 * depth_test / truth_test[:, 2] - 1).mean()),
        "depth_relative_mae_fitted_width": float(np.abs(width_m * depth_test / truth_test[:, 2] - 1).mean()),
    }
    return result


def pooled_forecast(cases: list[dict], counts: list[int]) -> dict:
    total = sum(counts)
    return {
        h: {metric: sum(count * case[h][metric] for case, count in zip(cases, counts)) / total
            for metric in cases[0][h]}
        for h in ("400", "800")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", nargs="*")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--box-mode", choices=("instant", "swept"), default="instant")
    parser.add_argument("--paired-box-modes", action="store_true", help="Score identical anchors in both box modes")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    models, configs, checkpoint_info = {}, {}, {}
    for path in args.checkpoint:
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        config = checkpoint["config"]
        model = RelativePoseModel(config, checkpoint["scenes"]["up_priors"]).to(device).eval()
        data = config["data"]
        if model.pose_history_head is not None or tuple(data["frame_size"]) != FRAME or data["history_ms"] != 400:
            parser.error("Expected a 1280x720 single-crop checkpoint with a 400 ms box history")
        if tuple(model.encoders) != ("event_stack",) or not data["representation_options"]["event_stack"]["split_polarity"]:
            parser.error("Expected one polarity-split event stack")
        if configs and any(data[key] != next(iter(configs.values()))["data"][key] for key in (
            "event_window_ms", "image_sizes", "representation_options", "spatial_cutout",
        )):
            parser.error("Paired checkpoints must use identical event preprocessing")
        if path.parent.name in models or path.parent.name in ("last4", "truth_state_rollout", "truth_state_simulator_drag"):
            parser.error("Use distinct checkpoint run directory names")
        model.load_state_dict(checkpoint["model"])
        models[path.parent.name], configs[path.parent.name] = model, config
        checkpoint_info[path.parent.name] = {"path": str(path), "epoch": checkpoint["epoch"],
                                            "reference_diameter_m": config["model"]["reference_diameter_m"],
                                            "model_drag_per_s": config["model"]["linear_drag_per_s"]}
    suite = json.loads((args.dataset / "suite.json").read_text(encoding="utf-8"))
    if args.case and (unknown := set(args.case) - {spec["case"] for spec in suite}):
        parser.error(f"Unknown cases: {', '.join(sorted(unknown))}")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"checkpoints": checkpoint_info, "stride": args.stride, "box_mode": args.box_mode,
              "paired_box_modes": args.paired_box_modes, "sweep_ns": SWEEP_NS if args.box_mode == "swept" else None, "cases": {}}
    raw = {}
    for spec in suite:
        name = spec["case"]
        if args.case and name not in args.case:
            continue
        path = args.dataset / "captures" / name
        print(f"Auditing {name}", flush=True)
        result, arrays = evaluate_case(path, spec, models, configs, device, args.stride,
                                       args.box_mode, paired=args.paired_box_modes)
        raw[name] = arrays
        report["cases"][name] = {**spec, **result}
        np.savez_compressed(args.output / f"{name}.npz", **arrays)
        write_json(args.output / "report.json", report)
        for key in models:
            item = result["results"][key]
            print(f"  {key}: {result['anchors']} anchors | depth relative error {item['depth_mean_abs_rel']:.3f}"
                  f" | up error {item['up_mean_deg']:.1f}deg | velocity RMSE {item['velocity_vector_rmse']:.2f}m/s",
                  flush=True)
    names = [spec["case"] for spec in suite if spec["case"] in raw and not spec["moving_camera"]
             and spec["propellers"] and spec["vehicle"] == "quad_x"]
    if names:
        all_arrays = {key: torch.from_numpy(np.concatenate([raw[name][key] for name in names])) for key in raw[names[0]]}
        scores = [report["cases"][name] for name in names]
        counts = [case["anchors"] for case in scores]
        variants = [variant for variant in scores[0]["results"] if variant != "last4"]
        width_height = all_arrays["anchor_boxes_xywhn"][:, 2:] * torch.tensor(FRAME)
        pooled = {"cases": names, "vehicle": "quad_x", "anchors": sum(counts), "results": {},
                  "box_height_to_width_median": float(torch.quantile(width_height[:, 1] / width_height[:, 0], .5)),
                  "true_pose_reprojection": pooled_forecast([case["true_pose_reprojection"] for case in scores], counts)}
        report["pooled_static_with_rotors"] = pooled
        fields = ("position", "up", "velocity", "acceleration", "omega", "thrust")
        for model in variants:
            physical = physical_errors({key: all_arrays[f"{model}_{key}"] for key in fields},
                                       {key: all_arrays[f"truth_{key}"] for key in (*fields, "gravity_up")},
                                       all_arrays["camera_focal_px"])
            physical.update(pooled_forecast([case["results"][model] for case in scores], counts))
            pooled["results"][model] = physical
        pooled["results"]["last4"] = pooled_forecast([case["results"]["last4"] for case in scores], counts)
    report["matched_diagnostics"] = matched_diagnostics(raw, models)
    report["range_scale_transfer"] = range_scale_transfer(raw, {name: report["cases"][name] for name in names}, models)
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()

"""Export synchronized native simulator RGB and truth through the pose viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from .model import RelativePoseModel, project_body
from .synthetic_audit import FRAME, HISTORY, calibrated_focal, event_crop_windows, load_capture, project_to_cameras
from .synthetic_swept import TARGET, sweep_projected_endpoints
from .viewer import save_event_context, save_event_preview, write_viewer


def native_instant_boxes(root: Path, manifest: dict) -> dict:
    """Read the end-of-exposure box at each sharp RGB frame."""
    rgb = manifest["rgb"]
    scale = np.tile(np.asarray(FRAME) / manifest["camera"]["image_size_px"], 2)
    boxes = {}
    with (root / rgb.get("instant_annotations_path", rgb["annotations_path"])).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            target = next((obj for obj in row["objects"] if obj["track_id"] == TARGET), None)
            if target is not None:
                x0, y0, x1, y1 = np.asarray(target["bbox_end_xyxy_px"]) * scale
                boxes[row["frame_index"]] = [(x0+x1)/2, (y0+y1)/2, x1-x0, y1-y0]
    return boxes


@torch.inference_mode()
def export(args: argparse.Namespace) -> Path:
    device = torch.device(args.device)
    tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
    models = []
    for checkpoint_path in args.checkpoint:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        model = RelativePoseModel(config, checkpoint["scenes"]["up_priors"]).to(device).eval()
        if model.pose_history_head is not None or tuple(config["data"]["frame_size"]) != FRAME:
            raise ValueError("Use 1280x720 single-crop checkpoints")
        model.load_state_dict(checkpoint["model"])
        label = "Events + box history" if model.encode_box_history or model.use_box_motion else "Events + anchor box"
        models.append((model, config, label, checkpoint["epoch"]))
    first, config, _, _ = models[0]
    data = config["data"]
    for model, cfg, _, _ in models[1:]:
        if model.half_height != first.half_height or any(data[key] != cfg["data"][key] for key in (
            "representations", "event_window_ms", "image_sizes", "representation_options", "spatial_cutout",
        )):
            raise ValueError("Viewer checkpoints must share the event preprocessing and body shape")

    output = args.output
    (output / "images").mkdir(parents=True, exist_ok=True)
    suite = json.loads((args.dataset / "suite.json").read_text(encoding="utf-8"))
    by_name = {spec["case"]: spec for spec in suite}
    names = args.case or sorted(by_name, key=lambda name: name != "lateral_wide")
    if unknown := set(names) - by_name.keys():
        raise ValueError(f"Unknown cases: {', '.join(sorted(unknown))}")
    steps = 12 if args.forecast_ms == 400 else 24
    pixels = np.tile(FRAME, 2)
    examples = []
    for case in names:
        spec = by_name[case]
        root = args.dataset / "captures" / case
        manifest, times, truth, boxes, camera_pos, camera_rot, anchor_size_valid = load_capture(root, spec, args.box_mode)
        instant = {}
        if args.box_mode == "swept":
            box_root = root if spec["propellers"] else root.with_name(case.removesuffix("_no_props"))
            box_manifest = manifest if box_root == root else json.loads((box_root / "manifest.json").read_text(encoding="utf-8"))
            instant = native_instant_boxes(box_root, box_manifest)
        valid = np.isfinite(boxes).all(-1)
        eligible = [i for i in range(HISTORY - 1, len(times) - steps)
                    if valid[i-HISTORY+1:i+steps+1].all() and anchor_size_valid[i]]
        if not eligible:
            raise ValueError(f"No usable windows for {case}")
        n = min(args.examples_per_case, len(eligible))
        positions = np.linspace(0, len(eligible) - 1, n + 2)[1:-1].round().astype(int)
        anchors = np.asarray(eligible)[positions]
        sensor_size = tuple(manifest["camera"]["image_size_px"])
        event_views = []
        with np.load(root / manifest["events"]["path"]) as archive:
            crops = event_crop_windows(archive[manifest["events"]["array"]], boxes[anchors], times[anchors], sensor_size, data)
            for k, (crop, full, window_us, _) in enumerate(crops):
                number = len(examples) + k * len(models)
                event_image = save_event_preview({"event_stack": crop}, output, number)
                context = None
                if data["representation_options"]["event_stack"].get("split_polarity"):
                    context = save_event_context(full, boxes[anchors[k]], data["spatial_cutout"], FRAME,
                                                 sensor_size, window_us, output, number)
                event_views.append((crop, event_image, context))
        focal = calibrated_focal(manifest)
        for k, anchor in enumerate(anchors):
            history = anchor + np.arange(-HISTORY + 1, 1)
            indices = anchor + np.arange(steps + 1)
            query = tensor((times[indices] - times[anchor]) * 1e-9)[None]
            camera = {"center": tensor([FRAME]) * .5, "focal": tensor([[focal, focal]]),
                      "gravity_up": tensor(truth["gravity_up"][anchor:anchor+1])}
            crop, event_image, event_context = event_views[k]
            batch = {"past": tensor(boxes[history])[None], "past_time": tensor((times[history] - times[anchor]) * 1e-9)[None],
                     "events": {"event_stack": crop[None].to(device)}}
            target = boxes[indices] * pixels
            a_pos, a_rot = camera_pos[anchor], camera_rot[anchor]
            true_position = (truth["position_ned"][indices] - a_pos) @ a_rot
            true_up = np.einsum("bi,bij,jk->bk", truth["up"][indices], camera_rot[indices].transpose(0, 2, 1), a_rot)
            frames = []
            for j in sorted(set(range(0, steps + 1, args.frame_step)) | {steps}):
                i = indices[j]
                source = root / "rgb" / manifest["rgb"]["frames"][i]["path"]
                dest = output / "images" / f"{case}_{source.name}"
                if not dest.exists():
                    copyfile(source, dest)
                image = {"url": dest.relative_to(output).as_posix(), "offset_ms": 0, "box_px": target[j].tolist()}
                frame = {"index": j, "time_s": times[i] * 1e-9, "rgb": image, "padded_rgb": image}
                if args.box_mode == "swept":
                    native_index = manifest["rgb"]["frames"][i]["index"]
                    frame["instant_rgb"] = {**image, "box_px": instant.get(native_index)}
                frames.append(frame)
            for model, model_cfg, label, epoch in models:
                diameter = model_cfg["model"]["reference_diameter_m"]
                state, _ = model._estimate_state(batch, camera, mask_events=False)
                trajectory = model.propagate(state, query, camera["gravity_up"])
                p, up, _ = project_to_cameras(trajectory.position, trajectory.up, tensor(a_pos)[None], tensor(a_rot)[None],
                                               tensor(camera_pos[indices])[None], tensor(camera_rot[indices])[None], diameter)
                projected = project_body(p, up, camera, model.half_height)
                if args.box_mode == "swept":
                    projected = torch.cat((projected[:, :1], sweep_projected_endpoints(projected)), dim=1)
                predicted = projected[0].cpu().numpy()
                error = np.linalg.norm(predicted[1:, :2] - target[1:, :2], axis=-1)
                view_frames = frames
                if spec["moving_camera"]:
                    view_frames = [{**frame, "camera": {
                        "origin": ((camera_pos[indices[frame["index"]]] - a_pos) @ a_rot / diameter).tolist(),
                        "basis": (camera_rot[indices[frame["index"]]].T @ a_rot).tolist(),
                    }} for frame in frames]
                examples.append({
                    "label": f"{case.replace('_', ' ')} · {times[anchor]*1e-9:.2f} s · {label}",
                    "scene": case, "annotation_source": f"{args.box_mode} boxes · epoch {epoch}",
                    "frames": view_frames, "times": query[0].tolist(), "diameter_m": diameter,
                    "focal": [focal, focal], "principal_point": [FRAME[0] / 2, FRAME[1] / 2],
                    "past_boxes_px": (boxes[history] * pixels).tolist(), "target_boxes_px": target.tolist(),
                    "projected_boxes_px": predicted.tolist(), "ade_px": float(error.mean()), "fde_px": float(error[-1]),
                    "positions": trajectory.position[0].tolist(), "up_over_time": trajectory.up[0].tolist(),
                    "velocity_over_time": trajectory.velocity[0].tolist(), "acceleration_over_time": trajectory.acceleration[0].tolist(),
                    "angular_velocity": state.angular_velocity[0].tolist(), "specific_thrust": float(state.thrust[0, 0]),
                    "gravity_up": camera["gravity_up"][0].tolist(), "truth_positions": (true_position / diameter).tolist(),
                    "truth_up": true_up.tolist(), "event_preview": event_image, "event_context": event_context,
                })
        print(f"Exported {case}", flush=True)
    payload = {"title": "Synthetic UAV pose", "run_label": f"Frozen FRED checkpoints · {args.forecast_ms} ms forecast · {args.box_mode} boxes",
               "notes": "Positions and directions use the anchor camera's right, down and forward axes. The left view follows the actual simulated camera. RGB frames are synchronized and instantaneous.",
               "frame_size": FRAME, "rgb_offset_ms": 0, "event_window_ms": data["event_window_ms"],
               "body_half_height": first.half_height, "examples": examples, "box_mode": args.box_mode}
    if args.box_mode == "swept":
        payload["notes"] += " Forecast boxes approximate the sweep by unioning consecutive projected shapes."
    if args.box_comparison:
        dest = output / "box_comparison.png"
        if args.box_comparison.resolve() != dest.resolve():
            copyfile(args.box_comparison, dest)
        payload["box_comparison"] = dest.name
    return write_viewer(output, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--examples-per-case", type=int, default=2)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--forecast-ms", type=int, choices=(400, 800), default=800)
    parser.add_argument("--box-mode", choices=("instant", "swept"), default="instant")
    parser.add_argument("--box-comparison", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.examples_per_case, args.frame_step) < 1:
        parser.error("Example count and frame step must be positive")
    torch.set_num_threads(2)
    print(export(args).resolve())


if __name__ == "__main__":
    main()

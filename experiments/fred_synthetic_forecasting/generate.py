"""Generate FRED box labels and UAV simulator replay scenarios."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

from .airframes import FRED_AIRFRAMES, vehicle_spec
from .calibrate import FPS, FRAME_SIZE, draw_clips, draw_replay_clips, draw_warped_clips


FRED_SIZE = np.asarray(FRAME_SIZE)
AIRFRAMES = {
    "quad_compact": .36, "quad_x": .50, "quad_heavy_lift": .90,
    "quad_racer_5in": .25, "quad_plus": .50,
}


def independent_acceleration(labels, physical, rng):
    """Recombine independently drawn anchor states and center-acceleration paths."""
    anchor = (physical.shape[1] - 25 + 12) // 2
    centered_time = np.arange(physical.shape[1]) - anchor
    fit_time = np.arange(-3, 1, dtype=float)
    fit_time -= fit_time.mean()
    centers = physical[..., :2]
    velocity = np.einsum("t,btc->bc", fit_time, centers[:, anchor - 3:anchor + 1])
    velocity /= np.dot(fit_time, fit_time)
    linear = centers[:, anchor:anchor + 1] + centered_time[None, :, None] * velocity[:, None, :]
    relative = centers - linear
    order = rng.permutation(len(centers))
    donor = np.empty_like(order)
    donor[order] = np.roll(order, 1)
    unpaired = linear + relative[donor]
    new_labels = labels.copy()
    new_labels[..., :2] += unpaired - centers
    new_physical = physical.copy()
    new_physical[..., :2] = unpaired
    return new_labels, new_physical


def valid_clips(model, count, rng, quantize_fraction, method, acceleration_prior="fred", **kwargs):
    remaining = count
    for _ in range(max(32, count)):
        batch_size = min(256, max(64, remaining))
        if method == "replay":
            clips, trajectory = draw_replay_clips(model, batch_size, rng, **kwargs)
        else:
            draw = draw_warped_clips if "prototypes" in model else draw_clips
            clips = trajectory = draw(model, batch_size, rng, **kwargs)
        if acceleration_prior == "independent":
            clips, trajectory = independent_acceleration(clips, trajectory, rng)
        for clip, physical in zip(clips, trajectory):
            cx, cy, w, h = clip.T
            width, height = w * FRED_SIZE[0], h * FRED_SIZE[1]
            if (np.max(np.abs(clip[:, :2] - .5)) > .59
                    or np.max(width) > 400 or np.max(height) > 365
                    or np.min(width) < 3 or np.min(height) < 3):
                continue
            lo = np.clip(clip[:, :2] - clip[:, 2:] / 2, 0, 1)
            hi = np.clip(clip[:, :2] + clip[:, 2:] / 2, 0, 1)
            if np.any((hi - lo) * FRED_SIZE < 2):
                continue
            if quantize_fraction and rng.random() < quantize_fraction:
                lo = np.clip(np.round(lo * FRED_SIZE / 7) * 7 / FRED_SIZE, 0, 1)
                hi = np.clip(np.round(hi * FRED_SIZE / 7) * 7 / FRED_SIZE, 0, 1)
                hi = np.minimum(np.maximum(hi, lo + 7 / FRED_SIZE), 1)
                lo = np.maximum(np.minimum(lo, hi - 7 / FRED_SIZE), 0)
            yield np.concatenate(((lo + hi) / 2, hi - lo), axis=1), physical
            remaining -= 1
            if not remaining:
                return
    raise RuntimeError(f"Could not draw {remaining} more visible trajectories from the motion model")


def write_labels(folder, sequence_id, boxes, delay_us=0, track_center_smoothing=0.):
    labels = folder / "Event_YOLO"
    labels.mkdir(parents=True)
    centers = boxes[:, :2]
    if track_center_smoothing:
        padded = np.pad(centers, ((1, 1), (0, 0)), mode="edge")
        centers = centers + track_center_smoothing * (padded[:-2] + padded[2:] - 2 * centers)
        centers = np.clip(centers, boxes[:, 2:] / 2, 1 - boxes[:, 2:] / 2)
    rows = []
    for frame, box in enumerate(boxes):
        t_us = round(frame * 1_000_000 / FPS) + delay_us
        name = f"Video_{sequence_id}_frame_{t_us}.txt"
        (labels / name).write_text("0 " + " ".join(f"{p:.10f}" for p in box) + "\n", encoding="utf-8")
        center = centers[frame] * FRED_SIZE
        size = box[2:] * FRED_SIZE
        x, y = center - size / 2
        rows.append(f"{t_us / 1e6:.6f},{sequence_id},{x:.7f},{y:.7f},{size[0]:.7f},{size[1]:.7f}\n")
    (folder / "cleaned_tracks.txt").write_text("".join(rows), encoding="utf-8")


def scenario_for(boxes, simulator, scenario_dir, rng, image_size, source_rate, proxy_directory=None):
    def relative_to_scenario(path):
        try:
            return Path(os.path.relpath(path, scenario_dir)).as_posix()
        except ValueError:
            # Windows cannot express a relative path across drives.
            return path.as_posix()

    def asset(relative):
        return relative_to_scenario(simulator / relative)

    fov = float(rng.uniform(46, 70))
    if proxy_directory is None:
        airframe = str(rng.choice(list(AIRFRAMES)))
        airframe_span = AIRFRAMES[airframe]
        target_spec = asset(f"vehicles/{airframe}.yaml")
    else:
        airframe = str(rng.choice(list(FRED_AIRFRAMES)))
        airframe_span = FRED_AIRFRAMES[airframe].span
        target_spec = relative_to_scenario(proxy_directory / f"{airframe}.yaml")
    foreground_yaw = float(rng.uniform(-180, 180))
    background = str(rng.choice(["sky", "meadow", "buildings", "trees"], p=[.27, .33, .24, .16]))
    panorama = "mountain_sunset" if rng.random() < .32 else "nordic_meadow"
    camera_pitch = float(rng.uniform(9, 24) if background == "sky" else rng.uniform(-12, 4))
    camera_rate = float(rng.choice([.15, 2., 7., 13.], p=[.19, .23, .42, .16]))
    camera_altitude = float(rng.uniform(4.0, 12.0))
    scene = []
    if background in ("buildings", "trees"):
        models = ("warehouse", "apartment") if background == "buildings" else ("pine", "oak")
        for lateral in range(-2, 3):
            model = str(rng.choice(models))
            scale = float(rng.uniform(.8, 1.8))
            scene.append({
                "name": f"background_{lateral + 2}", "type": "model",
                "model": asset(f"assets/procedural/{model}/{model}.egg"),
                "position_ned_m": [float(rng.uniform(52., 85.)), float(rng.uniform(-4, 4) + lateral * 23), 0.],
                "scale_m": [scale] * 3, "rotation_deg": [0., 0., float(rng.uniform(-30., 30.))],
            })
    focal = image_size[0] / (2 * math.tan(math.radians(fov / 2)))
    first = boxes[0]
    distance = float(focal * airframe_span / max(first[2] * image_size[0], 1))
    return {
        "world": {"gravity_m_s2": 9.80665},
        "simulation": {"dt": .002, "realtime_speed": 1.},
        "environment": {
            "type": "panorama", "texture": asset(f"assets/environments/{panorama}.png"),
            "rotation_deg": float(rng.uniform(0., 360.)),
            "time_of_day": float(rng.uniform(8.5, 15.5)),
        },
        "scene": scene,
        "views": [{"name": "observer-camera", "type": "gimbal", "vehicle": "observer", "gimbal": "camera"}],
        "vehicles": [
            {"name": "observer", "vehicle_spec": asset("vehicles/quad_x.yaml"),
             "initial": {"position_ned_m": [0., 0., -camera_altitude], "euler_deg": [0., camera_pitch, 0.]},
             "show_body": False, "show_propellers": False,
             "gimbal": {"name": "camera", "mount_position_body_m": [0., 0., 0.],
                        "fov_deg": fov, "image_size": list(image_size)}},
            {"name": "target", "vehicle_spec": target_spec,
             "initial": {"position_ned_m": [distance, 0., -camera_altitude],
                         "euler_deg": [0., 0., foreground_yaw]},
             "appearance": {"body_color": [float(rng.uniform(.06, .48)) for _ in range(3)] + [1.]}}
        ],
        "forecasting_replay": {
            "version": 1, "label_rate_hz": FPS, "render_rate_hz": source_rate,
            "boxes_cxcywh": np.around(boxes, 8).tolist(), "nominal_span_m": airframe_span,
            "background": background, "camera_rate_deg_s": camera_rate,
            "camera_pitch_deg": camera_pitch, "camera_altitude_m": camera_altitude,
            "camera_phase_rad": float(rng.uniform(0, math.tau)),
            "target_yaw_deg": foreground_yaw, "target_yaw_rate_deg_s": float(rng.normal(0, 42)),
            "event_camera": {
                "positive_threshold": float(rng.uniform(.14, .25)),
                "negative_threshold": float(rng.uniform(.15, .26)),
                "threshold_std": .015,
                "noise_seed": int(rng.integers(2**30)),
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=740)
    parser.add_argument("--val", type=int, default=150)
    parser.add_argument("--first-id", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=12073)
    parser.add_argument("--dispersion", type=float, default=1.)
    parser.add_argument("--annotation-noise", type=float, default=1.)
    parser.add_argument("--method", choices=("auto", "replay"), default="auto")
    parser.add_argument("--acceleration-prior", choices=("fred", "independent"), default="fred",
                        help="Draw center acceleration jointly with state or independently from another clip")
    parser.add_argument("--airframe-family", choices=("stock", "fred-like"), default="stock",
                        help="Use stock UAVSim airframes or procedural proxies of the FRED UAV families")
    parser.add_argument("--label-delay-ms", type=float, default=0.,
                        help="Shift annotation timestamps while preserving the motion replay clock")
    parser.add_argument("--label-delay-std-ms", type=float, default=0.,
                        help="Add per-scenario variation to the annotation clock offset")
    parser.add_argument("--motion-validation-fraction", type=float, default=0.,
                        help="Reserve this fraction of source folders for synthetic validation trajectories")
    parser.add_argument("--quantize-fraction", type=float, default=0.,
                        help="Fraction of clips with label corners rounded to the FRED annotation grid")
    parser.add_argument("--track-center-smoothing", type=float, default=0.,
                        help="Blend clean track centers with the adjacent annotations on each side")
    parser.add_argument("--render-size", nargs=2, type=int, default=FRAME_SIZE)
    parser.add_argument("--render-rate", type=int, default=120)
    args = parser.parse_args()
    if args.train < 1 or args.val < 1 or args.render_rate < FPS:
        parser.error("Provide positive split counts and a render rate of at least 30 Hz.")
    if min(args.render_size) < 1 or args.render_size[0] * 9 != args.render_size[1] * 16:
        parser.error("--render-size must be a positive 16:9 sensor size.")
    if min(args.annotation_noise, args.dispersion, args.label_delay_ms, args.label_delay_std_ms) < 0:
        parser.error("Noise, dispersion and annotation delay must be nonnegative.")
    if not 0 <= args.quantize_fraction <= 1 or not 0 <= args.motion_validation_fraction < 1:
        parser.error("Quantization and motion-validation fractions must be between zero and one.")
    if not 0 <= args.track_center_smoothing <= .5:
        parser.error("Track center smoothing must be between zero and one half.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output directory is not empty: {args.output}")
    output = args.output.resolve()
    simulator = args.simulator.resolve()
    scenario_dir = output / "scenarios"
    splits_dir = output / "dataset_splits"
    scenario_dir.mkdir(parents=True)
    splits_dir.mkdir()
    proxy_directory = None
    if args.airframe_family == "fred-like":
        proxy_directory = output / "airframes"
        proxy_directory.mkdir()
        for name, airframe in FRED_AIRFRAMES.items():
            path = proxy_directory / f"{name}.yaml"
            path.write_text(yaml.safe_dump({"vehicle": vehicle_spec(airframe)}, sort_keys=False), encoding="utf-8")
    with np.load(args.model) as package:
        motion_model = dict(package)
    if args.method == "replay" and "prototypes" not in motion_model:
        parser.error("Replay generation requires a calibrated prototype package.")
    if int(motion_model["length"]) < 37:
        parser.error("The calibrated model must contain at least 37 label frames.")
    generator = np.random.default_rng(args.seed)
    clock_rng = np.random.default_rng(args.seed ^ 0xC10C)
    partitions = {}
    if args.motion_validation_fraction:
        source = motion_model.get("source_folders")
        if source is None or len(np.unique(source)) < 2:
            parser.error("Motion validation requires a prototype model with multiple source folders.")
        folders = np.unique(source)
        count = np.clip(round(len(folders) * args.motion_validation_fraction), 1, len(folders) - 1)
        val_folders = generator.choice(folders, size=count, replace=False)
        val_mask = np.isin(source, val_folders)
        for split, mask in (("train", ~val_mask), ("val", val_mask)):
            partitions[split] = motion_model | {"prototypes": motion_model["prototypes"][mask]}
            (splits_dir / f"{split}_motion_sources.txt").write_text(
                "\n".join(np.unique(source[mask])) + "\n", encoding="utf-8",
            )
    for split, count, first_id in (
        ("train", args.train, args.first_id), ("val", args.val, args.first_id + args.train)
    ):
        ids = range(first_id, first_id + count)
        clips = valid_clips(partitions.get(split, motion_model), count, generator, args.quantize_fraction,
                            args.method, args.acceleration_prior, dispersion=args.dispersion,
                            annotation_noise=args.annotation_noise)
        for sequence_id in ids:
            boxes, physical = next(clips)
            delay_ms = args.label_delay_ms
            if args.label_delay_std_ms:
                delay_ms = max(0., delay_ms + clock_rng.normal(0., args.label_delay_std_ms))
            delay_us = round(delay_ms * 1000)
            write_labels(output / str(sequence_id), sequence_id, boxes, delay_us, args.track_center_smoothing)
            spec = scenario_for(physical, simulator, scenario_dir, generator, args.render_size, args.render_rate,
                                proxy_directory)
            spec["forecasting_replay"]["acceleration_prior"] = args.acceleration_prior
            spec["forecasting_replay"]["label_delay_us"] = delay_us
            (scenario_dir / f"{sequence_id}.yaml").write_text(
                yaml.safe_dump(spec, sort_keys=False), encoding="utf-8",
            )
        (splits_dir / f"{split}.txt").write_text("".join(f"{i}/\n" for i in ids), encoding="utf-8")
    options = vars(args) | {"model": str(args.model.resolve()), "simulator": str(simulator), "output": str(output)}
    (output / "generation.json").write_text(json.dumps(options, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {args.train} training and {args.val} validation scenarios in {output}.")


if __name__ == "__main__":
    main()

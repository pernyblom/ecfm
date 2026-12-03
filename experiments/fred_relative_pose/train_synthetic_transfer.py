"""Train the existing single-crop model from simulator images and boxes only."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import Dataset
import yaml

from .synthetic_audit import FRAME, UP_NED, calibrated_focal, make_crops, rotation, rows_at_rgb
from .synthetic_swept import swept_target_boxes
from .train import fit, write_json


CONFIG = Path(__file__).with_name("configs") / "synthetic_transfer.yaml"


def random_for(name: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(name.encode()).digest()
    return np.random.default_rng([seed, int.from_bytes(digest[:4], "little")])


def scene_data(name: str, path: Path, config: dict) -> dict:
    data, domain = config["data"], config["synthetic"]
    cache_dir = Path(domain["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    signature = {"path": str(path.resolve()), "manifest": (path / "manifest.json").stat().st_mtime_ns,
                 "data": data, "padding": domain["box_padding_wh"], "seed": config["train"]["seed"], "format": 1}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    cache_path = cache_dir / f"{name.replace(':', '_')}_{key}.npz"
    if cache_path.is_file():
        with np.load(cache_path) as archive:
            return dict(archive.items())
    manifest, rows = rows_at_rgb(path)
    cameras = [row["camera_pose_global_ned"] for row in rows]
    positions = np.asarray([camera["position_ned_m"] for camera in cameras])
    quaternions = np.asarray([camera["quaternion_camera_frd_to_ned_wxyz"] for camera in cameras])
    if not (np.allclose(positions, positions[0], atol=1e-4) and np.allclose(quaternions, quaternions[0], atol=1e-5)):
        raise ValueError(f"Transfer training requires a fixed camera in {name}")
    up = UP_NED @ rotation(quaternions[:1])[0][:, [1, 2, 0]]
    times = np.asarray([row["timestamp_ns"] for row in rows])
    boxes = swept_target_boxes(path, manifest).astype(np.float32)
    rng = random_for(name + "/annotations", config["train"]["seed"])
    pad = rng.uniform(*np.asarray(domain["box_padding_wh"]).T)
    boxes[:, 2:] *= pad
    edges = np.clip(np.concatenate((boxes[:, :2] - boxes[:, 2:]/2, boxes[:, :2] + boxes[:, 2:]/2), axis=-1), 0, 1)
    boxes = np.concatenate(((edges[:, :2] + edges[:, 2:])/2, edges[:, 2:] - edges[:, :2]), axis=-1)
    h, f = [round(data[key] / (1000 * data["label_period_s"])) for key in ("history_ms", "forecast_ms")]
    visible = np.isfinite(boxes).all(-1)
    anchors = np.asarray([i for i in range(h - 1, len(times) - f) if visible[i-h+1:i+f+1].all()
                          and (boxes[i, 2:] * FRAME >= data["min_anchor_size_px"]).all()], dtype=int)
    if not len(anchors):
        raise ValueError(f"No usable static tracklets in {name}")
    past, future = anchors[:, None] + np.arange(1-h, 1), anchors[:, None] + np.arange(1, f+1)
    with np.load(path / manifest["events"]["path"]) as archive:
        crops, _ = make_crops(archive[manifest["events"]["array"]], boxes[anchors], times[anchors],
                              tuple(manifest["camera"]["image_size_px"]), data)
    arrays = {"past": boxes[past], "future": boxes[future], "anchor_ns": times[anchors], "up": up,
              "past_time": ((times[past] - times[anchors, None]) * 1e-9).astype(np.float32),
              "future_time": ((times[future] - times[anchors, None]) * 1e-9).astype(np.float32),
              "focal": np.array(calibrated_focal(manifest)), "events": crops.numpy().astype(np.float16), "padding": pad}
    pending = NamedTemporaryFile(dir=cache_dir, suffix=".pending", delete=False)
    temp = Path(pending.name)
    try:
        with pending as stream:
            np.savez_compressed(stream, **arrays)
        try:
            temp.replace(cache_path)
        except PermissionError:
            if not cache_path.is_file():
                raise
    finally:
        temp.unlink(missing_ok=True)
    print(f"Cached {name}: {len(anchors)} tracklets", flush=True)
    return arrays


class SyntheticTracklets(Dataset):
    def __init__(self, names: list[str], arrays: dict, diameters: dict, scene_ids: dict, cap: int | None, seed: int):
        self.arrays, self.diameters, self.scene_ids = arrays, diameters, scene_ids
        self.items = []
        for name in names:
            order = random_for(name + "/anchors", seed).permutation(len(arrays[name]["anchor_ns"]))
            self.items.extend((name, int(i)) for i in sorted(order[:cap]))
        self.count_by_scene = self.count_by_folder = dict(Counter(name for name, _ in self.items))
        self.sample_digest = hashlib.sha256("\n".join(f"{name}/{arrays[name]['anchor_ns'][i]}" for name, i in self.items).encode()).hexdigest()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        name, i = self.items[index]
        row = self.arrays[name]
        return {key: row[key][i] for key in ("past", "future", "past_time", "future_time")} | {
            "scene": self.scene_ids[name], "reference_diameter_m": self.diameters[name],
            "events": {"event_stack": row["events"][i].astype(np.float32)},
        }


def priors(name: str, row: dict, spec: dict, domain: dict, seed: int) -> dict:
    rng = random_for(name + "/camera-size", seed)
    up = row["up"]
    axis = np.cross(up, np.array([1., 0., 0.]))
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0, 2*np.pi)
    tangent = np.cos(angle)*axis + np.sin(angle)*np.cross(up, axis)
    up_error = rng.uniform(*domain["camera_up_error_deg"])
    radians = np.deg2rad(up_error)
    noisy_up = np.cos(radians)*up + np.sin(radians)*tangent
    focal = row["focal"] * np.exp(rng.uniform(-domain["focal_log_error"], domain["focal_log_error"], 2))
    center = np.asarray(FRAME)/2 + rng.uniform(-1, 1, 2) * domain["principal_point_error_px"]
    spans = {"quad_x": .67, "quad_racer_5in": .351}
    span = spec.get("nominal_span_m", spans.get(spec["vehicle"], .6))
    diameter = np.float32(span * rng.uniform(*domain["diameter_scale"]))
    return {"up": noisy_up.tolist(), "up_error_deg": up_error, "focal_px": focal.tolist(), "true_focal_px": float(row["focal"]),
            "center_px": center.tolist(), "diameter_m": diameter, "reference_span_m": span, "padding": row["padding"].tolist()}


def run(config: dict, scale: str, cap: int | None) -> None:
    domain, settings = config["synthetic"], config["train"]
    data, model = config["data"], config["model"]
    if (data.get("history_event_cutouts") or data["representations"] != ["event_stack"]
            or not all(model[key] for key in ("use_events", "use_box_motion", "encode_box_history"))):
        raise ValueError("Synthetic transfer uses one event stack and encoded box history")
    seed = int(settings["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(settings["torch_threads"])
    torch.set_float32_matmul_precision("high")
    output = Path(settings["output_dir"])
    if any((output / name).exists() for name in ("metrics.jsonl", "last.pt", "best.pt")):
        raise FileExistsError(f"Choose a fresh output directory instead of replacing {output}")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(settings["device"])
    clips = {}
    for group, directory in domain["roots"].items():
        if group == "varied" and scale != "expanded":
            continue
        root = Path(directory)
        for spec in json.loads((root / "suite.json").read_text(encoding="utf-8")):
            if not spec["moving_camera"] and spec["propellers"]:
                clips[f"{group}:{spec['case']}"] = (root / "captures" / spec["case"], spec)
    val = domain["validation"]
    train = domain["pilot"] if scale == "pilot" else [name for name in clips if name not in val]
    if set(train) & set(val):
        raise ValueError("Training and validation clips must be disjoint")
    names = [*train, *val]
    arrays = {name: scene_data(name, clips[name][0], config) for name in names}
    camera = {name: priors(name, arrays[name], clips[name][1], domain, seed) for name in names}
    config["camera"].update(scene_focal_prior_px=[camera[n]["focal_px"] for n in names],
                            scene_center_prior_px=[camera[n]["center_px"] for n in names])
    scenes = {"names": names, "up_priors": [camera[n]["up"] for n in names], "by_folder": {n: n for n in names}}
    splits = {"train": train, "val": val, "training_domain": "synthetic", "scale": scale}
    diameters = {n: camera[n]["diameter_m"] for n in names}
    report = {name: {**camera[name], "diameter_m": float(diameters[name]), "vehicle": clips[name][1]["vehicle"],
                     "path": str(clips[name][0]), "motion": clips[name][1]["motion"]} for name in names}
    write_json(output / "scene_priors.json", report)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    ids = {n: i for i, n in enumerate(names)}
    train_data = SyntheticTracklets(train, arrays, diameters, ids, cap, seed)
    val_data = SyntheticTracklets(val, arrays, diameters, ids, None, seed)
    print(f"{scale}: {len(train_data)} train / {len(val_data)} val windows across {len(train)}/{len(val)} clips", flush=True)
    fit(config, scenes, splits, train_data, val_data, output, device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--scale", choices=("pilot", "existing", "expanded"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap", type=int, help="Maximum training windows per clip")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.cap, args.epochs)):
        parser.error("The cap and epoch count must be positive")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config["train"]["output_dir"] = str(args.output)
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    run(config, args.scale, args.cap)


if __name__ == "__main__":
    main()

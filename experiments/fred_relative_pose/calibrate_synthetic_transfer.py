"""Fit FRED scene cameras with a frozen synthetic single-crop model."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path

import torch
from torch.func import functional_call
from torch.utils.data import DataLoader

from experiments.kalman_ml_forecasting.metrics import summarize_forecast_metrics
from experiments.kalman_ml_forecasting.models.kalman_residual import last_four_constant_velocity_forecast
from experiments.kalman_ml_forecasting.utils.config import read_split_file

from .data import PoseTracklets, to_device
from .eval_synthetic_transfer import PREPROCESSING, load_model
from .model import RelativePoseModel, SceneCameras
from .train import reprojection_loss, save_checkpoint, write_json


CAMERA_ABLATIONS = {"intrinsics_only": (0, 1, 2, 3), "up_only": (4, 5), "intrinsics_and_up": tuple(range(6))}
SEED = 16431
STEPS = {400: 12, 800: 24}


@torch.no_grad()
def cache_observations(dataset, model, reference_model, device, workers):
    loader = DataLoader(dataset, batch_size=96, num_workers=workers, pin_memory=device.type == "cuda")
    rows = []
    for raw in loader:
        batch = to_device(raw, device)
        motion, controls = model._single_crop_controls(batch["past"], batch["past_time"], batch["events"])
        reference = reference_model(batch)["boxes_px"][:, 1:]
        del batch["events"]
        rows.append({**batch, "motion": motion, "controls": controls, "fred_reference_px": reference})
    return {key: torch.cat([row[key] for row in rows]) for key in rows[0]}


def replay(model: RelativePoseModel, batch: dict, camera: dict) -> dict:
    state = model._decode_state(batch["past"][:, -1], batch["motion"], batch["controls"], camera)
    return model._rollout_state(state, batch["controls"], batch["future_time"], camera)


def fit_camera(model, cameras, data, loss_config, columns, iterations):
    basis = torch.eye(6, device=cameras.offsets.device)[list(columns)]
    active = torch.nn.Parameter(cameras.offsets.new_zeros((len(cameras.offsets), len(columns))))
    optimizer = torch.optim.LBFGS([active], max_iter=iterations, history_size=12, line_search_fn="strong_wolfe")
    calls = 0

    def objective():
        camera = functional_call(cameras, {"offsets": active @ basis}, (data["scene"],))
        return reprojection_loss(replay(model, data, camera), data, cameras.frame_size, loss_config)

    def closure():
        nonlocal calls
        calls += 1
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        return loss

    with torch.no_grad():
        before = float(objective())
    optimizer.step(closure)
    with torch.no_grad():
        after = float(objective())
        offsets = (active @ basis).detach()
    if not torch.isfinite(offsets).all() or not (after <= before + 1e-6):
        raise RuntimeError(f"Camera optimization did not improve the training objective for {columns}")
    return offsets, {"loss_before": before, "loss_after": after, "closure_calls": calls}


@torch.no_grad()
def score(model, table, reference_model, data, offsets, scene_names, frame_size):
    scale = table.frame_size.repeat(2)
    scene = data["scene"]
    forecasts = {
        "last4": last_four_constant_velocity_forecast(data["past"], data["past_time"], data["future_time"]),
        "fred_trained_reference": data["fred_reference_px"] / scale,
        "synthetic_with_fred_trained_cameras": replay(model, data, reference_model.cameras(scene))["boxes_px"][:, 1:] / scale,
    }
    for name, value in offsets.items():
        camera = functional_call(table, {"offsets": value}, (scene,))
        forecasts[name] = replay(model, data, camera)["boxes_px"][:, 1:] / scale

    def score_group(mask):
        return {str(horizon): {name: summarize_forecast_metrics(box[mask, :steps], data["future"][mask, :steps], frame_size)
                               for name, box in forecasts.items()} for horizon, steps in STEPS.items()}

    metrics = score_group(slice(None))
    by_scene = {scene_names[i]: {"windows": int((scene == i).sum()), "metrics": score_group(scene == i)}
                for i in scene.unique().tolist()}
    return {"windows": len(scene), "metrics": metrics, "by_scene": by_scene}


@torch.no_grad()
def describe_cameras(table, offsets, names, fit_counts, holdout_counts):
    ids = torch.arange(len(names), device=table.offsets.device)
    results = {}
    for mode, value in offsets.items():
        camera = functional_call(table, {"offsets": value}, (ids,))
        angle = torch.atan2(torch.linalg.cross(camera["gravity_up"], table.up_prior).norm(dim=-1),
                            (camera["gravity_up"] * table.up_prior).sum(-1)).rad2deg()
        results[mode] = {
            name: {"focal_px": camera["focal"][i].tolist(), "principal_point_px": camera["center"][i].tolist(),
                   "camera_up": camera["gravity_up"][i].tolist(), "up_shift_deg": float(angle[i]),
                   "fit_windows": fit_counts.get(i, 0), "holdout_windows": holdout_counts.get(i, 0)}
            for i, name in enumerate(names)
        }
    return results


def calibrate(checkpoint: Path, reference_path: Path, output: Path, device, cap: int, workers: int, iterations: int):
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    synthetic, model = load_model(checkpoint, device)
    reference, reference_model = load_model(reference_path, device)
    model.requires_grad_(False)
    reference_model.requires_grad_(False)
    data = deepcopy(reference["config"]["data"])
    if synthetic["splits"].get("training_domain") != "synthetic" or any(
        synthetic["config"]["data"][key] != data[key] for key in PREPROCESSING
    ):
        raise ValueError("Expected a synthetic-only checkpoint with matching FRED input preprocessing")
    split_file = Path(data["split_files"]["train"])
    folders = read_split_file(split_file)
    fit_folders = set(reference["splits"]["train"])
    holdout_folders = set(reference["splits"]["val"])
    if fit_folders & holdout_folders or (fit_folders | holdout_folders) - set(folders):
        raise ValueError("Expected disjoint sequence partitions within the canonical FRED training split")
    data["forecast_ms"] = 800
    data.setdefault("max_samples_per_sequence", {})["test"] = cap
    data["history_event_cutouts"] = False
    scenes = reference["scenes"]
    dataset = PoseTracklets(data, folders, scenes, split="test", seed=SEED, use_events=True)
    samples = [sample["folder"] for sample in dataset.forecast.samples]
    if set(samples) - (fit_folders | holdout_folders):
        raise ValueError("Reference split does not partition all usable FRED windows")
    obs = cache_observations(dataset, model, reference_model, device, workers)
    fit_mask = torch.tensor([folder in fit_folders for folder in samples], device=device)
    fit = {key: value[fit_mask] for key, value in obs.items()}
    hold = {key: value[~fit_mask] for key, value in obs.items()}
    fit_scenes, fit_counts = fit["scene"].unique(return_counts=True)
    hold_scenes, hold_counts = hold["scene"].unique(return_counts=True)
    if not len(fit_scenes) or not len(hold_scenes) or set(hold_scenes.tolist()) - set(fit_scenes.tolist()):
        raise ValueError("Each scene in the holdout needs calibration windows in a separate sequence")
    print(f"Camera fit: {len(fit['scene'])} windows / {len(fit_scenes)} scenes. "
          f"Holdout: {len(hold['scene'])} windows / {len(hold_scenes)} scenes.", flush=True)

    camera_config = reference["config"]["camera"]
    table = SceneCameras(data["frame_size"], scenes["up_priors"], camera_config).to(device).requires_grad_(False)
    train_steps = STEPS[400]
    short_fit = {**fit, "future": fit["future"][:, :train_steps], "future_time": fit["future_time"][:, :train_steps]}
    offsets, fits = {"prior": torch.zeros_like(table.offsets)}, {}
    for name, columns in CAMERA_ABLATIONS.items():
        offsets[name], fits[name] = fit_camera(model, table, short_fit, synthetic["config"]["loss"], columns, iterations)
        print(f"{name} fit loss {fits[name]['loss_before']:.5f} -> {fits[name]['loss_after']:.5f}", flush=True)

    frame = tuple(data["frame_size"])
    results = {"fit": score(model, table, reference_model, fit, offsets, scenes["names"], frame),
               "holdout": score(model, table, reference_model, hold, offsets, scenes["names"], frame)}
    for name in results["holdout"]["metrics"]["400"]:
        cells = [f"{h} ms ADE {results['holdout']['metrics'][str(h)][name]['ade_center_px']:.2f} px" for h in STEPS]
        print(name, " | ".join(cells), flush=True)
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor.cpu(), synthetic["model"][name]):
            raise RuntimeError(f"Frozen checkpoint tensor changed: {name}")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "results.json", {
        "synthetic_checkpoint": str(checkpoint), "synthetic_checkpoint_sha256": checkpoint_hash,
        "fred_reference_checkpoint": str(reference_path), "split_file": str(split_file), "seed": SEED,
        "cap_per_sequence": cap, "tracklet_sha256": dataset.sample_digest,
        "fit_sequences": sorted(fit_folders & set(samples), key=int),
        "holdout_sequences": sorted(holdout_folders & set(samples), key=int),
        "unscored_sequences": sorted(set(folders) - set(samples), key=int),
        "fit_horizon_ms": 400, "max_lbfgs_iterations": iterations, "frame_size_px": list(frame),
        "reference_diameter_m": synthetic["config"]["model"]["reference_diameter_m"],
        "optimization": fits, "results": results,
    })
    write_json(output / "cameras.json", describe_cameras(table, offsets, scenes["names"],
               dict(zip(fit_scenes.tolist(), fit_counts.tolist())), dict(zip(hold_scenes.tolist(), hold_counts.tolist()))))
    camera_states = {name: {**{k: v.cpu() for k, v in table.state_dict().items()}, "offsets": value.cpu()}
                     for name, value in offsets.items()}
    save_checkpoint(output / "camera_calibration.pt", {"camera_states": camera_states, "camera_config": camera_config,
                    "frame_size": list(frame), "scenes": scenes, "synthetic_checkpoint": str(checkpoint),
                    "synthetic_checkpoint_sha256": checkpoint_hash})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fred-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cap", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.cap < 1 or args.workers < 0 or args.iterations < 1:
        parser.error("The cap and iteration count must be positive, and workers must be nonnegative")
    if args.output.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    calibrate(args.checkpoint, args.fred_reference, args.output, torch.device(args.device), args.cap, args.workers, args.iterations)


if __name__ == "__main__":
    main()

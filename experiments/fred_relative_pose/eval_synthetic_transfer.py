"""Evaluate frozen synthetic-only weights on the canonical FRED training split."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from experiments.kalman_ml_forecasting.metrics import summarize_forecast_metrics
from experiments.kalman_ml_forecasting.models.kalman_residual import last_four_constant_velocity_forecast
from experiments.kalman_ml_forecasting.utils.config import read_split_file

from .data import PoseTracklets, to_device
from .model import RelativePoseModel, SceneCameras
from .train import write_json


PREPROCESSING = ("frame_size", "history_ms", "event_window_ms", "representations", "image_sizes",
                 "representation_options", "spatial_cutout")


def load_model(path: Path, device: torch.device) -> tuple[dict, RelativePoseModel]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = RelativePoseModel(state["config"], state["scenes"]["up_priors"]).to(device).eval()
    model.load_state_dict(state["model"])
    if model.pose_history_head is not None or not model.encode_box_history or not model.encoders:
        raise ValueError(f"Expected box history and one event crop in {path}")
    return state, model


@torch.inference_mode()
def evaluate(paths: list[Path], reference_path: Path, output: Path, device: torch.device,
             cap: int | None, workers: int) -> None:
    reference, reference_model = load_model(reference_path, device)
    data = deepcopy(reference["config"]["data"])
    split_file = Path(data["split_files"]["train"])
    folders = read_split_file(split_file)
    data["forecast_ms"] = 800
    data.setdefault("max_samples_per_sequence", {})["test"] = cap
    data["history_event_cutouts"] = False
    models, checkpoint_rows = {}, {}
    for path in paths:
        name = path.parent.name
        if name in models:
            raise ValueError("Give each synthetic checkpoint a distinct run directory")
        state, model = load_model(path, device)
        if state["splits"].get("training_domain") != "synthetic":
            raise ValueError(f"Expected a synthetic-only checkpoint in {path}")
        if any(state["config"]["data"][key] != data[key] for key in PREPROCESSING):
            raise ValueError(f"Synthetic and FRED preprocessing must match in {path}")
        models[name] = model
        checkpoint_rows[name] = {"path": str(path), "epoch": state["epoch"],
                                 "train_windows": sum(state["splits"]["tracklets_by_sequence"]["train"].values()),
                                 "train_clips": len(state["splits"]["train"])}
    seed = 16431
    dataset = PoseTracklets(data, folders, reference["scenes"], split="test", seed=seed, use_events=True)
    loader = DataLoader(dataset, batch_size=96, num_workers=workers, pin_memory=device.type == "cuda")
    camera_priors = SceneCameras(data["frame_size"], reference["scenes"]["up_priors"], reference["config"]["camera"]).to(device)
    scale = reference_model.cameras.frame_size.repeat(2)
    sums = defaultdict(lambda: defaultdict(float))
    count = 0
    start = time.perf_counter()
    for i, raw in enumerate(loader, 1):
        batch = to_device(raw, device)
        shared_camera = camera_priors(batch["scene"])
        predictions = {"last4": last_four_constant_velocity_forecast(batch["past"], batch["past_time"], batch["future_time"]),
                       "fred_reference_shared_priors": reference_model(batch, camera=shared_camera)["boxes_px"][:, 1:] / scale,
                       "fred_reference_fitted_camera": reference_model(batch)["boxes_px"][:, 1:] / scale}
        for name, model in models.items():
            predictions[name] = model(batch, camera=shared_camera)["boxes_px"][:, 1:] / scale
            predictions[f"{name}_masked_events"] = model(batch, camera=shared_camera, mask_events=True)["boxes_px"][:, 1:] / scale
        count += len(batch["past"])
        for horizon, steps in ((400, 12), (800, 24)):
            target = batch["future"][:, :steps]
            for name, prediction in predictions.items():
                values = summarize_forecast_metrics(prediction[:, :steps], target, tuple(data["frame_size"]))
                for metric, value in values.items():
                    sums[horizon, name][metric] += len(target) * value
        if i == 1 or i % 60 == 0:
            print(f"FRED {i}/{len(loader)} | {count} windows | {count / (time.perf_counter()-start):.1f} windows/s", flush=True)
    results = {str(h): {name: {metric: total / count for metric, total in sums[h, name].items()}
                        for name in predictions} for h in (400, 800)}
    report = {"split_file": str(split_file), "evaluation_seed": seed, "windows": count,
              "max_windows_per_sequence": cap, "sequences": len(dataset.count_by_folder),
              "unscored_sequences": [id for id in folders if id not in dataset.count_by_folder],
              "tracklets_by_sequence": dataset.count_by_folder, "tracklet_sha256": dataset.sample_digest,
              "frame_size_px": data["frame_size"], "checkpoints": checkpoint_rows,
              "fred_reference": {"path": str(reference_path), "epoch": reference["epoch"],
                                 "note": "Trained and camera-fitted on sequences from this FRED split"},
              "camera_protocol": "Synthetic models use reviewed FRED up priors, global focal prior and centered principal point. No FRED fitting.",
              "results": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    for name in predictions:
        print(name, " | ".join(f"{h} ms ADE {results[str(h)][name]['ade_center_px']:.2f} px" for h in (400, 800)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    parser.add_argument("--fred-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=64, help="Windows per sequence. Use 0 for every eligible window.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.cap < 0 or args.workers < 0:
        parser.error("The cap and worker count must be nonnegative")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    evaluate(args.checkpoint, args.fred_reference, args.output, torch.device(args.device), args.cap or None, args.workers)


if __name__ == "__main__":
    main()

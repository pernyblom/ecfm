from __future__ import annotations

import argparse
import atexit
import faulthandler
from dataclasses import dataclass
import json
import sys
from pathlib import Path
from typing import Dict, List, TextIO

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import default_collate
from ecfm.utils.tensor_utils import to_device

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.kalman_ml_forecasting.data.track_dataset import (
    KalmanForecastSample,
    TrackKalmanForecastDataset,
)
from experiments.kalman_ml_forecasting.data.cache_precompute import initialize_input_worker
from experiments.kalman_ml_forecasting.metrics import summarize_forecast_metrics
from experiments.kalman_ml_forecasting.models.factory import build_model
from experiments.kalman_ml_forecasting.models.kalman_filter import kalman_config_from_dict, kalman_forecast
from experiments.kalman_ml_forecasting.models.kalman_residual import last_four_constant_velocity_forecast
from experiments.kalman_ml_forecasting.utils.config import (
    resolve_event_image_options,
    load_config,
    read_split_file,
    resolve_representation_sequences,
    resolve_representation_image_sizes,
    resolve_representation_source_image_sizes,
)


class _TeeStream:
    def __init__(self, *streams: TextIO) -> None:
        self._streams = streams

    @property
    def encoding(self) -> str | None:
        return getattr(self._streams[0], "encoding", None)

    @property
    def errors(self) -> str | None:
        return getattr(self._streams[0], "errors", None)

    def write(self, text: str) -> int:
        for stream in self._streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(getattr(stream, "isatty", lambda: False)() for stream in self._streams)

    def fileno(self) -> int:
        return self._streams[0].fileno()


def _configure_output_logging(cfg: Dict, config_path: Path) -> None:
    train_cfg = cfg.get("train", {})
    raw_log_file = train_cfg.get("log_file")
    if raw_log_file is None or str(raw_log_file).strip() == "":
        return
    log_file = Path(str(raw_log_file))
    if not log_file.is_absolute():
        log_file = Path.cwd() / log_file
    mode = str(train_cfg.get("log_file_mode", "w")).lower()
    if mode not in {"w", "a"}:
        raise ValueError(f"train.log_file_mode must be 'w' or 'a', got {mode!r}")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handle = log_file.open(mode, encoding="utf-8")
    stdout = sys.stdout
    stderr = sys.stderr
    sys.stdout = _TeeStream(stdout, handle)  # type: ignore[assignment]
    sys.stderr = _TeeStream(stderr, handle)  # type: ignore[assignment]

    def _close_log() -> None:
        sys.stdout = stdout
        sys.stderr = stderr
        handle.close()

    atexit.register(_close_log)
    print(f"Logging stdout/stderr to {log_file}")
    print(f"Config: {config_path}")


@dataclass
class Batch:
    inputs: Dict[str, torch.Tensor]
    past_boxes: torch.Tensor
    future_boxes: torch.Tensor
    past_times_s: torch.Tensor
    future_times_s: torch.Tensor
    frame_keys: List[str]
    frame_times_s: List[float]
    track_ids: List[int]
    input_paths: List[Dict[str, object]]

    def pin_memory(self) -> Batch:
        self.inputs = {name: tensor.pin_memory() for name, tensor in self.inputs.items()}
        self.past_boxes = self.past_boxes.pin_memory()
        self.future_boxes = self.future_boxes.pin_memory()
        self.past_times_s = self.past_times_s.pin_memory()
        self.future_times_s = self.future_times_s.pin_memory()
        return self


def _collate(batch: List[KalmanForecastSample]) -> Batch:
    reps = batch[0].inputs.keys()
    return Batch(
        inputs={rep: default_collate([b.inputs[rep] for b in batch]) for rep in reps},
        past_boxes=torch.stack([b.past_boxes for b in batch], dim=0),
        future_boxes=torch.stack([b.future_boxes for b in batch], dim=0),
        past_times_s=torch.stack([b.past_times_s for b in batch], dim=0),
        future_times_s=torch.stack([b.future_times_s for b in batch], dim=0),
        frame_keys=[b.frame_key for b in batch],
        frame_times_s=[b.frame_time_s for b in batch],
        track_ids=[b.track_id for b in batch],
        input_paths=[b.input_paths for b in batch],
    )


def _box_augmentation_for_split(data_cfg: Dict, split: str) -> Dict:
    augmentation_cfg = dict(data_cfg.get("box_augmentation") or {})
    splits_raw = augmentation_cfg.get("splits", ["train"])
    if isinstance(splits_raw, str):
        splits = {splits_raw}
    else:
        splits = {str(item) for item in splits_raw}
    return augmentation_cfg if "all" in splits or split in splits else {}


def _build_dataset(
    cfg: Dict,
    split: str,
    *,
    split_file_key: str | None = None,
    folders_override: List[str] | None = None,
) -> TrackKalmanForecastDataset:
    data_cfg = cfg["data"]
    split_files = data_cfg.get("split_files")
    file_key = split_file_key or split
    folders = (
        folders_override
        if folders_override is not None
        else read_split_file(Path(split_files[file_key]))
        if split_files and split_files.get(file_key)
        else None
    )
    if data_cfg.get('backend') == 'raw':
        if folders is None:
            raise ValueError(f'RAW task split {file_key!r} requires an explicit split file or folder override')
        from experiments.hierarchical_mae.fred_tasks import RawFredForecastDataset
        maximum = data_cfg.get(f'max_samples_{split}', data_cfg.get('max_samples'))
        return RawFredForecastDataset(cfg, folders, max_samples=maximum,
                        seed=int(data_cfg.get('seed', 123))+{'train': 0, 'train_eval': 1, 'val': 2, 'test': 3}.get(split, 4))
    max_samples = data_cfg.get(f"max_samples_{split}", data_cfg.get("max_samples"))
    decorrelation_cfg = dict(data_cfg.get("decorrelation") or {})
    decorrelation_splits_raw = decorrelation_cfg.get("splits", ["train"])
    if isinstance(decorrelation_splits_raw, str):
        decorrelation_splits = {decorrelation_splits_raw}
    else:
        decorrelation_splits = {str(item) for item in decorrelation_splits_raw}
    if not bool(decorrelation_cfg.get("enabled", False)) or (
        "all" not in decorrelation_splits and split not in decorrelation_splits
    ):
        decorrelation_cfg = {}
    else:
        decorrelation_cfg["_split_name"] = split
    box_augmentation_cfg = _box_augmentation_for_split(data_cfg, split)
    anchor_file = data_cfg.get(f"{split}_anchor_file")
    anchor_selection = json.loads(Path(anchor_file).read_text(encoding="utf-8")) if anchor_file else None
    return TrackKalmanForecastDataset(
        images_root=Path(data_cfg.get("images_root", data_cfg["labels_root"])),
        labels_root=Path(data_cfg["labels_root"]),
        frame_size=tuple(data_cfg["frame_size"]),
        representations=list(data_cfg["representations"]),
        image_sizes=resolve_representation_image_sizes(data_cfg),
        source_image_sizes=resolve_representation_source_image_sizes(data_cfg),
        history_ms=float(data_cfg.get("history_ms", 400.0)),
        forecast_ms=float(data_cfg.get("forecast_ms", 800.0)),
        folders=folders,
        labels_subdir=data_cfg.get("labels_subdir", "Event_YOLO"),
        tracks_file=data_cfg.get("tracks_file", "cleaned_tracks.txt"),
        label_time_unit=float(data_cfg.get("label_time_unit", 1e-6)),
        track_time_unit=float(data_cfg.get("track_time_unit", 1.0)),
        time_align=data_cfg.get("time_align", "auto"),
        image_window_ms=float(data_cfg.get("image_window_ms", 400.0)),
        **resolve_event_image_options(data_cfg),
        image_window_mode=data_cfg.get("image_window_mode", "trailing"),
        verify_render_manifest=bool(data_cfg.get("verify_render_manifest", True)),
        render_manifest_name=data_cfg.get("render_manifest_name", "render_manifest.json"),
        window_tolerance_ms=float(data_cfg.get("window_tolerance_ms", 5.0)),
        label_period_s=data_cfg.get("label_period_s"),
        min_track_duration_ms=data_cfg.get("min_track_duration_ms"),
        max_tracks=data_cfg.get(f"max_tracks_{split}", data_cfg.get("max_tracks")),
        max_samples=max_samples,
        anchor_selection=anchor_selection,
        seed=int(data_cfg.get("seed", 123)) + {"train": 0, "train_eval": 1, "val": 2, "test": 3}.get(split, 4),
        cache_dir=Path(data_cfg["cache_dir"]) if data_cfg.get("cache_dir") else None,
        filter_missing_representations=bool(data_cfg.get("filter_missing_representations", True)),
        sample_decorrelation=decorrelation_cfg,
        spatial_cutout=dict(data_cfg.get("spatial_cutout") or {}),
        box_augmentation=box_augmentation_cfg,
        representation_sequences=resolve_representation_sequences(data_cfg),
    )


def _split_file_label(cfg: Dict, key: str) -> str:
    split_files = cfg["data"].get("split_files") or {}
    value = split_files.get(key)
    return str(value) if value else "<not configured>"


def _max_samples_label(cfg: Dict, split: str) -> str:
    data_cfg = cfg["data"]
    value = data_cfg.get(f"max_samples_{split}", data_cfg.get("max_samples"))
    return "all available samples" if value is None else f"at most {int(value)} samples"


def _spatial_cutout_label(cfg: Dict) -> str:
    cutout_cfg = dict(cfg["data"].get("spatial_cutout") or {})
    override_names = list(dict(cutout_cfg.get("by_representation") or {}).keys())
    normalization = cutout_cfg.get("event_count_normalization", "none")
    if isinstance(normalization, dict):
        normalization = normalization.get("mode", "none")
    detail_parts = [f"event_count_normalization={str(normalization).lower()}"]
    if override_names:
        detail_parts.append(f"overrides={override_names}")
    detail_label = ", " + ", ".join(detail_parts)
    mode = str(cutout_cfg.get("mode", "none")).lower()
    if mode in {"none", "disabled", "off", "false"}:
        return f"disabled by default{detail_label}"
    if mode in {"box_scale", "box_fraction", "box"}:
        scale = cutout_cfg.get("scale", cutout_cfg.get("box_scale", cutout_cfg.get("fraction", 1.0)))
        return f"{mode}, scale={float(scale):.4g}, centered on final history box{detail_label}"
    if mode in {"fixed", "fixed_pixels", "fixed_px"}:
        size = cutout_cfg.get("size_px", cutout_cfg.get("fixed_size_px", cutout_cfg.get("size", "<missing>")))
        return f"{mode}, size_px={size}, centered on final history box{detail_label}"
    return f"{mode} (will be validated by dataset loader){detail_label}"


def _min_track_duration_label(cfg: Dict) -> str:
    value = cfg["data"].get("min_track_duration_ms")
    return "disabled" if value is None else f"{float(value):.4g} ms usable labeled duration per track/tracklet"


def _is_kalman_baseline_only(cfg: Dict) -> bool:
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    return (
        not list(data_cfg.get("representations", []))
        and not bool(model_cfg.get("use_filter_state_features", False))
        and str(model_cfg.get("filter_covariance_features", "none")).lower() == "none"
        and str(model_cfg.get("history_feature_mode", "raw")).lower() == "none"
    )


def _folder_count_label(folders: List[str] | None) -> str:
    return "all configured folders" if folders is None else f"{len(folders)} folders"


def _split_train_eval_folders(cfg: Dict) -> tuple[List[str] | None, List[str] | None]:
    data_cfg = cfg["data"]
    split_cfg = dict(data_cfg.get("train_eval_split") or {})
    if not bool(split_cfg.get("enabled", False)):
        return None, None
    split_files = data_cfg.get("split_files") or {}
    train_split = split_files.get("train")
    if not train_split:
        raise ValueError("data.train_eval_split.enabled requires data.split_files.train.")
    folders = read_split_file(Path(train_split))
    if len(folders) < 2:
        raise ValueError("data.train_eval_split.enabled requires at least two train folders.")
    eval_count_raw = split_cfg.get("eval_count")
    if eval_count_raw is None:
        fraction = float(split_cfg.get("eval_fraction", 0.1))
        if not 0.0 < fraction < 1.0:
            raise ValueError("data.train_eval_split.eval_fraction must be between 0 and 1.")
        eval_count = max(1, int(round(len(folders) * fraction)))
    else:
        eval_count = int(eval_count_raw)
    eval_count = max(1, min(eval_count, len(folders) - 1))
    if data_cfg.get('backend') == 'raw':
        import numpy as np
        names = list(folders)
        np.random.default_rng(int(split_cfg.get('seed', data_cfg.get('seed', 123)))).shuffle(names)
        return names[eval_count:], names[:eval_count]
    generator = torch.Generator()
    generator.manual_seed(int(split_cfg.get("seed", data_cfg.get("seed", 123))))
    perm = torch.randperm(len(folders), generator=generator).tolist()
    eval_idx = set(perm[:eval_count])
    train_folders = [folder for idx, folder in enumerate(folders) if idx not in eval_idx]
    eval_folders = [folder for idx, folder in enumerate(folders) if idx in eval_idx]
    return train_folders, eval_folders


def _print_dataset_role(
    *,
    name: str,
    purpose: str,
    source: str,
    max_samples: str,
    folders: List[str] | None,
    sample_count: int | None = None,
) -> None:
    count_text = "" if sample_count is None else f", built samples={sample_count}"
    print(
        f"Data role: {name} | {purpose} | source={source} | "
        f"{_folder_count_label(folders)} | {max_samples}{count_text}"
    )


def _print_training_plan(
    *,
    cfg: Dict,
    eval_splits_each_epoch: List[str],
    best_metric_split: str,
    best_metric: str,
    best_metric_mode: str,
    train_folders_override: List[str] | None,
    train_eval_folders_override: List[str] | None,
) -> None:
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg.get("model", {})
    train_role = "Kalman baseline evaluation only" if _is_kalman_baseline_only(cfg) else "optimizer updates only"
    print("Training/evaluation data plan")
    print(
        f"- train: {train_role}; source=data.split_files.train "
        f"({_split_file_label(cfg, 'train')}); {_max_samples_label(cfg, 'train')}"
    )
    split_cfg = dict(data_cfg.get("train_eval_split") or {})
    if train_eval_folders_override is not None:
        requested = (
            f"eval_count={split_cfg.get('eval_count')}"
            if split_cfg.get("eval_count") is not None
            else f"eval_fraction={float(split_cfg.get('eval_fraction', 0.1)):.4g}"
        )
        print(
            f"- train_eval: per-epoch evaluation only; disjoint folder holdout from train "
            f"({requested}, seed={int(split_cfg.get('seed', data_cfg.get('seed', 123)))})"
        )
        print(
            f"  train folders used for optimizer: {len(train_folders_override or [])}; "
            f"train_eval held-out folders: {len(train_eval_folders_override)}; "
            f"{_max_samples_label(cfg, 'train_eval')}"
        )
    elif "train_eval" in eval_splits_each_epoch:
        source_split = str(data_cfg.get("train_eval_source_split", "train"))
        print(
            f"- train_eval: per-epoch evaluation only; source=data.split_files.{source_split} "
            f"({_split_file_label(cfg, source_split)}); {_max_samples_label(cfg, 'train_eval')}"
        )
        if source_split == "train":
            print("  note: train_eval samples come from the train split unless data.train_eval_split.enabled is true.")
    else:
        print("- train_eval: disabled for per-epoch evaluation.")
    if "val" in eval_splits_each_epoch or best_metric_split == "val":
        print(
            f"- val: per-epoch evaluation and/or checkpoint selection; source=data.split_files.val "
            f"({_split_file_label(cfg, 'val')}); {_max_samples_label(cfg, 'val')}"
        )
    else:
        print("- val: not built because it is not requested for per-epoch evaluation or checkpoint selection.")
    print(f"- best checkpoint: selected by {best_metric_split}.{best_metric} ({best_metric_mode})")
    if bool(train_cfg.get("run_test_on_best", False)):
        test_key = str(train_cfg.get("test_split_key", "test"))
        print(
            f"- test: final evaluation only after training; source=data.split_files.{test_key} "
            f"({_split_file_label(cfg, test_key)}); {_max_samples_label(cfg, 'test')}"
        )
    else:
        print("- test: disabled; set train.run_test_on_best=true to evaluate best.pt once after training.")
    print(
        "- spatial cutout: "
        f"{_spatial_cutout_label(cfg)}; xt* cuts x only, yt* cuts y only, temporal axes are unchanged"
    )
    sequence_cfg = resolve_representation_sequences(data_cfg)
    if sequence_cfg:
        temporal_type = str(
            dict(model_cfg.get("temporal_aggregation") or {}).get("type", "mean")
        ).lower()
        print(f"- representation sequences: {sequence_cfg}; temporal aggregation={temporal_type}")
    else:
        print("- representation sequences: disabled (single image per representation)")
    print(f"- model box-history feature mode: {str(model_cfg.get('history_feature_mode', 'raw')).lower()}")
    print(f"- minimum track duration filter: {_min_track_duration_label(cfg)}")
    if _is_kalman_baseline_only(cfg):
        print(
            "WARNING: no representations, filter-state features, covariance features, or box-history "
            "features are enabled. Running configured Kalman filter baseline only; no ML model will be trained."
        )


def _make_loader(dataset, *, batch_size: int, shuffle: bool, train_cfg: Dict) -> DataLoader:
    num_workers = int(train_cfg.get("num_workers", 0))
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "collate_fn": _collate,
        "pin_memory": bool(train_cfg.get("pin_memory", torch.cuda.is_available())),
    }
    if num_workers > 0:
        # Workers start when iteration begins, often after the model is on CUDA.
        # Spawn avoids inheriting native thread pools, CUDA and SQLite handles.
        kwargs["multiprocessing_context"] = train_cfg.get("multiprocessing_context", "spawn")
        kwargs["worker_init_fn"] = initialize_input_worker
        kwargs["timeout"] = float(train_cfg.get("timeout", 0))
        kwargs["persistent_workers"] = bool(train_cfg.get("persistent_workers", True))
        if train_cfg.get("prefetch_factor") is not None:
            kwargs["prefetch_factor"] = int(train_cfg["prefetch_factor"])
    return DataLoader(**kwargs)


def _mean_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    return {key: sum(row[key] for row in rows if key in row) / len(rows) for key in keys}


def _parameter_counts(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return trainable, total


def _run_epoch(*, model, loader, device: torch.device, optimizer, cfg: Dict, train: bool) -> Dict[str, float]:
    train_cfg = cfg["train"]
    frame_size = tuple(cfg["data"]["frame_size"])
    loss_fn = nn.SmoothL1Loss(beta=float(train_cfg.get("smooth_l1_beta", 0.05)))
    residual_weight = float(train_cfg.get("residual_l2_weight", 0.0))
    model.train(mode=train)
    rows: List[Dict[str, float]] = []
    accumulation_steps = int(train_cfg.get("accumulation_steps", 1)) if train else 1
    if accumulation_steps < 1:
        raise ValueError(f"train.accumulation_steps must be >= 1, got {accumulation_steps}")
    num_batches = len(loader)
    for step, batch in enumerate(loader):
        inputs = to_device(batch.inputs, device, non_blocking=True)
        past_boxes = batch.past_boxes.to(device, non_blocking=True)
        future_boxes = batch.future_boxes.to(device, non_blocking=True)
        past_times_s = batch.past_times_s.to(device, non_blocking=True)
        future_times_s = batch.future_times_s.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            out = model(
                inputs,
                past_boxes,
                past_times_s,
                future_times_s,
                return_debug=True,
            )
            pred = out["boxes"]
            loss = loss_fn(pred, future_boxes)
            if residual_weight > 0:
                loss = loss + residual_weight * out["residual_accel"].square().mean()
            if train:
                accumulation_idx = step % accumulation_steps
                accumulation_window = min(accumulation_steps, num_batches - step + accumulation_idx)
                if accumulation_idx == 0:
                    optimizer.zero_grad(set_to_none=True)
                (loss / accumulation_window).backward()
                if accumulation_idx == accumulation_window - 1:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        float(train_cfg.get("grad_clip_norm", 10.0)),
                    )
                    optimizer.step()
        with torch.no_grad():
            metrics = summarize_forecast_metrics(pred.detach(), future_boxes, frame_size)
            kalman_boxes = out["kalman_boxes"]
            kalman_metrics = summarize_forecast_metrics(kalman_boxes.detach(), future_boxes, frame_size)
            last4_metrics = summarize_forecast_metrics(out["last4_boxes"].detach(), future_boxes, frame_size)
            row = {"loss": float(loss.item()), **metrics}
            row.update({f"kalman_{key}": value for key, value in kalman_metrics.items()})
            row.update({f"last4_{key}": value for key, value in last4_metrics.items()})
            rows.append(row)
        if step % int(train_cfg.get("log_every", 20)) == 0:
            phase = "train" if train else "val"
            print(
                f"{phase} step {step} loss {row['loss']:.4f} "
                f"ADE_C {row['ade_center_px']:.2f} FDE_C {row['fde_center_px']:.2f} "
                f"mIoU {row['miou']:.4f} "
                f"KALMAN_ADE_C {row['kalman_ade_center_px']:.2f} "
                f"LAST4_ADE_C {row['last4_ade_center_px']:.2f}"
            )
    return _mean_rows(rows)


def _run_baseline_epoch(*, loader, device: torch.device, cfg: Dict) -> Dict[str, float]:
    train_cfg = cfg["train"]
    frame_size = tuple(cfg["data"]["frame_size"])
    loss_fn = nn.SmoothL1Loss(beta=float(train_cfg.get("smooth_l1_beta", 0.05)))
    kalman_cfg = kalman_config_from_dict(cfg.get("kalman"))
    rows: List[Dict[str, float]] = []
    for step, batch in enumerate(loader):
        past_boxes = batch.past_boxes.to(device, non_blocking=True)
        future_boxes = batch.future_boxes.to(device, non_blocking=True)
        past_times_s = batch.past_times_s.to(device, non_blocking=True)
        future_times_s = batch.future_times_s.to(device, non_blocking=True)
        with torch.no_grad():
            kalman_boxes = kalman_forecast(
                past_boxes,
                past_times_s,
                future_times_s,
                kalman_cfg,
            )
            loss = loss_fn(kalman_boxes, future_boxes)
            metrics = summarize_forecast_metrics(kalman_boxes.detach(), future_boxes, frame_size)
            last4_boxes = last_four_constant_velocity_forecast(past_boxes, past_times_s, future_times_s)
            last4_metrics = summarize_forecast_metrics(last4_boxes.detach(), future_boxes, frame_size)
            row = {"loss": float(loss.item()), **metrics}
            row.update({f"kalman_{key}": value for key, value in list(row.items())})
            row.update({f"last4_{key}": value for key, value in last4_metrics.items()})
            rows.append(row)
        if step % int(train_cfg.get("log_every", 20)) == 0:
            print(
                f"baseline step {step} loss {row['loss']:.4f} "
                f"ADE_C {row['ade_center_px']:.2f} FDE_C {row['fde_center_px']:.2f} "
                f"mIoU {row['miou']:.4f} "
                f"LAST4_ADE_C {row['last4_ade_center_px']:.2f}"
            )
    return _mean_rows(rows)


def _save_checkpoint(path: Path, state: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _metric_improved(value: float, best: float | None, *, mode: str) -> bool:
    if best is None:
        return True
    if mode == "min":
        return value < best
    if mode == "max":
        return value > best
    raise ValueError(f"Unknown metric mode: {mode}")


def main() -> None:
    faulthandler.enable(all_threads=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    _configure_output_logging(cfg, args.config)
    train_cfg = cfg["train"]
    if train_cfg.get("seed") is not None:
        torch.manual_seed(int(train_cfg["seed"]))
    eval_splits_each_epoch = list(train_cfg.get("eval_splits_each_epoch", ["val"]))
    best_metric_split = str(train_cfg.get("best_metric_split", "val"))
    best_metric = str(train_cfg.get("best_metric", "loss"))
    best_metric_mode = str(train_cfg.get("best_metric_mode", "min"))
    train_folders_override, train_eval_folders_override = _split_train_eval_folders(cfg)
    _print_training_plan(
        cfg=cfg,
        eval_splits_each_epoch=eval_splits_each_epoch,
        best_metric_split=best_metric_split,
        best_metric=best_metric,
        best_metric_mode=best_metric_mode,
        train_folders_override=train_folders_override,
        train_eval_folders_override=train_eval_folders_override,
    )
    baseline_only = _is_kalman_baseline_only(cfg)
    train_purpose = "Kalman baseline evaluation" if baseline_only else "optimizer updates"
    print(f"Building train dataset for {train_purpose}...")
    train_set = _build_dataset(cfg, "train", folders_override=train_folders_override)
    train_window_limit = cfg["data"].get("max_samples_train")
    if cfg["data"].get("train_anchor_file") and train_window_limit is not None and len(train_set) != train_window_limit:
        raise ValueError(f"Loaded {len(train_set)} training windows from the anchor file, expected {train_window_limit}.")
    eval_sets = {}
    if "train_eval" in eval_splits_each_epoch:
        if train_eval_folders_override is not None:
            print("Building train_eval dataset for per-epoch evaluation from held-out train_eval_split folders...")
            eval_sets["train_eval"] = _build_dataset(
                cfg,
                "train_eval",
                folders_override=train_eval_folders_override,
            )
        else:
            source_split = str(cfg["data"].get("train_eval_source_split", "train"))
            print(
                f"Building train_eval dataset for per-epoch evaluation from split_files.{source_split}..."
            )
            eval_sets["train_eval"] = _build_dataset(cfg, "train_eval", split_file_key=source_split)
    if "val" in eval_splits_each_epoch or best_metric_split == "val":
        print("Building val dataset for per-epoch evaluation/checkpoint selection...")
        eval_sets["val"] = _build_dataset(cfg, "val")
    _print_dataset_role(
        name="train",
        purpose=train_purpose,
        source=f"data.split_files.train ({_split_file_label(cfg, 'train')})",
        max_samples=_max_samples_label(cfg, "train"),
        folders=train_folders_override,
        sample_count=len(train_set),
    )
    for name, dataset in eval_sets.items():
        if name == "train_eval" and train_eval_folders_override is not None:
            source = "held-out folders from data.split_files.train"
            folders = train_eval_folders_override
        elif name == "train_eval":
            source_split = str(cfg["data"].get("train_eval_source_split", "train"))
            source = f"data.split_files.{source_split} ({_split_file_label(cfg, source_split)})"
            folders = None
        else:
            source = f"data.split_files.{name} ({_split_file_label(cfg, name)})"
            folders = None
        purpose = (
            "per-epoch evaluation; not used for optimizer updates"
            if name != best_metric_split
            else f"per-epoch evaluation and best checkpoint selection by {best_metric}"
        )
        _print_dataset_role(
            name=name,
            purpose=purpose,
            source=source,
            max_samples=_max_samples_label(cfg, name),
            folders=folders,
            sample_count=len(dataset),
        )

    device = torch.device(train_cfg.get("device", "cpu") if torch.cuda.is_available() else "cpu")
    accumulation_steps = int(train_cfg.get("accumulation_steps", 1))
    if accumulation_steps < 1:
        raise ValueError(f"train.accumulation_steps must be >= 1, got {accumulation_steps}")
    train_loader = _make_loader(
        train_set,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=not _is_kalman_baseline_only(cfg),
        train_cfg=train_cfg,
    )
    eval_loaders = {
        name: _make_loader(
            dataset,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=False,
            train_cfg=train_cfg,
        )
        for name, dataset in eval_sets.items()
    }

    ckpt_dir = Path(train_cfg.get("checkpoint_dir", "outputs/kalman_ml_forecasting_ckpt"))
    metrics_jsonl = Path(train_cfg.get("metrics_jsonl", ckpt_dir / "metrics.jsonl"))
    if baseline_only:
        resume = args.resume_checkpoint or train_cfg.get("resume_checkpoint")
        if resume:
            print(f"WARNING: ignoring resume checkpoint in Kalman baseline-only mode: {resume}")
        print(f"Batch size: {int(train_cfg['batch_size'])} (baseline evaluation only; no optimizer steps)")
        print("Running Kalman baseline on train dataset.")
        train_metrics = _run_baseline_epoch(loader=train_loader, device=device, cfg=cfg)
        eval_metrics = {}
        for split_name in eval_splits_each_epoch:
            loader = eval_loaders.get(split_name)
            if loader is None:
                continue
            role = (
                f"baseline selection metric source ({best_metric})"
                if split_name == best_metric_split
                else "monitoring only"
            )
            print(f"Running {split_name} Kalman baseline evaluation; role={role}; samples={len(loader.dataset)}")
            eval_metrics[split_name] = _run_baseline_epoch(loader=loader, device=device, cfg=cfg)
        print(f"train {json.dumps(train_metrics, sort_keys=True)}")
        for split_name, metrics in eval_metrics.items():
            print(f"{split_name} {json.dumps(metrics, sort_keys=True)}")
        selected_metrics = eval_metrics.get(best_metric_split)
        if selected_metrics is None:
            raise RuntimeError(f"Best metric split '{best_metric_split}' was not evaluated in baseline-only mode.")
        metric_value = selected_metrics.get(best_metric)
        best_score = None if metric_value is None else float(metric_value)
        metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "epoch": 0,
                        "baseline_only": True,
                        "train": train_metrics,
                        **eval_metrics,
                    }
                )
                + "\n"
            )
        if metric_value is not None:
            print(f"Baseline selection metric: {best_metric_split}.{best_metric}={float(metric_value):.6g}")
        if bool(train_cfg.get("run_test_on_best", False)):
            split_files = cfg["data"].get("split_files") or {}
            test_key = str(train_cfg.get("test_split_key", "test"))
            if not split_files.get(test_key):
                raise ValueError(f"train.run_test_on_best is true, but data.split_files.{test_key} is not configured.")
            print(
                f"Building test dataset for final-only baseline evaluation from split_files.{test_key} "
                f"({_split_file_label(cfg, test_key)}); {_max_samples_label(cfg, 'test')}..."
            )
            test_set = _build_dataset(cfg, "test", split_file_key=test_key)
            _print_dataset_role(
                name="test",
                purpose="final Kalman baseline evaluation only; no ML model or checkpoint",
                source=f"data.split_files.{test_key} ({_split_file_label(cfg, test_key)})",
                max_samples=_max_samples_label(cfg, "test"),
                folders=None,
                sample_count=len(test_set),
            )
            test_loader = _make_loader(
                test_set,
                batch_size=int(train_cfg["batch_size"]),
                shuffle=False,
                train_cfg=train_cfg,
            )
            print(f"Running final test Kalman baseline evaluation; samples={len(test_set)}")
            test_metrics = _run_baseline_epoch(loader=test_loader, device=device, cfg=cfg)
            print(f"test  {json.dumps(test_metrics, sort_keys=True)}")
            test_metrics_json = Path(train_cfg.get("test_metrics_json", ckpt_dir / "best_test_metrics.json"))
            test_metrics_json.parent.mkdir(parents=True, exist_ok=True)
            test_metrics_json.write_text(
                json.dumps(
                    {
                        "checkpoint": None,
                        "baseline_only": True,
                        "best_score": best_score,
                        "best_metric": best_metric,
                        "best_metric_split": best_metric_split,
                        "test": test_metrics,
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
        return

    model = build_model(cfg, device)
    trainable_params, total_params = _parameter_counts(model)
    print(f"Network parameters: trainable={trainable_params:,} total={total_params:,}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    print(
        f"Batch size: {int(train_cfg['batch_size'])} "
        f"(effective {int(train_cfg['batch_size']) * accumulation_steps} "
        f"with accumulation_steps={accumulation_steps})"
    )
    start_epoch = 0
    best_score = None
    resume = args.resume_checkpoint or train_cfg.get("resume_checkpoint")
    if resume:
        state = torch.load(Path(resume), map_location=device)
        model.load_state_dict(state["model"])
        if "optim" in state:
            optimizer.load_state_dict(state["optim"])
        start_epoch = int(state.get("epoch", -1)) + 1
        best_score = state.get("best_score", state.get("best_val"))
        print(f"Resumed {resume} at epoch {start_epoch}")
    for epoch in range(start_epoch, int(train_cfg["epochs"])):
        print(f"Epoch {epoch}/{int(train_cfg['epochs']) - 1}")
        print("Running train phase: optimizer updates on the train dataset.")
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            cfg=cfg,
            train=True,
        )
        eval_metrics = {}
        with torch.no_grad():
            for split_name in eval_splits_each_epoch:
                loader = eval_loaders.get(split_name)
                if loader is None:
                    continue
                role = (
                    f"checkpoint selection candidate ({best_metric})"
                    if split_name == best_metric_split
                    else "monitoring only"
                )
                print(
                    f"Running {split_name} evaluation: no optimizer updates; role={role}; "
                    f"samples={len(loader.dataset)}"
                )
                eval_metrics[split_name] = _run_epoch(
                    model=model,
                    loader=loader,
                    device=device,
                    optimizer=optimizer,
                    cfg=cfg,
                    train=False,
                )
        print(f"train {json.dumps(train_metrics, sort_keys=True)}")
        for split_name, metrics in eval_metrics.items():
            print(f"{split_name} {json.dumps(metrics, sort_keys=True)}")
        metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": epoch, "train": train_metrics, **eval_metrics}) + "\n")

        selected_metrics = eval_metrics.get(best_metric_split)
        if selected_metrics is None:
            raise RuntimeError(f"Best metric split '{best_metric_split}' was not evaluated this epoch.")
        metric_value = selected_metrics.get(best_metric)
        if metric_value is None:
            print(
                f"Best-checkpoint metric {best_metric_split}.{best_metric} was not present; "
                "best.pt will not be updated this epoch."
            )
        else:
            print(
                f"Best-checkpoint metric this epoch: {best_metric_split}.{best_metric}="
                f"{float(metric_value):.6g} ({best_metric_mode}); current best="
                f"{'none' if best_score is None else f'{float(best_score):.6g}'}"
            )
        state = {
            "model": model.state_dict(),
            "optim": optimizer.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "best_metric": best_metric,
            "best_metric_split": best_metric_split,
            "best_metric_mode": best_metric_mode,
            "config": cfg,
        }
        if metric_value is not None and _metric_improved(float(metric_value), best_score, mode=best_metric_mode):
            best_score = float(metric_value)
            state["best_score"] = best_score
            _save_checkpoint(ckpt_dir / "best.pt", state)
            print(f"Updated best checkpoint: {ckpt_dir / 'best.pt'}")
        elif metric_value is not None:
            print("Best checkpoint unchanged.")
        ckpt_every = int(train_cfg.get("checkpoint_every", 1))
        if ckpt_every > 0 and (epoch + 1) % ckpt_every == 0:
            _save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", state)
            print(f"Wrote periodic checkpoint: {ckpt_dir / f'epoch_{epoch:03d}.pt'}")

    if bool(train_cfg.get("run_test_on_best", False)):
        split_files = cfg["data"].get("split_files") or {}
        test_key = str(train_cfg.get("test_split_key", "test"))
        if not split_files.get(test_key):
            raise ValueError(f"train.run_test_on_best is true, but data.split_files.{test_key} is not configured.")
        best_path = ckpt_dir / "best.pt"
        if not best_path.exists():
            raise FileNotFoundError(f"Cannot run test evaluation because best checkpoint is missing: {best_path}")
        print(f"Loading best checkpoint for test evaluation: {best_path}")
        state = torch.load(best_path, map_location=device)
        model.load_state_dict(state["model"])
        print(
            f"Building test dataset for final-only evaluation from split_files.{test_key} "
            f"({_split_file_label(cfg, test_key)}); {_max_samples_label(cfg, 'test')}..."
        )
        test_set = _build_dataset(cfg, "test", split_file_key=test_key)
        _print_dataset_role(
            name="test",
            purpose="final evaluation only from best.pt; not used for training or checkpoint selection",
            source=f"data.split_files.{test_key} ({_split_file_label(cfg, test_key)})",
            max_samples=_max_samples_label(cfg, "test"),
            folders=None,
            sample_count=len(test_set),
        )
        test_loader = _make_loader(
            test_set,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=False,
            train_cfg=train_cfg,
        )
        with torch.no_grad():
            print(f"Running final test evaluation: no optimizer updates; samples={len(test_set)}")
            test_metrics = _run_epoch(
                model=model,
                loader=test_loader,
                device=device,
                optimizer=optimizer,
                cfg=cfg,
                train=False,
            )
        print(f"test  {json.dumps(test_metrics, sort_keys=True)}")
        test_metrics_json = Path(train_cfg.get("test_metrics_json", ckpt_dir / "best_test_metrics.json"))
        test_metrics_json.parent.mkdir(parents=True, exist_ok=True)
        test_metrics_json.write_text(
            json.dumps(
                {
                    "checkpoint": str(best_path),
                    "best_score": state.get("best_score"),
                    "best_metric": state.get("best_metric"),
                    "best_metric_split": state.get("best_metric_split"),
                    "test": test_metrics,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

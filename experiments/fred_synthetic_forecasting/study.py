"""Prepare matched Kalman runs and score their frozen checkpoints on FRED."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.kalman_ml_forecasting.train import (
    _build_dataset, _make_loader, _run_epoch, _split_train_eval_folders,
)
from experiments.kalman_ml_forecasting.models.factory import build_model
from experiments.kalman_ml_forecasting.utils.config import resolve_representation_source_image_sizes


BASE = Path(__file__).resolve().parents[1] / "kalman_ml_forecasting/configs/base.yaml"


def prepare(args):
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    run = root / args.name
    run.mkdir(exist_ok=True)
    path = run / "config.yaml"
    if path.exists():
        raise FileExistsError(path)
    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    data = cfg["data"]
    dataset_root = args.dataset.resolve()
    data.update(
        labels_root=str(dataset_root), events_root=str(dataset_root),
        label_period_s=1 / 30, representations=["event_stack"] if args.events else [],
        event_image_source="indexed" if args.events else "rendered", image_window_ms=100.,
        cache_dir=str(root / "samples"), max_samples_train=args.train_samples,
        max_samples_train_eval=args.val_samples,
    )
    if args.synthetic:
        split_dir = dataset_root / "dataset_splits"
        splits = {split: split_dir / f"{split}.txt" for split in ("train", "val")}
        limits = {"train": args.train_folder_limit, "val": args.val_folder_limit}
        for split, source in splits.items():
            if not args.captured_only and limits[split] is None:
                continue
            names = [line.strip().rstrip("/") for line in source.read_text(encoding="utf-8").splitlines()]
            names = names[:limits[split]]
            if args.captured_only:
                names = [name for name in names if (dataset_root / name / "Event/capture.json").is_file()]
            if not names:
                raise ValueError(f"No eligible scenarios found in {split}")
            splits[split] = run / f"{split}.txt"
            splits[split].write_text("".join(f"{name}/\n" for name in names), encoding="utf-8")
        data.update(
            split_files={split: str(source) for split, source in splits.items()},
            train_eval_split={"enabled": False}, train_eval_source_split="val",
            time_align="none",
        )
    else:
        data["split_files"] = {"train": str(dataset_root / "dataset_splits/canonical/train_split.txt")}
    if args.events:
        data["instance_cache"] = {
            "enabled": True, "mode": "lazy", "dir": str(root / "cutouts"), "compression_level": 1,
        }
    if args.backbone == "small_cnn":
        cfg["model"]["backbone"].update(type="small_cnn", channels=[24, 48, 96], out_dim=96)
    if args.backbone == "event_stack_moments":
        cfg["model"]["backbone"].update(type="event_stack_moments", out_dim=64)
    cfg["train"].update(
        epochs=args.epochs, batch_size=64 if args.events else 128,
        num_workers=args.workers if args.events else 0,
        best_metric="fde_center_px", checkpoint_dir=str(run), log_file=str(run / "train.log"),
        metrics_jsonl=str(run / "metrics.jsonl"), log_every=50, run_test_on_best=False,
    )
    if args.learning_rate is not None:
        cfg["train"]["lr"] = args.learning_rate
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(path)


def validation_dataset(cfg):
    _, folders = _split_train_eval_folders(cfg)
    return _build_dataset(cfg, "train_eval", folders_override=folders,
                          split_file_key=cfg["data"].get("train_eval_source_split", "train"))


def evaluation_dataset(cfg, split):
    if split == "train_eval":
        return validation_dataset(cfg)
    if not (cfg["data"].get("split_files") or {}).get(split):
        raise ValueError(f"Evaluation requires data.split_files.{split}.")
    return _build_dataset(cfg, split)


def load_forecaster(path, cfg, device):
    checkpoint = torch.load(path, map_location=device)
    model = build_model(checkpoint.get("config", cfg), device)
    missing = set(model.representations) - set(cfg["data"]["representations"])
    if missing:
        raise ValueError(f"{path} requires unavailable representations: {sorted(missing)}")
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["epoch"]


def score(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    split = getattr(args, "split", "train_eval")
    dataset = evaluation_dataset(cfg, split)
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")
    loader = _make_loader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=False, train_cfg=cfg["train"])
    model, epoch = load_forecaster(args.checkpoint, cfg, device)
    with torch.inference_mode():
        metrics = _run_epoch(model=model, loader=loader, device=device, optimizer=None, cfg=cfg, train=False)
    result = {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_epoch": epoch,
        "evaluation_config": str(args.config.resolve()), "evaluation_split": split, "samples": len(dataset),
        "folders": len({sample["folder"] for sample in dataset.samples}), "metrics": metrics,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def stack_interventions(stack, history, image_size):
    """Keep the image around the swept box history or its surrounding activity."""
    height, width = stack.shape[-2:]
    center = history[:, -1, :2] * image_size
    origin = (center - stack.new_tensor([width, height]) / 2).round()
    y = torch.arange(height, device=stack.device)[None, :, None] + origin[:, 1, None, None]
    x = torch.arange(width, device=stack.device)[None, None, :] + origin[:, 0, None, None]
    xy = history[:, -4:, :2] * image_size
    margin = .72 * history[:, -4:, 2:] * image_size + 2
    lower, upper = (xy - margin).amin(dim=1), (xy + margin).amax(dim=1)
    path_mask = ((x >= lower[:, 0, None, None]) & (x <= upper[:, 0, None, None]) &
                 (y >= lower[:, 1, None, None]) & (y <= upper[:, 1, None, None]))[:, None, :, :]
    return {
        "target vicinity": stack * path_mask,
        "surroundings": stack * ~path_mask,
        "averaged time bins": stack.mean(dim=1, keepdim=True).expand_as(stack),
        "reversed time bins": stack.flip(1),
    }


def mean_predictions(group, predictions):
    if len(group) == 1:
        return predictions[group[0]]
    return torch.stack([predictions[i] for i in group]).mean(dim=0)


def compare(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    split = getattr(args, "split", "train_eval")
    dataset = evaluation_dataset(cfg, split)
    if not len(dataset):
        raise ValueError(f"No eligible forecast anchors in {split}.")
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")
    loader = _make_loader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=False, train_cfg=cfg["train"])
    models = [load_forecaster(path, cfg, device)[0] for path in args.checkpoints]
    scale = torch.tensor(cfg["data"]["frame_size"], device=device)
    event_size = None
    if args.event_interventions:
        source_sizes = resolve_representation_source_image_sizes(cfg["data"])
        event_size = torch.tensor(source_sizes["event_stack"], device=device)
    checkpoint_labels = [str(path.resolve()) for path in args.checkpoints]
    ensembles = [tuple(index - 1 for index in group) for group in args.ensemble]
    if any(len(set(group)) < 2 or len(set(group)) != len(group) or min(group) < 0 or max(group) >= len(models)
           for group in ensembles):
        raise ValueError("An ensemble needs at least two distinct one-based checkpoint indices.")
    groups = [(i,) for i in range(len(models))] + ensembles
    ensemble_labels = ["mean of " + " and ".join(Path(checkpoint_labels[i]).parent.name for i in group)
                       for group in ensembles]
    labels = checkpoint_labels + ensemble_labels
    event_groups = [i for i, group in enumerate(groups) if any(models[j].representations for j in group)]
    variants = []
    errors = []
    horizon_sum = 0.
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, 1):
            box, target, history_time, future_time = [
                value.to(device, non_blocking=True) for value in (
                    batch.past_boxes, batch.future_boxes, batch.past_times_s, batch.future_times_s,
                )
            ]
            inputs = {name: tensor.to(device, non_blocking=True) for name, tensor in batch.inputs.items()}
            individual = [model(inputs, box, history_time, future_time) for model in models]
            predictions = [mean_predictions(group, individual) for group in groups]
            if args.zero_event_ablation:
                zero = {name: torch.zeros_like(tensor) for name, tensor in inputs.items()}
                ablated = [model(zero, box, history_time, future_time) if model.representations else individual[j]
                           for j, model in enumerate(models)]
                predictions.extend(mean_predictions(groups[i], ablated) for i in event_groups)
            if event_size is not None:
                alternatives = stack_interventions(inputs["event_stack"], box, event_size)
                if not variants:
                    variants = [(i, name) for i in event_groups for name in alternatives]
                by_intervention = {
                    name: [model(inputs | {"event_stack": stack}, box, history_time, future_time)
                           if model.representations else individual[j] for j, model in enumerate(models)]
                    for name, stack in alternatives.items()
                }
                predictions.extend(mean_predictions(groups[i], by_intervention[name]) for i, name in variants)
            distance = torch.stack([
                torch.linalg.norm((pred[..., :2] - target[..., :2]) * scale, dim=-1)
                for pred in predictions
            ], dim=-1)
            errors.append(torch.stack([distance.mean(dim=1), distance[:, -1]], dim=1).cpu().numpy())
            if args.horizon_curve:
                horizon_sum += distance.cpu().numpy().sum(axis=0, dtype=np.float64)
            if split == "test" and (batch_index % 32 == 0 or batch_index == len(loader)):
                print(f"Scored {min(batch_index * loader.batch_size, len(dataset)):,}/{len(dataset):,} test anchors.",
                      flush=True)
    errors = np.concatenate(errors)
    folder_names, folder = np.unique([sample["folder"] for sample in dataset.samples], return_inverse=True)
    folder_count = np.bincount(folder)
    sums = np.zeros((len(folder_names), *errors.shape[1:]))
    np.add.at(sums, folder, errors)
    rng = np.random.default_rng(433179)
    draw = rng.integers(len(folder_names), size=(4000, len(folder_names)))
    scores = sums[draw].sum(axis=1) / folder_count[draw].sum(axis=1)[:, None, None]
    deltas = scores - scores[:, :, :1]
    comparisons = []
    if args.zero_event_ablation:
        comparisons.extend((i, "zero events") for i in event_groups)
    comparisons.extend(variants)
    labels.extend(f"{labels[i]} ({name})" for i, name in comparisons)
    result = {
        "evaluation_config": str(args.config.resolve()), "evaluation_split": split,
        "samples": len(dataset), "folders": len(folder_names), "metric_names": ["ade_center_px", "fde_center_px"],
        "estimates": [
            {"checkpoint": name, "mean": errors[:, :, i].mean(axis=0).tolist(),
             "delta_vs_first_95pct_folder_bootstrap": np.quantile(deltas[:, :, i], [.025, .975], axis=0).tolist()}
            for i, name in enumerate(labels)
        ],
    }
    if split == "test":
        result["recording_error_sums"] = {
            name: {"samples": int(count), "sums_by_checkpoint": dict(zip(labels, row.T.tolist()))}
            for name, count, row in zip(folder_names, folder_count, sums)
        }
    if args.pair:
        pairs = [(first - 1, second - 1) for first, second in args.pair]
        if any(min(first, second) < 0 or max(first, second) >= len(groups) for first, second in pairs):
            raise ValueError("Pairs must reference one-based checkpoint or ensemble indices.")
        result["pairs"] = [
            {"reference": labels[first], "checkpoint": labels[second],
             "second_minus_first_mean": (errors[:, :, second] - errors[:, :, first]).mean(axis=0).tolist(),
             "second_minus_first_95pct_folder_bootstrap": np.quantile(
                 scores[:, :, second] - scores[:, :, first], [.025, .975], axis=0,
             ).tolist()}
            for first, second in pairs
        ]
    if args.repeat_mean:
        repeats = [np.asarray(group) - 1 for group in args.repeat_mean]
        if any(group.min() < 0 or group.max() >= len(groups) for group in repeats):
            raise ValueError("Repeated fits must reference one-based checkpoint or ensemble indices.")
        repeat_errors = [errors[:, :, group].mean(axis=(0, 2)) for group in repeats]
        repeat_scores = [scores[:, :, group].mean(axis=2) for group in repeats]
        result["repeated_fit_averages"] = [
            {"checkpoints": [labels[i] for i in group],
             "mean": mean.tolist(),
             "delta_vs_first_average_95pct_folder_bootstrap": np.quantile(
                 bootstrap - repeat_scores[0], [.025, .975], axis=0,
             ).tolist()}
            for group, mean, bootstrap in zip(repeats, repeat_errors, repeat_scores)
        ]
        if args.repeat_pair:
            pairs = [(first - 1, second - 1) for first, second in args.repeat_pair]
            if any(min(first, second) < 0 or max(first, second) >= len(repeats) for first, second in pairs):
                raise ValueError("Repeated-fit pairs must reference one-based --repeat-mean groups.")
            result["repeated_fit_pairs"] = [
                {"reference_group": first + 1, "comparison_group": second + 1,
                 "second_minus_first_mean": (repeat_errors[second] - repeat_errors[first]).tolist(),
                 "second_minus_first_95pct_folder_bootstrap": np.quantile(
                     repeat_scores[second] - repeat_scores[first], [.025, .975], axis=0,
                 ).tolist()}
                for first, second in pairs
            ]
    if args.horizon_curve:
        steps = np.stack([sample["future_times_s"] - sample["past_times_s"][-1] for sample in dataset.samples])
        horizon = horizon_sum / len(dataset)
        result["horizon_curve"] = {
            "median_step_ms": (1000 * np.median(steps, axis=0)).tolist(),
            "center_error_px": {label: horizon[:, i].tolist() for i, label in enumerate(labels)},
        }
    if ensembles:
        result["ensembles"] = {name: [checkpoint_labels[i] for i in group]
                               for name, group in zip(ensemble_labels, ensembles)}
        result["ensemble_comparison"] = [
            {"checkpoint": name, "mean": errors[:, :, i].mean(axis=0).tolist(),
             "delta_vs_first_ensemble_95pct_folder_bootstrap": np.quantile(
                 scores[:, :, i] - scores[:, :, len(models)], [.025, .975], axis=0,
             ).tolist()}
            for i, name in enumerate(ensemble_labels, start=len(models))
        ]
    if args.zero_event_ablation:
        result["event_gains"] = [
            {"checkpoint": labels[i], "zero_minus_full_mean": (errors[:, :, zero] - errors[:, :, i]).mean(axis=0).tolist(),
             "zero_minus_full_95pct_folder_bootstrap": np.quantile(scores[:, :, zero] - scores[:, :, i],
                                                                   [.025, .975], axis=0).tolist()}
            for zero, i in enumerate(event_groups, start=len(groups))
        ]
    if args.event_interventions:
        offset = len(groups) + (len(event_groups) if args.zero_event_ablation else 0)
        result["event_interventions"] = [
            {"checkpoint": labels[i], "intervention": name,
             "intervention_minus_full_mean": (errors[:, :, index] - errors[:, :, i]).mean(axis=0).tolist(),
             "intervention_minus_full_95pct_folder_bootstrap": np.quantile(scores[:, :, index] - scores[:, :, i],
                                                                           [.025, .975], axis=0).tolist()}
            for index, (i, name) in enumerate(variants, start=offset)
        ]
    if args.event_subgroups:
        history = np.stack([sample["past_boxes"] for sample in dataset.samples])
        width = history[:, -1, 2] * cfg["data"]["frame_size"][0]
        recent = (history[:, -1, :2] - history[:, -4, :2]) * cfg["data"]["frame_size"]
        time = np.stack([sample["past_times_s"] for sample in dataset.samples])
        speed = np.linalg.norm(recent, axis=1) / (time[:, -1] - time[:, -4])
        groups = {"box width (px)": (width, (0, 21, 56, np.inf)),
                  "recent center speed (px/s)": (speed, (0, 60, 220, np.inf))}
        subgroups = {}
        for key, (values, edges) in groups.items():
            rows = subgroups[key] = []
            for left, right in zip(edges, edges[1:]):
                subset = (values >= left) & (values < right)
                if subset.any():
                    rows.append({"range": [left, None if np.isinf(right) else right], "samples": int(subset.sum()),
                                 "event_gain_fde_px": {
                                     labels[i]: float((errors[subset, 1, zero] - errors[subset, 1, i]).mean())
                                     for zero, i in enumerate(event_groups, start=len(groups))
                                 }})
        result["event_subgroups"] = subgroups
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("prepare")
    config.add_argument("--dataset", type=Path, required=True)
    config.add_argument("--output", type=Path, required=True)
    config.add_argument("--name", required=True)
    config.add_argument("--synthetic", action="store_true")
    config.add_argument("--events", action="store_true")
    config.add_argument("--captured-only", action="store_true",
                        help="Freeze synthetic split lists to scenarios that have finished event capture")
    config.add_argument("--train-folder-limit", type=int, help="Use the first N synthetic training scenarios")
    config.add_argument("--val-folder-limit", type=int, help="Use the first N synthetic validation scenarios")
    config.add_argument("--train-samples", type=int, default=12000)
    config.add_argument("--val-samples", type=int, default=2400)
    config.add_argument("--epochs", type=int, default=16)
    config.add_argument("--workers", type=int, default=3)
    config.add_argument("--learning-rate", type=float)
    config.add_argument("--backbone", choices=("resnet18", "small_cnn", "event_stack_moments"), default="resnet18")
    config.set_defaults(run=prepare)
    evaluation = commands.add_parser("score")
    evaluation.add_argument("--config", type=Path, required=True, help="Evaluation domain configuration")
    evaluation.add_argument("--split", choices=("train_eval", "test"), default="train_eval")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.set_defaults(run=score)
    comparison = commands.add_parser("compare")
    comparison.add_argument("--config", type=Path, required=True, help="Common evaluation configuration")
    comparison.add_argument("--split", choices=("train_eval", "test"), default="train_eval")
    comparison.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    comparison.add_argument("--zero-event-ablation", action="store_true")
    comparison.add_argument("--event-interventions", action="store_true",
                            help="Mask spatial regions and alter the order of the default stack's time bins")
    comparison.add_argument("--event-subgroups", action="store_true",
                            help="Break down the paired event gain by observed box width and motion")
    comparison.add_argument("--horizon-curve", action="store_true", help="Report center error for every forecast step")
    comparison.add_argument("--pair", nargs=2, type=int, action="append", default=[],
                            help="Report second minus first for one-based checkpoint or ensemble indices")
    comparison.add_argument("--repeat-mean", type=int, nargs="+", action="append", default=[],
                            help="Average errors across one-based checkpoints or ensembles from repeated fits")
    comparison.add_argument("--repeat-pair", nargs=2, type=int, action="append", default=[],
                            help="Report second minus first for one-based repeated-fit groups")
    comparison.add_argument("--ensemble", type=int, nargs="+", default=[], action="append",
                            help="Average predictions from these one-based checkpoint indices. Repeat for more groups.")
    comparison.add_argument("--output", type=Path, required=True)
    comparison.set_defaults(run=compare)
    args = parser.parse_args()
    if args.command == "prepare" and any(limit is not None and (limit <= 0 or not args.synthetic)
                                          for limit in (args.train_folder_limit, args.val_folder_limit)):
        parser.error("Folder limits must be positive and require --synthetic.")
    if args.command == "compare" and args.event_subgroups and not args.zero_event_ablation:
        parser.error("--event-subgroups requires --zero-event-ablation.")
    if args.command == "compare" and args.repeat_pair and not args.repeat_mean:
        parser.error("--repeat-pair requires --repeat-mean groups.")
    torch.set_float32_matmul_precision("high")
    args.run(args)


if __name__ == "__main__":
    main()

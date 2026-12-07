"""Fit an event encoder to the simulator's visible trajectory before residual training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from experiments.kalman_ml_forecasting.models.event_stack_moments import (
    EventStackMomentsEncoder, EventStackPositionEncoder,
)
from experiments.kalman_ml_forecasting.train import _build_dataset, _make_loader, _split_train_eval_folders
from experiments.kalman_ml_forecasting.utils.config import resolve_representation_source_image_sizes
from .warm_start import expand_checkpoint


def scenario_root(root):
    while not (root / "scenarios").is_dir():
        if (root / "retiming.json").is_file():
            path = json.loads((root / "retiming.json").read_text(encoding="utf-8"))["source"]
        elif (root / "refinement.json").is_file():
            path = json.loads((root / "refinement.json").read_text(encoding="utf-8"))["base"]
        else:
            raise FileNotFoundError(f"No simulator scenario source for {root}")
        root = Path(path)
    return root / "scenarios"


def visual_positions(folder, root, cache):
    if folder not in cache:
        spec = yaml.safe_load((root / f"{folder}.yaml").read_text(encoding="utf-8"))["forecasting_replay"]
        boxes = np.asarray(spec["boxes_cxcywh"], dtype=float)
        history = np.pad(boxes[:, :2], ((2, 0), (0, 0)), mode="edge")
        center = (11 * history[2:] + 3 * history[1:-1] + 2 * history[:-2]) / 16
        times = np.arange(len(center)) / spec["label_rate_hz"]
        cache[folder] = (times, center)
    return cache[folder]


def training_arrays(cfg, device, annotation_delay_ms=None, convolutional=False):
    folders, _ = _split_train_eval_folders(cfg)
    dataset = _build_dataset(cfg, "train", folders_override=folders)
    batch_size = int(cfg["train"]["batch_size"])
    loader = _make_loader(dataset, batch_size=batch_size, shuffle=False, train_cfg=cfg["train"])
    encoder = EventStackMomentsEncoder(3, 42).to(device)
    encoder.proj.weight.data.copy_(torch.eye(42, device=device))
    encoder.proj.bias.data.zero_()
    root = scenario_root(Path(cfg["data"]["labels_root"])) if annotation_delay_ms is None else None
    source_size = np.asarray(resolve_representation_source_image_sizes(cfg["data"])["event_stack"])
    sample_window = cfg["data"]["image_window_ms"] * 1e-3
    centers = sample_window * (np.arange(3) + .5) / 3 - sample_window
    inputs, targets, cache = [], [], {}
    with torch.inference_mode():
        for batch in loader:
            stack = batch.inputs["event_stack"]
            if convolutional:
                inputs.append(stack.half())
            else:
                inputs.append(encoder(stack.to(device, non_blocking=True)).pooled.cpu().numpy())
            half_crop = np.asarray(stack.shape[-2:][::-1]) / 2
            anchors = batch.past_boxes[:, -1, :2].numpy()
            for i, (key, anchor_time, anchor) in enumerate(zip(batch.frame_keys, batch.frame_times_s, anchors)):
                relative_times = centers
                if annotation_delay_ms is None:
                    folder = key.split("/", 1)[0]
                    times, position = visual_positions(folder, root, cache)
                else:
                    times = batch.past_times_s[i].numpy()
                    position = batch.past_boxes[i, :, :2].numpy()
                    relative_times = centers + annotation_delay_ms / 1000
                query = anchor_time + relative_times
                xy = np.stack([np.interp(query, times, column) for column in position.T], axis=1)
                # The annotation clock can put the center of the newest bin after
                # the latest available label. Extrapolate from the recent history.
                velocity = (position[-1] - position[-4]) / (times[-1] - times[-4])
                xy += np.maximum(query - times[-1], 0)[:, None] * velocity
                targets.append(np.clip((xy - anchor) * source_size / half_crop, -2, 2).reshape(-1))
    merged = torch.cat(inputs) if convolutional else np.concatenate(inputs).astype(np.float64)
    return merged, np.asarray(targets)


def fit_positions(x, y, device, velocity_weight):
    """Learn motion from varied input density while predicting a spatial target."""
    model = EventStackPositionEncoder(3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    y = torch.as_tensor(np.clip(y, -1, 1), dtype=torch.float32)
    for epoch in range(8):
        total = 0.
        for indices in torch.randperm(len(x)).split(128):
            stack = x[indices].to(device=device, dtype=torch.float32)
            target = y[indices].to(device)
            if torch.rand(()) < .5:
                stack = stack.flip(-1)
                target[:, 0::2] *= -1
            gain = .65 + .7 * torch.rand((*stack.shape[:2], 1, 1), device=device)
            peak = stack.amax(dim=(1, 2, 3), keepdim=True)
            background = (torch.rand_like(stack) < .008) * (.15 * peak + .004)
            prediction = model(stack * gain + background).pooled
            loss = F.smooth_l1_loss(prediction, target, beta=.15)
            if velocity_weight:
                loss += velocity_weight * F.smooth_l1_loss(prediction[:, 4:] - prediction[:, :2],
                                                           target[:, 4:] - target[:, :2], beta=.15)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        print(f"Position fit epoch {epoch + 1}: {total / len(x):.4f}", flush=True)
    return {f"encoders.event_stack.{name}": weights.cpu() for name, weights in model.state_dict().items()}


def fit_moments(x, y):
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(1e-4)
    z = (x - mean) / scale
    target_mean = y.mean(axis=0)
    weight = np.linalg.solve(z.T @ z + .02 * len(z) * np.eye(z.shape[1]), z.T @ (y - target_mean))
    weight /= scale[:, None]
    bias = target_mean - mean @ weight
    error = np.linalg.norm((x @ weight + bias - y).reshape(-1, 3, 2), axis=-1).mean()
    print(f"Fitted {len(x):,} inputs with mean target error {error:.3f} crop half-widths.")
    return {
        "encoders.event_stack.proj.weight": torch.as_tensor(weight.T, dtype=torch.float32),
        "encoders.event_stack.proj.bias": torch.as_tensor(bias, dtype=torch.float32),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=Path, required=True, help="Trained box-only checkpoint")
    parser.add_argument("--events", type=Path, required=True, help="Event training configuration")
    parser.add_argument("--output", type=Path, required=True, help="Warm-start checkpoint")
    parser.add_argument("--resolved-config", type=Path, help="Output training configuration")
    parser.add_argument("--annotation-delay-ms", type=float,
                        help="Use an annotated training trajectory as the teacher with this event-to-label offset")
    parser.add_argument("--convolutional", action="store_true", help="Fit temporal locations with learned spatial weights")
    parser.add_argument("--velocity-weight", type=float, default=0.,
                        help="Additional displacement loss between the first and newest event bins")
    parser.add_argument("--update-velocity", action="store_true",
                        help="Allow event motion to correct the initial Kalman velocity")
    parser.add_argument("--freeze-box-branch", action="store_true",
                        help="Train only event-dependent parts of the Kalman residual model")
    args = parser.parse_args()
    if args.velocity_weight < 0 or (args.velocity_weight and not args.convolutional):
        parser.error("--velocity-weight must be nonnegative and requires --convolutional.")
    if args.update_velocity and not args.convolutional:
        parser.error("--update-velocity requires --convolutional.")
    config_output = args.resolved_config or args.output.with_suffix(".yaml")
    for path in (args.output, config_output):
        if path.exists():
            raise FileExistsError(path)
    cfg = yaml.safe_load(args.events.read_text(encoding="utf-8"))
    device = torch.device(cfg["train"]["device"] if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    torch.set_float32_matmul_precision("high")
    x, y = training_arrays(cfg, device, args.annotation_delay_ms, args.convolutional)
    backbone = "event_stack_position" if args.convolutional else "event_stack_moments"
    cfg["model"]["backbone"].update(type=backbone, out_dim=6, freeze=True)
    if args.update_velocity:
        cfg["model"]["event_velocity_update"] = True
    if args.freeze_box_branch:
        cfg["model"]["freeze_box_branch"] = True
        cfg["train"]["weight_decay"] = 0.
    box_checkpoint = torch.load(args.boxes, map_location="cpu")
    state = expand_checkpoint(box_checkpoint, cfg)
    positions = fit_positions(x, y, device, args.velocity_weight) if args.convolutional else fit_moments(x, y)
    state["model"].update(positions)
    torch.save(state, args.output)
    config_output.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()

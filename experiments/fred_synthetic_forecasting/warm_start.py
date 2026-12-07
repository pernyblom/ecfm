"""Initialize a Kalman event model from a trained box-only checkpoint."""

import argparse
from pathlib import Path

import torch
import yaml

from experiments.kalman_ml_forecasting.models.factory import build_model


def expand_checkpoint(box_checkpoint, event_config):
    source = box_checkpoint["model"]
    if box_checkpoint["config"]["data"]["representations"]:
        raise ValueError("The source model must be box-only.")
    if event_config["data"]["representations"] != ["event_stack"]:
        raise ValueError("The destination model must use event_stack.")
    target = build_model(event_config, torch.device("cpu")).state_dict()
    fusion = "image_fusion.0.weight"
    if fusion not in source or fusion not in target:
        raise ValueError("Both model configurations require a learned state-fusion layer.")
    for key, value in source.items():
        if key == fusion:
            rows, keep = value.shape
            expanded = target[key]
            if expanded.shape[0] != rows or expanded.shape[1] <= keep:
                raise ValueError("Incompatible event fusion dimensions.")
            # The encoder's channels precede the existing filter-state channels.
            expanded.zero_()
            expanded[:, -keep:] = value
        elif key in target and target[key].shape == value.shape:
            target[key] = value
        else:
            raise ValueError(f"Incompatible box-model parameter {key!r}")
    return {"model": target, "epoch": -1, "best_score": None, "config": event_config}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True, help="Event training configuration")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(123)
    checkpoint = torch.load(args.boxes, map_location="cpu")
    cfg = yaml.safe_load(args.events.read_text(encoding="utf-8"))
    torch.save(expand_checkpoint(checkpoint, cfg), args.output)


if __name__ == "__main__":
    main()

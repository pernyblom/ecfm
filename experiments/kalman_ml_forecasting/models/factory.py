from __future__ import annotations

from typing import Dict

import torch

from .kalman_residual import KalmanResidualForecaster
from ..utils.config import (
    resolve_representation_channels, resolve_representation_image_sizes,
    resolve_representation_sequences, resolve_representation_source_image_sizes,
)


def build_model(cfg: Dict, device: torch.device) -> torch.nn.Module:
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    history_steps = int(model_cfg.get("history_steps", data_cfg.get("history_steps", 12)))
    image_sizes = resolve_representation_image_sizes(data_cfg)
    event_velocity_scale = None
    if model_cfg.get("event_velocity_update", False):
        source_sizes = resolve_representation_source_image_sizes(data_cfg)
        span_s = data_cfg["image_window_ms"] * (2 / 3) / 1000
        if "event_stack" not in source_sizes or "event_stack" not in image_sizes or span_s <= 0:
            raise ValueError("An event velocity update requires an event stack with a positive time window.")
        event_velocity_scale = tuple(
            crop / (2 * source * span_s)
            for crop, source in zip(image_sizes["event_stack"], source_sizes["event_stack"])
        )
    model = KalmanResidualForecaster(
        representations=list(data_cfg["representations"]),
        representation_channels=resolve_representation_channels(data_cfg, model_cfg.get('backbone', {}).get('in_channels', 3)),
        image_sizes=image_sizes,
        backbone_cfg=dict(model_cfg.get("backbone", {})),
        history_steps=history_steps,
        fusion_hidden_dim=int(model_cfg.get("fusion_hidden_dim", 256)),
        fusion_layers=int(model_cfg.get("fusion_layers", 1)),
        history_feature_mode=str(model_cfg.get("history_feature_mode", "raw")),
        state_hidden_dim=int(model_cfg.get("state_hidden_dim", 128)),
        state_layers=int(model_cfg.get("state_layers", 2)),
        residual_hidden_dim=int(model_cfg.get("residual_hidden_dim", 256)),
        residual_layers=int(model_cfg.get("residual_layers", 2)),
        residual_scale=float(model_cfg.get("residual_scale", 1.0)),
        predict_size_residuals=bool(model_cfg.get("predict_size_residuals", True)),
        use_filter_state_features=bool(model_cfg.get("use_filter_state_features", False)),
        filter_state_feature_mode=str(model_cfg.get("filter_state_feature_mode", "full")),
        filter_state_center_position_normalization=str(
            model_cfg.get("filter_state_center_position_normalization", "none")
        ),
        filter_covariance_features=str(model_cfg.get("filter_covariance_features", "none")),
        initial_state_source=str(model_cfg.get("initial_state_source", "last_four")),
        rollout_transition=str(model_cfg.get("rollout_transition", "constant_velocity")),
        kalman_params=dict(cfg.get("kalman") or {}),
        cell_local_first_conv=bool(model_cfg.get("cell_local_first_conv", False)),
        cell_local_first_conv_representations=list(
            model_cfg.get("cell_local_first_conv_representations") or []
        ),
        representation_sequences=resolve_representation_sequences(data_cfg),
        temporal_aggregation_cfg=dict(model_cfg.get("temporal_aggregation") or {}),
        event_velocity_scale=event_velocity_scale,
        augment_event_amplitude=bool(model_cfg.get("augment_event_amplitude", False)),
    ).to(device)
    freeze_backbone = model_cfg.get("backbone", {}).get("freeze", False)
    if freeze_backbone:
        model.encoders.requires_grad_(False)
    if model_cfg.get("freeze_box_branch", False):
        state_dim = len(model.filter_state_feature_indices)
        box_features = state_dim if model.use_filter_state_features else 0
        if model.filter_covariance_features == "diag":
            box_features += state_dim
        if model.filter_covariance_features == "full":
            box_features += state_dim**2
        if not model.representations or not isinstance(model.image_fusion, torch.nn.Sequential) or not box_features:
            raise ValueError("Freezing the box branch requires a shared event and state fusion layer.")
        if float(cfg.get("train", {}).get("weight_decay", 0.)) != 0.:
            raise ValueError("Freezing the box branch requires zero optimizer weight decay.")
        model.requires_grad_(False)
        fusion = model.image_fusion[0].weight
        event_width = fusion.shape[1] - box_features
        gradient_mask = torch.arange(fusion.shape[1], device=device) < event_width
        fusion.requires_grad_(True).register_hook(lambda gradient: gradient * gradient_mask.to(gradient.device))
        if not freeze_backbone:
            model.encoders.requires_grad_(True)
        if model.event_velocity_gain is not None:
            model.event_velocity_gain.requires_grad_(True)
    return model

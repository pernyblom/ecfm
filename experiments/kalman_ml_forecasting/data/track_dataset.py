from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import pickle
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from ecfm.data.fred_dataset import FREDDataset
from ecfm.utils.file_io import retry_file_io
from ecfm.utils.event_representations import (
    EVENT_REPRESENTATIONS, render_event_tensor, _resolve_representation_alias,
    representation_options_for, event_representation_channels, resize_event_tensor,
)
from ..utils.config import resolve_spatial_cutout_config
from .input_cache import IndexedInputCache
from .cache_precompute import populate_instance_cache, precompute_loader_options


@dataclass
class KalmanForecastSample:
    inputs: Dict[str, torch.Tensor]
    past_boxes: torch.Tensor
    future_boxes: torch.Tensor
    past_times_s: torch.Tensor
    future_times_s: torch.Tensor
    frame_key: str
    frame_time_s: float
    track_id: int
    input_paths: Dict[str, Any]


@dataclass
class FrameItem:
    stem: str
    time_s: float


_FRAME_RE = re.compile(r"_frame_(\d+)", re.IGNORECASE)
_TRAILING_TIME_RE = re.compile(r"_(\d+)$")
_RGB_TIME_RE = re.compile(r"_(\d{2})_(\d{2})_(\d{2})\.(\d+)$")
_DATASET_RGB_REPS = {"rgb": "RGB", "padded_rgb": "PADDED_RGB"}
_DATASET_EVENT_FRAME_REPS = {"event_frames", "event_frame"}
_AUTO_EVENT_COUNT_CHANNELS = {
    "events": (0, 2),
    "xy": (0, 2),
    "xy_p45": (0, 2),
    "xy_m45": (0, 2),
    "xt": (0, 2),
    "xt_my": (0, 2),
    "yt": (0, 2),
    "yt_mx": (0, 2),
    "yt_p45": (0, 2),
    "yt_m45": (0, 2),
    "cstr3": (1,),
    "cstr3_fixed": (1,),
    "event_stack": (0, 1, 2),
}
_CHANNEL_NAME_TO_INDEX = {"red": 0, "r": 0, "green": 1, "g": 1, "blue": 2, "b": 2}


def _forecast_window_steps(*, history_ms: float, forecast_ms: float, label_period_s: float) -> tuple[int, int]:
    """Return intervals before/after the anchor, counting it as a history point."""
    history_points = max(1, int(round((history_ms / 1000.0) / label_period_s)))
    future_points = max(1, int(round((forecast_ms / 1000.0) / label_period_s)))
    return history_points - 1, future_points


def _pair(value: Any, *, name: str) -> tuple[float, float]:
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{name} must be a number or a two-item list.")
        return float(value[0]), float(value[1])
    scalar = float(value)
    return scalar, scalar


def _validate_box_augmentation(cfg: Dict[str, Any]) -> None:
    if not bool(cfg.get("enabled", False)):
        return
    offset_x, offset_y = _pair(
        cfg.get("center_offset_fraction", 0.0),
        name="box_augmentation.center_offset_fraction",
    )
    if offset_x < 0 or offset_y < 0:
        raise ValueError("box_augmentation.center_offset_fraction values must be >= 0.")
    scale_min, scale_max = _pair(
        cfg.get("size_scale_range", [1.0, 1.0]),
        name="box_augmentation.size_scale_range",
    )
    if scale_min <= 0 or scale_max < scale_min:
        raise ValueError("box_augmentation.size_scale_range must be positive and ordered [min, max].")
    probability = float(cfg.get("probability", 1.0))
    if not 0.0 <= probability <= 1.0:
        raise ValueError("box_augmentation.probability must be in [0, 1].")
    target = str(cfg.get("target", "all")).lower()
    if target not in {"all", "past", "future"}:
        raise ValueError("box_augmentation.target must be one of: all, past, future.")


def _augment_boxes(
    boxes: np.ndarray,
    cfg: Dict[str, Any],
    *,
    rng: Any,
) -> np.ndarray:
    """Randomly perturb normalized center-size boxes without modifying the input."""
    out = np.asarray(boxes, dtype=np.float32).copy()
    if out.size == 0 or not bool(cfg.get("enabled", False)):
        return out

    offset_x, offset_y = _pair(
        cfg.get("center_offset_fraction", 0.0),
        name="box_augmentation.center_offset_fraction",
    )
    scale_min, scale_max = _pair(
        cfg.get("size_scale_range", [1.0, 1.0]),
        name="box_augmentation.size_scale_range",
    )
    shared = bool(cfg.get("shared_across_sequence", False))
    random_shape = (1, 4) if shared else (out.shape[0], 4)
    random_values = np.asarray(rng.uniform(0.0, 1.0, size=random_shape), dtype=np.float32)
    if shared:
        random_values = np.broadcast_to(random_values, (out.shape[0], 4))

    probability = float(cfg.get("probability", 1.0))
    if shared:
        apply_mask = np.full((out.shape[0],), bool(rng.uniform() < probability))
    else:
        apply_mask = np.asarray(rng.uniform(0.0, 1.0, size=out.shape[0]) < probability)

    original_sizes = out[:, 2:4].copy()
    offsets = (random_values[:, 0:2] * 2.0 - 1.0) * np.asarray([offset_x, offset_y], dtype=np.float32)
    scales = scale_min + random_values[:, 2:4] * (scale_max - scale_min)
    out[apply_mask, 0:2] += offsets[apply_mask] * original_sizes[apply_mask]
    out[apply_mask, 2:4] *= scales[apply_mask]

    if bool(cfg.get("clip_to_frame", True)):
        out[:, 2:4] = np.clip(out[:, 2:4], 1.0e-6, 1.0)
        half_sizes = out[:, 2:4] * 0.5
        out[:, 0:2] = np.minimum(np.maximum(out[:, 0:2], half_sizes), 1.0 - half_sizes)
    return out


def _base_representation_name(rep: str) -> str:
    match = re.match(r"^(?P<base>.+)_\d+x\d+$", str(rep), flags=re.IGNORECASE)
    return match.group("base") if match is not None else str(rep)


def _sample_motion_features(
    *,
    cx_norm: float,
    cy_norm: float,
    vx_px_s: float,
    vy_px_s: float,
    feature_mode: str,
) -> list[float]:
    dx = float(cx_norm) - 0.5
    dy = float(cy_norm) - 0.5
    vx = float(vx_px_s)
    vy = float(vy_px_s)
    if feature_mode == "raw":
        return [float(cx_norm), float(cy_norm), vx, vy]
    if feature_mode == "centered":
        return [dx, dy, vx, vy]
    if feature_mode == "motion_priors":
        return [dx, dy, vx, vy, float(np.hypot(dx, dy)), float(np.hypot(vx, vy))]
    raise ValueError("feature_mode must be one of: raw, centered, motion_priors.")


def _fit_center_constant_acceleration(
    times_s: np.ndarray,
    centers_px: np.ndarray,
    *,
    anchor_time_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel_t = times_s.astype(np.float64) - float(anchor_time_s)
    design = np.stack([np.ones_like(rel_t), rel_t, 0.5 * rel_t * rel_t], axis=1)
    coeff, *_ = np.linalg.lstsq(design, centers_px.astype(np.float64), rcond=None)
    return coeff[0], coeff[1], coeff[2]


def _progress_iter(items: Iterable[int], *, desc: str, enabled: bool):
    if not enabled:
        yield from items
        return
    try:
        from tqdm import tqdm
    except ImportError:
        items = list(items)
        total = len(items)
        start = time.monotonic()
        for idx, item in enumerate(items, start=1):
            if idx == 1 or idx == total or idx % max(1, total // 20) == 0:
                elapsed = time.monotonic() - start
                print(f"{desc}: {idx}/{total} elapsed {elapsed:.1f}s")
            yield item
        return
    yield from tqdm(items, desc=desc, unit="removal", dynamic_ncols=True)


def _parse_frame_time_raw(name: str) -> Optional[int]:
    match = _FRAME_RE.search(name)
    if match:
        return int(match.group(1))
    match = _TRAILING_TIME_RE.search(name)
    if match:
        return int(match.group(1))
    return None


def _is_dataset_rgb_rep(rep: str) -> bool:
    return rep.lower() in _DATASET_RGB_REPS


def _is_dataset_event_frame_rep(rep: str) -> bool:
    return rep.lower() in _DATASET_EVENT_FRAME_REPS


def _is_dataset_native_rep(rep: str) -> bool:
    return _is_dataset_rgb_rep(rep) or _is_dataset_event_frame_rep(rep)


def _size_pair_from_config(value: Any, *, name: str) -> tuple[float, float]:
    if isinstance(value, dict):
        if "width" in value or "height" in value:
            return float(value.get("width", value.get("x", 0.0))), float(value.get("height", value.get("y", 0.0)))
        if "x" in value or "y" in value:
            return float(value.get("x", 0.0)), float(value.get("y", 0.0))
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"{name} must be a number or a two-item [width, height] value.")
        return float(value[0]), float(value[1])
    scalar = float(value)
    return scalar, scalar


def _spatial_cutout_mode(cfg: Dict[str, Any]) -> str:
    return str(cfg.get("mode", "none")).lower()


def _fixed_spatial_cutout_size(cfg: Dict[str, Any]) -> tuple[int, int] | None:
    mode = _spatial_cutout_mode(cfg)
    if mode not in {"fixed", "fixed_pixels", "fixed_px"}:
        return None
    size_value = cfg.get("size_px", cfg.get("fixed_size_px", cfg.get("size", None)))
    if size_value is None:
        raise ValueError("data.spatial_cutout fixed mode requires size_px or fixed_size_px.")
    cut_w, cut_h = _size_pair_from_config(size_value, name="data.spatial_cutout.size_px")
    cut_w_i = max(1, int(round(cut_w)))
    cut_h_i = max(1, int(round(cut_h)))
    return cut_w_i, cut_h_i


def _crop_array_with_padding(
    arr: np.ndarray,
    *,
    left: int,
    top: int,
    width: int,
    height: int,
    fill: float,
) -> np.ndarray:
    width = max(1, int(width))
    height = max(1, int(height))
    out = np.full((height, width, arr.shape[2]), float(fill), dtype=arr.dtype)
    src_left = max(0, int(left))
    src_top = max(0, int(top))
    src_right = min(arr.shape[1], int(left) + width)
    src_bottom = min(arr.shape[0], int(top) + height)
    if src_right <= src_left or src_bottom <= src_top:
        return out
    dst_left = src_left - int(left)
    dst_top = src_top - int(top)
    out[
        dst_top : dst_top + (src_bottom - src_top),
        dst_left : dst_left + (src_right - src_left),
        :,
    ] = arr[src_top:src_bottom, src_left:src_right, :]
    return out


def _fixed_spatial_cutout_geometry(
    image_size: Tuple[int, int],
    *,
    rep: str,
    anchor_box: np.ndarray,
    cfg: Dict[str, Any],
) -> tuple[int, int, int, int] | None:
    fixed_size = _fixed_spatial_cutout_size(cfg)
    if fixed_size is None:
        return None
    cut_w, cut_h = fixed_size
    img_w, img_h = image_size
    cx = float(anchor_box[0]) * img_w
    cy = float(anchor_box[1]) * img_h
    base_rep = _base_representation_name(rep).lower()
    if base_rep.startswith("xt"):
        width = cut_w
        height = img_h
        left = int(round(cx - width / 2.0))
        top = 0
    elif base_rep.startswith("yt"):
        width = img_w
        height = cut_h
        left = 0
        top = int(round(cy - height / 2.0))
    else:
        width = cut_w
        height = cut_h
        left = int(round(cx - width / 2.0))
        top = int(round(cy - height / 2.0))
    return left, top, width, height


def _fixed_spatial_cutout_array(
    arr: np.ndarray,
    *,
    rep: str,
    anchor_box: np.ndarray,
    cfg: Dict[str, Any],
) -> np.ndarray | None:
    geometry = _fixed_spatial_cutout_geometry(
        (int(arr.shape[1]), int(arr.shape[0])), rep=rep, anchor_box=anchor_box, cfg=cfg,
    )
    if geometry is None:
        return None
    left, top, width, height = geometry
    return _crop_array_with_padding(
        arr,
        left=left,
        top=top,
        width=width,
        height=height,
        fill=float(cfg.get("fill", cfg.get("fill_value", 0.0))),
    )


def _spatial_cutout_bounds(
    *,
    rep: str,
    image_size: Tuple[int, int],
    frame_size: Tuple[float, float],
    anchor_box: np.ndarray,
    cfg: Dict[str, Any],
) -> tuple[int, int, int, int] | None:
    mode = str(cfg.get("mode", "none")).lower()
    if mode in {"none", "disabled", "off", "false"}:
        return None
    if mode in {"box_fraction", "box_scale", "box"}:
        scale = float(cfg.get("scale", cfg.get("box_scale", cfg.get("fraction", 1.0))))
        if scale <= 0.0:
            raise ValueError("data.spatial_cutout scale/fraction must be > 0.")
        cut_w_px = float(anchor_box[2]) * float(frame_size[0]) * scale
        cut_h_px = float(anchor_box[3]) * float(frame_size[1]) * scale
    elif mode in {"fixed", "fixed_pixels", "fixed_px"}:
        size_value = cfg.get("size_px", cfg.get("fixed_size_px", cfg.get("size", None)))
        if size_value is None:
            raise ValueError("data.spatial_cutout fixed mode requires size_px or fixed_size_px.")
        cut_w_px, cut_h_px = _size_pair_from_config(size_value, name="data.spatial_cutout.size_px")
    else:
        raise ValueError(
            "data.spatial_cutout.mode must be one of: none, box_scale, box_fraction, fixed_pixels, fixed."
        )

    min_size_px = float(cfg.get("min_size_px", 1.0))
    cut_w_px = max(min_size_px, cut_w_px)
    cut_h_px = max(min_size_px, cut_h_px)
    frame_w, frame_h = float(frame_size[0]), float(frame_size[1])
    img_w, img_h = int(image_size[0]), int(image_size[1])
    cx_px = float(anchor_box[0]) * frame_w
    cy_px = float(anchor_box[1]) * frame_h
    base_rep = _base_representation_name(rep).lower()

    x0, x1 = 0, img_w
    y0, y1 = 0, img_h
    if base_rep.startswith("xt"):
        center = cx_px / frame_w * img_w
        half = cut_w_px / frame_w * img_w / 2.0
        x0, x1 = int(np.floor(center - half)), int(np.ceil(center + half))
    elif base_rep.startswith("yt"):
        center = cy_px / frame_h * img_h
        half = cut_h_px / frame_h * img_h / 2.0
        y0, y1 = int(np.floor(center - half)), int(np.ceil(center + half))
    else:
        center_x = cx_px / frame_w * img_w
        center_y = cy_px / frame_h * img_h
        half_w = cut_w_px / frame_w * img_w / 2.0
        half_h = cut_h_px / frame_h * img_h / 2.0
        x0, x1 = int(np.floor(center_x - half_w)), int(np.ceil(center_x + half_w))
        y0, y1 = int(np.floor(center_y - half_h)), int(np.ceil(center_y + half_h))

    x0 = max(0, min(img_w, x0))
    x1 = max(0, min(img_w, x1))
    y0 = max(0, min(img_h, y0))
    y1 = max(0, min(img_h, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _event_count_normalization_spec(
    channel_count: int,
    *,
    rep: str,
    cfg: Dict[str, Any],
) -> tuple[str, tuple[int, ...]]:
    """Resolve the effective normalization for both preprocessing and cache keys."""
    normalization = cfg.get("event_count_normalization", "none")
    if isinstance(normalization, dict):
        normalization_cfg = dict(normalization)
        mode = normalization_cfg.get("mode", "none")
    else:
        normalization_cfg = {}
        mode = normalization
    if isinstance(mode, bool):
        mode = "min_max" if mode else "none"
    mode = str(mode).lower().replace("-", "_")
    mode_aliases = {
        "off": "none",
        "disabled": "none",
        "false": "none",
        "minmax": "min_max",
        "per_channel_min_max": "min_max",
        "per_channel_max": "max",
        "global_min_max": "joint_min_max",
        "global_max": "joint_max",
    }
    mode = mode_aliases.get(mode, mode)
    if mode == "none":
        return "none", ()
    if mode not in {"min_max", "max", "joint_min_max", "joint_max"}:
        raise ValueError(
            "data.spatial_cutout.event_count_normalization mode must be one of: "
            "none, min_max, max, joint_min_max, joint_max."
        )

    channels_value = normalization_cfg.get("channels", "auto")
    if channels_value == "auto" or channels_value is None:
        channels = (tuple(range(channel_count)) if _base_representation_name(rep).lower() in {'event_stack', 'xt_event_stack', 'yt_event_stack'}
                    else _AUTO_EVENT_COUNT_CHANNELS.get(_base_representation_name(rep).lower(), ()))
    else:
        values = channels_value if isinstance(channels_value, (list, tuple)) else [channels_value]
        channels_list: list[int] = []
        for value in values:
            if isinstance(value, str) and not value.strip().isdigit():
                key = value.strip().lower()
                if key not in _CHANNEL_NAME_TO_INDEX:
                    raise ValueError(f"Unknown event-count channel {value!r} for representation {rep!r}.")
                channel = _CHANNEL_NAME_TO_INDEX[key]
            else:
                channel = int(value)
            if channel < 0 or channel >= channel_count:
                raise ValueError(
                    f"Event-count channel {channel} is out of range for representation {rep!r} "
                    f"with {channel_count} channels."
                )
            if channel not in channels_list:
                channels_list.append(channel)
        channels = tuple(channels_list)
    return (mode, tuple(sorted(channels))) if channels else ("none", ())


def _normalize_event_count_channels(
    arr: np.ndarray,
    *,
    rep: str,
    cfg: Dict[str, Any],
) -> np.ndarray:
    """Normalize rendered event-count channels after the spatial cutout."""
    mode, channels = _event_count_normalization_spec(arr.shape[2], rep=rep, cfg=cfg)
    if mode == "none":
        return arr

    out = arr.copy()

    def _scale(values: np.ndarray, *, subtract_min: bool) -> np.ndarray:
        minimum = float(values.min()) if subtract_min else 0.0
        maximum = float(values.max())
        denominator = maximum - minimum
        if denominator <= 0.0:
            return np.zeros_like(values) if subtract_min else values.copy()
        return np.clip((values - minimum) / denominator, 0.0, 1.0)

    if mode in {"joint_min_max", "joint_max"}:
        selected = out[:, :, list(channels)]
        out[:, :, list(channels)] = _scale(selected, subtract_min=mode == "joint_min_max")
    else:
        subtract_min = mode == "min_max"
        for channel in channels:
            out[:, :, channel] = _scale(out[:, :, channel], subtract_min=subtract_min)
    return out


def _prepare_event_tensor(tensor, size, *, source_size, rep, frame_size, anchor_box, spatial_cutout):
    """Apply the same spatial transforms to any float channel count."""
    cfg = resolve_spatial_cutout_config(spatial_cutout, rep)
    if not np.issubdtype(np.asarray(tensor).dtype, np.floating):
        raise ValueError(f'Event tensor {rep} must use a floating point dtype')
    tensor = np.asarray(tensor, dtype=np.float32)
    if tensor.ndim != 3 or min(tensor.shape) < 1 or not np.isfinite(tensor).all():
        raise ValueError(f'Event input {rep} must be a finite nonempty [C,H,W] tensor')
    arr = resize_event_tensor(tensor, source_size).transpose(1, 2, 0)
    cropped = _fixed_spatial_cutout_array(arr, rep=rep, anchor_box=anchor_box, cfg=cfg)
    if cropped is not None:
        arr = cropped
        if (arr.shape[1], arr.shape[0]) != tuple(size):
            raise ValueError(f'Fixed spatial cutout for {rep} disagrees with resolved image size')
    else:
        arr = resize_event_tensor(arr.transpose(2, 0, 1), size).transpose(1, 2, 0)
        bounds = _spatial_cutout_bounds(rep=rep, image_size=size, frame_size=frame_size, anchor_box=anchor_box, cfg=cfg)
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            cut = np.full_like(arr, float(cfg.get('fill', cfg.get('fill_value', 0))))
            cut[y0:y1, x0:x1] = arr[y0:y1, x0:x1]
            arr = cut
    arr = _normalize_event_count_channels(arr, rep=rep, cfg=cfg)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _load_image(
    path: Path | Image.Image | np.ndarray,
    size: Tuple[int, int],
    *,
    source_size: Tuple[int, int],
    rep: str,
    frame_size: Tuple[float, float],
    anchor_box: np.ndarray,
    spatial_cutout: Dict[str, Any],
) -> torch.Tensor:
    if isinstance(path, np.ndarray):
        return _prepare_event_tensor(path, size, source_size=source_size, rep=rep, frame_size=frame_size,
                                     anchor_box=anchor_box, spatial_cutout=spatial_cutout)
    spatial_cutout = resolve_spatial_cutout_config(spatial_cutout, rep)
    if isinstance(path, Image.Image):
        img = path.convert("RGB")
    else:
        def read_image():
            with Image.open(path) as source:
                return source.convert("RGB")
        img = retry_file_io(read_image, description=f"Reading input image {path}")
    if img.size != (source_size[0], source_size[1]):
        img = img.resize(source_size, resample=Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    fixed_cutout = _fixed_spatial_cutout_array(
        arr,
        rep=rep,
        anchor_box=anchor_box,
        cfg=spatial_cutout,
    )
    if fixed_cutout is not None:
        arr = fixed_cutout
        if (arr.shape[1], arr.shape[0]) != (size[0], size[1]):
            raise ValueError(
                f"Fixed spatial cutout for representation '{rep}' produced "
                f"{arr.shape[1]}x{arr.shape[0]}, but resolved image size is {size[0]}x{size[1]}."
            )
        arr = _normalize_event_count_channels(arr, rep=rep, cfg=spatial_cutout)
        return torch.from_numpy(arr).permute(2, 0, 1)
    if img.size != (size[0], size[1]):
        img = img.resize(size, resample=Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    bounds = _spatial_cutout_bounds(
        rep=rep,
        image_size=size,
        frame_size=frame_size,
        anchor_box=anchor_box,
        cfg=spatial_cutout,
    )
    if bounds is not None:
        x0, y0, x1, y1 = bounds
        fill = float(spatial_cutout.get("fill", spatial_cutout.get("fill_value", 0.0)))
        cut = np.full_like(arr, fill)
        cut[y0:y1, x0:x1, :] = arr[y0:y1, x0:x1, :]
        arr = cut
    arr = _normalize_event_count_channels(arr, rep=rep, cfg=spatial_cutout)
    return torch.from_numpy(arr).permute(2, 0, 1)


def _read_tracks(path: Path) -> Dict[int, List[Tuple[float, float, float, float, float]]]:
    tracks: Dict[int, List[Tuple[float, float, float, float, float]]] = {}
    if not path.exists():
        return tracks
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            t = float(parts[0])
            track_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
        except ValueError:
            continue
        tracks.setdefault(track_id, []).append((t, x, y, w, h))
    for rows in tracks.values():
        rows.sort(key=lambda item: item[0])
    return tracks


class TrackKalmanForecastDataset(torch.utils.data.Dataset):
    CACHE_VERSION = 7

    def __init__(
        self,
        *,
        images_root: Path,
        labels_root: Path,
        frame_size: Tuple[int, int],
        representations: List[str],
        image_sizes: Dict[str, Tuple[int, int]],
        history_ms: float,
        forecast_ms: float,
        source_image_sizes: Optional[Dict[str, Tuple[int, int]]] = None,
        folders: Optional[List[str]] = None,
        labels_subdir: str = "Event_YOLO",
        tracks_file: str = "cleaned_tracks.txt",
        label_time_unit: float = 1e-6,
        track_time_unit: float = 1.0,
        time_align: str = "auto",
        image_window_ms: float = 400.0,
        image_window_mode: str = "trailing",
        verify_render_manifest: bool = True,
        render_manifest_name: str = "render_manifest.json",
        window_tolerance_ms: float = 5.0,
        label_period_s: Optional[float] = None,
        min_track_duration_ms: Optional[float] = None,
        max_tracks: Optional[int] = None,
        max_samples: Optional[int] = None,
        anchor_selection: Optional[Dict[str, List[str]]] = None,
        seed: int = 123,
        cache_dir: Optional[Path] = None,
        filter_missing_representations: bool = True,
        require_representations: bool = True,
        sample_decorrelation: Optional[Dict[str, Any]] = None,
        spatial_cutout: Optional[Dict[str, Any]] = None,
        box_augmentation: Optional[Dict[str, Any]] = None,
        representation_sequences: Optional[Dict[str, Dict[str, int]]] = None,
        event_image_source: str = "rendered",
        events_root: Optional[Path] = None,
        temporal_bins: int = 224,
        cstr_max_count: Optional[float] = None,
        time_surface_tau_ms: Optional[float] = None,
        event_cache_bytes: int = 32 * 1024 * 1024,
        representation_options: Optional[Dict[str, Any]] = None,
        representation_channels: Optional[Dict[str, int]] = None,
        instance_cache: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.images_root = Path(images_root)
        self.labels_root = Path(labels_root)
        self.event_image_source = str(event_image_source)
        self.events_root = Path(events_root) if events_root is not None else self.labels_root
        self.temporal_bins = int(temporal_bins)
        self.cstr_max_count = cstr_max_count
        self.time_surface_tau_ms = time_surface_tau_ms
        self.event_cache_bytes = int(event_cache_bytes)
        self._indexed_source = None
        self.representation_options = dict(representation_options or {})
        self.representation_channels = {
            rep: event_representation_channels(rep, representation_options_for(rep, self.representation_options))
            for rep in representations
        }
        self.representation_channels.update(representation_channels or {})
        self.frame_size = (float(frame_size[0]), float(frame_size[1]))
        self.representations = list(representations)
        self.image_sizes = {str(k): (int(v[0]), int(v[1])) for k, v in image_sizes.items()}
        self.source_image_sizes = {
            str(k): (int(v[0]), int(v[1]))
            for k, v in dict(source_image_sizes or image_sizes).items()
        }
        self.history_ms = float(history_ms)
        self.forecast_ms = float(forecast_ms)
        self.folders = folders
        self.anchor_selection = (
            {folder: frozenset(stems) for folder, stems in anchor_selection.items()}
            if anchor_selection is not None
            else None
        )
        self.labels_subdir = labels_subdir
        self.tracks_file = tracks_file
        self.label_time_unit = float(label_time_unit)
        self.track_time_unit = float(track_time_unit)
        self.time_align = str(time_align)
        self.image_window_ms = float(image_window_ms)
        self.image_window_mode = str(image_window_mode)
        self.verify_render_manifest = bool(verify_render_manifest)
        self.render_manifest_name = str(render_manifest_name)
        self.window_tolerance_ms = float(window_tolerance_ms)
        self.label_period_s = None if label_period_s is None else float(label_period_s)
        self.min_track_duration_ms = None if min_track_duration_ms is None else float(min_track_duration_ms)
        self.max_tracks = max_tracks
        self.max_samples = max_samples
        self.seed = int(seed)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.filter_missing_representations = bool(filter_missing_representations)
        self.require_representations = bool(require_representations)
        self.sample_decorrelation = dict(sample_decorrelation or {})
        self.spatial_cutout = dict(spatial_cutout or {})
        self.box_augmentation = dict(box_augmentation or {})
        self.instance_cache = dict(instance_cache or {})
        self._input_cache = None
        self._input_cache_complete = False
        self._input_cache_signatures = {}
        self._input_cache_sources = {}
        self.representation_sequences = {
            str(rep): {
                "length": int(spec["length"]),
                "stride": int(spec.get("stride", 1)),
            }
            for rep, spec in dict(representation_sequences or {}).items()
        }
        self._folder_manifests: Dict[str, Optional[dict]] = {}
        self._folder_manifest_entries: Dict[str, Optional[Dict[str, dict]]] = {}
        self._folder_rgb_indices: Dict[Tuple[str, str], List[Tuple[float, Path]]] = {}
        self._folder_event_frame_indices: Dict[str, List[Tuple[float, Path]]] = {}

        if self.frame_size[0] <= 0 or self.frame_size[1] <= 0:
            raise ValueError("frame_size must contain positive width and height.")
        if self.history_ms <= 0 or self.forecast_ms <= 0:
            raise ValueError("history_ms and forecast_ms must be > 0.")
        if self.min_track_duration_ms is not None and self.min_track_duration_ms <= 0:
            raise ValueError("min_track_duration_ms must be > 0 when set.")
        missing_sizes = [rep for rep in self.representations if rep not in self.image_sizes]
        if missing_sizes:
            raise ValueError(f"Missing image sizes for representations: {missing_sizes}")
        missing_source_sizes = [rep for rep in self.representations if rep not in self.source_image_sizes]
        if missing_source_sizes:
            raise ValueError(f"Missing source image sizes for representations: {missing_source_sizes}")
        if self.image_window_mode not in {"trailing", "center", "leading"}:
            raise ValueError(f"Unknown image_window_mode: {self.image_window_mode}")
        if self.event_image_source not in {"rendered", "indexed"}:
            raise ValueError('event_image_source must be rendered or indexed')
        if self.event_image_source == 'indexed':
            if self.folders is None:
                raise ValueError('Indexed event inputs require explicit FRED sequence folders')
            if self.image_window_mode != 'trailing':
                raise ValueError('Indexed forecasting inputs require causal trailing windows')
            if not np.isfinite(self.image_window_ms) or self.image_window_ms <= 0:
                raise ValueError('image_window_ms must be finite and positive')
            if self.temporal_bins < 1 or self.event_cache_bytes < 0:
                raise ValueError('temporal_bins must be positive and event_cache_bytes nonnegative')
            if time_surface_tau_ms is not None and (not np.isfinite(time_surface_tau_ms) or time_surface_tau_ms <= 0):
                raise ValueError('time_surface_tau_ms must be finite and positive')
            for rep in self.representations:
                if self._is_indexed_rep(rep):
                    base, _, _ = _resolve_representation_alias(rep)
                    if base not in EVENT_REPRESENTATIONS:
                        raise ValueError(f'Unsupported indexed event representation: {rep}')
                    if base == 'cstr3_fixed' and (cstr_max_count is None or not np.isfinite(cstr_max_count) or cstr_max_count <= 0):
                        raise ValueError('Indexed cstr3_fixed requires positive cstr_max_count')
        _validate_box_augmentation(self.box_augmentation)
        if bool(self.instance_cache.get("enabled", False)):
            mode = str(self.instance_cache.get("mode", "lazy"))
            if mode not in {"lazy", "eager"}:
                raise ValueError("data.instance_cache.mode must be lazy or eager.")
            if mode == "eager":
                precompute_loader_options(dict(self.instance_cache.get("precompute") or {}))
            if self.event_image_source != "indexed" and not bool(self.instance_cache.get("include_rgb", False)):
                raise ValueError("data.instance_cache requires data.event_image_source: indexed or include_rgb: true.")
            if bool(self.box_augmentation.get("enabled", False)):
                raise ValueError("data.instance_cache does not support data.box_augmentation.enabled: true.")
            if not self.instance_cache.get("dir") and self.cache_dir is None:
                raise ValueError("data.instance_cache requires instance_cache.dir or data.cache_dir.")
            level = int(self.instance_cache.get("compression_level", 1))
            if not 0 <= level <= 9:
                raise ValueError("data.instance_cache.compression_level must be between 0 and 9.")
        unknown_sequence_reps = sorted(set(self.representation_sequences) - set(self.representations))
        if unknown_sequence_reps:
            raise ValueError(
                "representation_sequences contains unconfigured representations: "
                f"{unknown_sequence_reps}"
            )
        for rep, spec in self.representation_sequences.items():
            if spec["length"] < 2 or spec["stride"] < 1:
                raise ValueError(
                    f"Invalid sequence settings for {rep!r}: length must be >= 2 and stride >= 1."
                )

        self.frames_by_folder = self._discover_frames()
        self.allowed_tracks = self._select_track_subset()
        cached = self._load_cache()
        if cached is not None:
            self.samples = cached
            self._filter_cached_missing_representations()
        else:
            self.samples = self._build_samples()
            self._apply_sample_limit()
            self._apply_sample_decorrelation()
            self._apply_cache_box_augmentation()
            self._save_cache()

        if self.samples and bool(self.instance_cache.get("enabled", False)) and any(
            self._cache_representation(rep) for rep in self.representations
        ):
            directory = Path(self.instance_cache["dir"]) if self.instance_cache.get("dir") else self.cache_dir
            self._input_cache = IndexedInputCache(
                directory, compression_level=int(self.instance_cache.get("compression_level", 1))
            )
            mode = str(self.instance_cache.get("mode", "lazy"))
            print(f"Input cutout cache: {self._input_cache.path} (mode={mode})")
            if mode == "eager":
                populate_instance_cache(self)

    def _labels_dir(self, folder: str) -> Path:
        return self.labels_root / folder / self.labels_subdir if self.folders is not None else self.labels_root

    def _images_dir(self, folder: str) -> Path:
        return self.images_root / folder if self.folders is not None else self.images_root

    def _tracks_path(self, folder: str) -> Path:
        return self.labels_root / folder / self.tracks_file if self.folders is not None else self.labels_root / self.tracks_file

    def _dataset_rgb_dir(self, folder: str, rep: str) -> Path:
        dirname = _DATASET_RGB_REPS[rep.lower()]
        return self.labels_root / folder / dirname if self.folders is not None else self.labels_root / dirname

    def _dataset_event_frames_dir(self, folder: str) -> Path:
        return self.labels_root / folder / "Event" / "Frames" if self.folders is not None else self.labels_root / "Event" / "Frames"

    def _manifest_path(self, folder: str) -> Path:
        return self._images_dir(folder) / self.render_manifest_name

    def _parse_rgb_time(self, path: Path) -> Optional[float]:
        match = _RGB_TIME_RE.search(path.stem)
        if not match:
            return None
        hh, mm, ss, frac = match.groups()
        try:
            micros = int(frac.ljust(6, "0")[:6])
            return int(hh) * 3600.0 + int(mm) * 60.0 + int(ss) + micros / 1_000_000.0
        except ValueError:
            return None

    def _build_rgb_index(self, folder: str, rep: str) -> List[Tuple[float, Path]]:
        key = (folder, rep.lower())
        if key in self._folder_rgb_indices:
            return self._folder_rgb_indices[key]
        rgb_dir = self._dataset_rgb_dir(folder, rep)
        files = []
        if rgb_dir.exists():
            files = [
                path
                for pattern in ("*.jpg", "*.png", "*.jpeg")
                for path in sorted(rgb_dir.glob(pattern))
                if not path.name.startswith(".") and not path.name.startswith("._")
            ]
        parsed = [self._parse_rgb_time(path) for path in files]
        out: List[Tuple[float, Path]] = []
        if any(t is not None for t in parsed):
            base = next(t for t in parsed if t is not None)
            for path, t in zip(files, parsed):
                if t is not None:
                    out.append(((t - base) * 1_000_000.0 * self.label_time_unit, path))
        else:
            out = [(float(idx), path) for idx, path in enumerate(files)]
        out.sort(key=lambda item: item[0])
        self._folder_rgb_indices[key] = out
        return out

    def _find_rgb_frame(self, folder: str, rep: str, label_time_s: float) -> Optional[Path]:
        rgb_index = self._build_rgb_index(folder, rep)
        if not rgb_index:
            return None
        times = [t for t, _ in rgb_index]
        idx = int(np.searchsorted(times, label_time_s, side="left"))
        if idx <= 0:
            return rgb_index[0][1]
        if idx >= len(rgb_index):
            return rgb_index[-1][1]
        before_t, before_path = rgb_index[idx - 1]
        after_t, after_path = rgb_index[idx]
        return before_path if abs(label_time_s - before_t) <= abs(after_t - label_time_s) else after_path

    def _build_event_frame_index(self, folder: str) -> List[Tuple[float, Path]]:
        if folder in self._folder_event_frame_indices:
            return self._folder_event_frame_indices[folder]
        frames_dir = self._dataset_event_frames_dir(folder)
        files = []
        if frames_dir.exists():
            files = [
                path
                for pattern in ("*.png", "*.jpg", "*.jpeg")
                for path in sorted(frames_dir.glob(pattern))
                if not path.name.startswith(".") and not path.name.startswith("._")
            ]
        out = []
        for path in files:
            time_raw = _parse_frame_time_raw(path.stem)
            if time_raw is not None:
                out.append((float(time_raw) * self.label_time_unit, path))
        out.sort(key=lambda item: item[0])
        self._folder_event_frame_indices[folder] = out
        return out

    def _find_event_frame(self, folder: str, stem: str, label_time_s: float) -> Optional[Path]:
        frames_dir = self._dataset_event_frames_dir(folder)
        for suffix in (".png", ".jpg", ".jpeg"):
            candidate = frames_dir / f"{stem}{suffix}"
            if candidate.exists():
                return candidate
        frame_index = self._build_event_frame_index(folder)
        if not frame_index:
            return None
        times = [t for t, _ in frame_index]
        idx = int(np.searchsorted(times, label_time_s, side="left"))
        if idx <= 0:
            return frame_index[0][1]
        if idx >= len(frame_index):
            return frame_index[-1][1]
        before_t, before_path = frame_index[idx - 1]
        after_t, after_path = frame_index[idx]
        return before_path if abs(label_time_s - before_t) <= abs(after_t - label_time_s) else after_path

    def _is_indexed_rep(self, rep: str) -> bool:
        return self.event_image_source == 'indexed' and not _is_dataset_native_rep(rep)

    def _cache_representation(self, rep: str) -> bool:
        return self._is_indexed_rep(rep) or (
            bool(self.instance_cache.get("include_rgb", False)) and _is_dataset_rgb_rep(rep)
        )

    def _indexed_events(self) -> FREDDataset:
        if self._indexed_source is None:
            folders = [folder for folder in self.folders
                       if (self.events_root / folder / 'Event/events.raw').is_file()
                       and (self.events_root / folder / 'Event/events.raw.tmp_index').is_file()]
            # FREDDataset owns bounded reader/event caches and metadata only at construction.
            self._indexed_source = FREDDataset(
                self.events_root, sequences=folders, frame_source='grid', frame_stride_us=1, modalities=(),
                event_window_s=self.image_window_ms / 1000, missing_raw='skip',
                event_cache_bytes=self.event_cache_bytes,
            )
        return self._indexed_source

    def _resolve_input_path(self, folder: str, stem: str, rep: str, label_time_s: float) -> Optional[Path | dict]:
        if self._is_indexed_rep(rep):
            raw = self.events_root / folder / 'Event/events.raw'
            if not raw.is_file() or not raw.with_suffix('.raw.tmp_index').is_file():
                return None
            return {'raw': str(raw), 'time_us': round(label_time_s * 1e6)}
        for suffix in ('.npz', '.npy', '.png'):
            rendered_path = self._images_dir(folder) / f"{stem}_{rep}{suffix}"
            if rendered_path.exists():
                return rendered_path
        if _is_dataset_rgb_rep(rep):
            return self._find_rgb_frame(folder, rep, label_time_s)
        if _is_dataset_event_frame_rep(rep):
            return self._find_event_frame(folder, stem, label_time_s)
        return None

    def _resolve_input_paths(
        self,
        folder: str,
        frames: List[FrameItem],
        anchor_frame_idx: int,
        rep: str,
    ) -> Optional[str | dict | List[Any]]:
        """Resolve one image or a causal sequence ending at the anchor frame."""
        spec = self.representation_sequences.get(rep)
        if spec is None:
            item = frames[anchor_frame_idx]
            path = self._resolve_input_path(folder, item.stem, rep, item.time_s)
            return None if path is None else path if isinstance(path, dict) else str(path)
        indices = [
            anchor_frame_idx - offset * spec["stride"]
            for offset in range(spec["length"] - 1, -1, -1)
        ]
        if indices[0] < 0:
            return None
        paths: List[Any] = []
        for frame_idx in indices:
            item = frames[frame_idx]
            path = self._resolve_input_path(folder, item.stem, rep, item.time_s)
            if path is None:
                return None
            paths.append(path if isinstance(path, dict) else str(path))
        return paths

    def _has_all_reps(self, folder: str, stem: str, label_time_s: float) -> bool:
        return all(self._resolve_input_path(folder, stem, rep, label_time_s) is not None for rep in self.representations)

    def _load_render_manifest(self, folder: str) -> Optional[dict]:
        if folder in self._folder_manifests:
            return self._folder_manifests[folder]
        path = self._manifest_path(folder)
        if not path.exists():
            self._folder_manifests[folder] = None
            return None
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None
        self._folder_manifests[folder] = manifest
        return manifest

    def _validate_manifest_entry(self, folder: str, stem: str) -> None:
        if not self.verify_render_manifest:
            return
        if all(_is_dataset_native_rep(rep) or self._is_indexed_rep(rep) for rep in self.representations):
            return
        manifest = self._load_render_manifest(folder)
        if manifest is None:
            raise FileNotFoundError(f"Missing render manifest for folder '{folder or '.'}'.")
        params = manifest.get("render_params") or {}
        if params.get("window_mode") != self.image_window_mode:
            raise ValueError(
                f"Render manifest mode mismatch for '{folder}/{stem}': expected "
                f"{self.image_window_mode}, found {params.get('window_mode')}."
            )
        by_stem = self._folder_manifest_entries.get(folder)
        if by_stem is None:
            by_stem = {
                entry.get("label_stem"): entry
                for entry in manifest.get("files", [])
                if entry.get("label_stem") is not None
            }
            self._folder_manifest_entries[folder] = by_stem
        entry = by_stem.get(stem)
        if entry is None:
            raise ValueError(f"Render manifest missing anchor stem '{folder}/{stem}'.")
        actual_s = float(entry.get("window_duration_render_units", -1.0)) * self.label_time_unit
        expected_s = self.image_window_ms / 1000.0
        tol_s = self.window_tolerance_ms / 1000.0
        if abs(actual_s - expected_s) > tol_s:
            raise ValueError(
                f"Render manifest duration mismatch for '{folder}/{stem}': expected "
                f"{expected_s:.6f}s, found {actual_s:.6f}s."
            )

    def _discover_frames(self) -> Dict[str, List[FrameItem]]:
        out: Dict[str, List[FrameItem]] = {}
        folders = [""] if self.folders is None else list(self.folders)
        for folder in folders:
            labels_dir = self._labels_dir(folder)
            if not labels_dir.exists():
                continue
            items: List[FrameItem] = []
            for txt in sorted(labels_dir.glob("*.txt")):
                time_raw = _parse_frame_time_raw(txt.stem)
                if time_raw is None:
                    continue
                time_s = float(time_raw) * self.label_time_unit
                if (
                    not self.require_representations
                    or self._has_all_reps(folder, txt.stem, time_s)
                    or not self.filter_missing_representations
                ):
                    items.append(FrameItem(stem=txt.stem, time_s=time_s))
            items.sort(key=lambda x: x.time_s)
            out[folder] = items
        return out

    def _select_track_subset(self) -> Optional[set[tuple[str, int]]]:
        if self.max_tracks is None:
            return None
        keys: List[tuple[str, int]] = []
        for folder in self.frames_by_folder:
            for track_id in _read_tracks(self._tracks_path(folder)):
                keys.append((folder, int(track_id)))
        rng = np.random.default_rng(self.seed)
        rng.shuffle(keys)
        return set(keys[: self.max_tracks])

    def _resolve_label_period_s(self, frames: List[FrameItem]) -> float:
        if self.label_period_s is not None:
            return self.label_period_s
        if len(frames) < 2:
            raise ValueError("Need at least two frames to infer label_period_s.")
        diffs = np.diff(np.asarray([f.time_s for f in frames], dtype=np.float64))
        diffs = diffs[diffs > 0]
        if diffs.size == 0:
            raise ValueError("Could not infer positive label period from frame timestamps.")
        return float(np.median(diffs))

    def _window_spec(self, label_period_s: float) -> tuple[int, int]:
        return _forecast_window_steps(
            history_ms=self.history_ms,
            forecast_ms=self.forecast_ms,
            label_period_s=label_period_s,
        )

    def _eligibility_window(self, *, history_steps: int, future_steps: int, label_period_s: float) -> int:
        prediction_window = int(history_steps) + int(future_steps) + 1
        if self.min_track_duration_ms is None:
            return prediction_window
        min_duration_steps = max(1, int(round((self.min_track_duration_ms / 1000.0) / label_period_s)))
        return max(prediction_window, min_duration_steps + 1)

    def _align_track_times(self, track_times: np.ndarray, label_times: np.ndarray) -> np.ndarray:
        times = track_times.copy()
        if self.time_align == "start":
            return times + (label_times[0] - times[0])
        if self.time_align == "auto":
            shift = label_times[0] - times[0]
            no_shift = int(np.sum((label_times >= times[0]) & (label_times <= times[-1])))
            shifted = int(np.sum((label_times >= times[0] + shift) & (label_times <= times[-1] + shift)))
            return times + shift if shifted > no_shift else times
        if self.time_align == "none":
            return times
        raise ValueError(f"Unknown time_align: {self.time_align}")

    def _build_samples(self) -> list[dict]:
        samples: list[dict] = []
        skipped_missing = 0
        skipped_short_tracks = 0
        skipped_short_tracklets = 0
        missing_by_rep: Counter = Counter()
        frame_w, frame_h = self.frame_size
        for folder, frames in self.frames_by_folder.items():
            if not frames:
                continue
            tracks = _read_tracks(self._tracks_path(folder))
            if not tracks:
                continue
            label_period_s = self._resolve_label_period_s(frames)
            history_steps, future_steps = self._window_spec(label_period_s)
            window = history_steps + future_steps + 1
            eligibility_window = self._eligibility_window(
                history_steps=history_steps,
                future_steps=future_steps,
                label_period_s=label_period_s,
            )
            label_times = np.asarray([f.time_s for f in frames], dtype=np.float64)
            label_stems = [f.stem for f in frames]
            for track_id, rows in tracks.items():
                if self.allowed_tracks is not None and (folder, int(track_id)) not in self.allowed_tracks:
                    continue
                times = np.asarray([t for t, *_ in rows], dtype=np.float64) * self.track_time_unit
                if times.size == 0:
                    continue
                times = self._align_track_times(times, label_times)
                mask = (label_times >= times[0]) & (label_times <= times[-1])
                if not np.any(mask):
                    continue
                idxs = np.nonzero(mask)[0]
                query_times = label_times[idxs]
                if self.min_track_duration_ms is not None:
                    usable_duration_s = float(query_times[-1] - query_times[0]) if query_times.size >= 2 else 0.0
                    if usable_duration_s < self.min_track_duration_ms / 1000.0:
                        skipped_short_tracks += 1
                        continue
                xs = np.interp(query_times, times, np.asarray([x for _, x, _, _, _ in rows], dtype=np.float64))
                ys = np.interp(query_times, times, np.asarray([y for _, _, y, _, _ in rows], dtype=np.float64))
                ws = np.interp(query_times, times, np.asarray([w for _, _, _, w, _ in rows], dtype=np.float64))
                hs = np.interp(query_times, times, np.asarray([h for _, _, _, _, h in rows], dtype=np.float64))
                boxes = np.stack(
                    [(xs + ws / 2.0) / frame_w, (ys + hs / 2.0) / frame_h, ws / frame_w, hs / frame_h],
                    axis=-1,
                )
                stems = [label_stems[i] for i in idxs]
                prediction_candidates = max(0, len(stems) - window + 1)
                eligible_candidates = max(0, len(stems) - eligibility_window + 1)
                skipped_short_tracklets += max(0, prediction_candidates - eligible_candidates)
                for start in range(0, eligible_candidates):
                    end = start + window
                    anchor_idx = history_steps
                    anchor_stem = stems[start + anchor_idx]
                    if self.anchor_selection is not None and anchor_stem not in self.anchor_selection.get(folder, ()):
                        continue
                    anchor_time = float(query_times[start + anchor_idx])
                    input_paths: Dict[str, Any] = {}
                    if self.require_representations:
                        anchor_frame_idx = int(idxs[start + anchor_idx])
                        resolved_paths = {
                            rep: self._resolve_input_paths(folder, frames, anchor_frame_idx, rep)
                            for rep in self.representations
                        }
                        missing = [rep for rep, path in resolved_paths.items() if path is None]
                        if missing:
                            if self.filter_missing_representations:
                                skipped_missing += 1
                                missing_by_rep.update(missing)
                                continue
                            raise FileNotFoundError(
                                f"Missing representation file(s) for '{folder}/{anchor_stem}': {missing}"
                            )
                        manifest_stems = {anchor_stem}
                        for rep, spec in self.representation_sequences.items():
                            if _is_dataset_native_rep(rep) or self._is_indexed_rep(rep):
                                continue
                            manifest_stems.update(
                                frames[anchor_frame_idx - offset * spec["stride"]].stem
                                for offset in range(spec["length"])
                            )
                        for manifest_stem in manifest_stems:
                            self._validate_manifest_entry(folder, manifest_stem)
                        input_paths = {
                            rep: path for rep, path in resolved_paths.items() if path is not None
                        }
                    samples.append(
                        {
                            "folder": folder,
                            "track_id": int(track_id),
                            "anchor_stem": anchor_stem,
                            "anchor_time_s": anchor_time,
                            "input_paths": input_paths,
                            "past_boxes": boxes[start : start + anchor_idx + 1].astype(np.float32),
                            "future_boxes": boxes[start + anchor_idx + 1 : end].astype(np.float32),
                            "past_times_s": query_times[start : start + anchor_idx + 1].astype(np.float32),
                            "future_times_s": query_times[start + anchor_idx + 1 : end].astype(np.float32),
                        }
                    )
        if skipped_missing:
            rep_summary = ", ".join(f"{rep}={count}" for rep, count in sorted(missing_by_rep.items()))
            print(f"Warning: skipped {skipped_missing} Kalman ML samples with missing representations: {rep_summary}")
        if skipped_short_tracks:
            print(
                f"Skipped {skipped_short_tracks} Kalman ML tracks shorter than "
                f"data.min_track_duration_ms={self.min_track_duration_ms:.6g}."
            )
        if skipped_short_tracklets:
            print(
                f"Skipped {skipped_short_tracklets} Kalman ML tracklets shorter than "
                f"data.min_track_duration_ms={self.min_track_duration_ms:.6g}."
            )
        return samples

    def _filter_cached_missing_representations(self) -> None:
        if not self.samples:
            return
        kept = []
        def exists(item):
            if isinstance(item, dict):
                raw = Path(item['raw'])
                return raw.is_file() and raw.with_suffix('.raw.tmp_index').is_file()
            return Path(item).exists()
        for sample in self.samples:
            if all(
                all(exists(item) for item in path) if isinstance(path, list) else exists(path)
                for path in sample.get("input_paths", {}).values()
            ):
                kept.append(sample)
            elif not self.filter_missing_representations:
                raise FileNotFoundError(f"Missing cached representation for {sample.get('anchor_stem')}")
        self.samples = kept

    def _sample_decorrelation_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feature_mode = str(self.sample_decorrelation.get("feature_mode", "motion_priors"))
        frame_w, frame_h = self.frame_size
        rows_x = []
        rows_y = []
        rows_vel = []
        for sample in self.samples:
            boxes = np.concatenate(
                [
                    np.asarray(sample["past_boxes"], dtype=np.float64),
                    np.asarray(sample["future_boxes"], dtype=np.float64),
                ],
                axis=0,
            )
            times = np.concatenate(
                [
                    np.asarray(sample["past_times_s"], dtype=np.float64),
                    np.asarray(sample["future_times_s"], dtype=np.float64),
                ],
                axis=0,
            )
            centers_px = np.stack([boxes[:, 0] * frame_w, boxes[:, 1] * frame_h], axis=1)
            pos, vel, accel = _fit_center_constant_acceleration(
                times,
                centers_px,
                anchor_time_s=float(sample["past_times_s"][-1]),
            )
            rows_x.append(
                _sample_motion_features(
                    cx_norm=float(pos[0] / frame_w),
                    cy_norm=float(pos[1] / frame_h),
                    vx_px_s=float(vel[0]),
                    vy_px_s=float(vel[1]),
                    feature_mode=feature_mode,
                )
            )
            rows_y.append([float(accel[0]), float(accel[1])])
            rows_vel.append([float(vel[0]), float(vel[1])])
        return (
            np.asarray(rows_x, dtype=np.float64),
            np.asarray(rows_y, dtype=np.float64),
            np.asarray(rows_vel, dtype=np.float64),
        )

    @staticmethod
    def _decorrelation_motion_summary(accel: np.ndarray, velocity: np.ndarray, selected: np.ndarray) -> dict[str, float]:
        accel = np.asarray(accel, dtype=np.float64)[selected]
        velocity = np.asarray(velocity, dtype=np.float64)[selected]
        if accel.size == 0:
            return {
                "abs_accel_mean": float("nan"),
                "abs_accel_median": float("nan"),
                "abs_accel_p90": float("nan"),
                "turning_accel_mean": float("nan"),
                "turning_accel_median": float("nan"),
                "turning_accel_p90": float("nan"),
                "turning_fraction_mean": float("nan"),
            }
        abs_accel = np.linalg.norm(accel, axis=1)
        speed = np.linalg.norm(velocity, axis=1)
        cross = velocity[:, 0] * accel[:, 1] - velocity[:, 1] * accel[:, 0]
        turning_accel = np.divide(
            np.abs(cross),
            speed,
            out=np.zeros_like(abs_accel),
            where=speed > 1.0e-9,
        )
        turning_fraction = np.divide(
            turning_accel,
            abs_accel,
            out=np.zeros_like(abs_accel),
            where=abs_accel > 1.0e-9,
        )
        return {
            "abs_accel_mean": float(np.mean(abs_accel)),
            "abs_accel_median": float(np.median(abs_accel)),
            "abs_accel_p90": float(np.percentile(abs_accel, 90.0)),
            "turning_accel_mean": float(np.mean(turning_accel)),
            "turning_accel_median": float(np.median(turning_accel)),
            "turning_accel_p90": float(np.percentile(turning_accel, 90.0)),
            "turning_fraction_mean": float(np.mean(turning_fraction)),
        }

    @staticmethod
    def _score_decorrelation_stats(
        n: float,
        sum_x: np.ndarray,
        sum_y: np.ndarray,
        sum_xx: np.ndarray,
        sum_xy: np.ndarray,
        sum_yy: np.ndarray,
        *,
        ridge_lambda: float,
        corr_weight: float,
        r2_weight: float,
        mean_accel_weight: float,
    ) -> dict[str, float]:
        if n < 4:
            return {
                "score": float("inf"),
                "samples": float(n),
                "mean_abs_corr": float("inf"),
                "mean_r2": float("inf"),
                "mean_accel_norm": float("inf"),
            }
        mean_y = sum_y / n
        centered_xx = sum_xx - np.outer(sum_x, sum_x) / n
        centered_xy = sum_xy - np.outer(sum_x, sum_y) / n
        centered_yy = sum_yy - np.outer(sum_y, sum_y) / n
        std_x = np.sqrt(np.maximum(np.diag(centered_xx) / n, 1.0e-18))
        std_y = np.sqrt(np.maximum(np.diag(centered_yy) / n, 1.0e-18))
        xtx = centered_xx / np.outer(std_x, std_x)
        xty = centered_xy / np.outer(std_x, std_y)
        yty = centered_yy / np.outer(std_y, std_y)
        corr = np.abs(xty / max(1.0, n - 1.0))
        ridge = float(ridge_lambda) * np.eye(xtx.shape[0], dtype=np.float64)
        beta = np.linalg.solve(xtx + ridge, xty)
        sse = np.diag(yty - 2.0 * beta.T @ xty + beta.T @ xtx @ beta)
        sst = np.maximum(np.diag(yty), 1.0e-9)
        r2 = 1.0 - sse / np.maximum(sst, 1.0e-9)
        mean_abs_corr = float(np.mean(corr))
        mean_r2 = float(np.mean(np.maximum(r2, 0.0)))
        mean_accel_norm = float(np.linalg.norm(mean_y))
        return {
            "score": float(
                corr_weight * mean_abs_corr
                + r2_weight * mean_r2
                + mean_accel_weight * mean_accel_norm
            ),
            "samples": float(n),
            "mean_abs_corr": mean_abs_corr,
            "mean_r2": mean_r2,
            "mean_accel_norm": mean_accel_norm,
        }

    def _apply_sample_decorrelation(self) -> None:
        cfg = self.sample_decorrelation
        if not bool(cfg.get("enabled", False)):
            return
        if not self.samples:
            return
        split_name = cfg.get("_split_name")
        split_text = f" for split '{split_name}'" if split_name else ""
        seed_raw = cfg.get("seed")
        seed = self.seed if seed_raw is None else int(seed_raw)
        random_subset_fraction = cfg.get("random_subset_fraction", 1.0)
        random_subset_samples_raw = cfg.get("random_subset_samples")
        if random_subset_samples_raw is None:
            if not 0.0 < float(random_subset_fraction) <= 1.0:
                raise ValueError("data.decorrelation.random_subset_fraction must be in (0, 1].")
            random_subset_samples = max(1, int(round(len(self.samples) * float(random_subset_fraction))))
        else:
            random_subset_samples = int(random_subset_samples_raw)
        min_samples = int(cfg.get("min_samples", 4))
        random_subset_samples = max(min_samples, min(random_subset_samples, len(self.samples)))
        if random_subset_samples < len(self.samples):
            subset_seed_raw = cfg.get("random_subset_seed")
            subset_seed = seed if subset_seed_raw is None else int(subset_seed_raw)
            subset_rng = np.random.default_rng(subset_seed)
            idx = np.sort(subset_rng.choice(len(self.samples), size=random_subset_samples, replace=False))
            before_subset = len(self.samples)
            self.samples = [self.samples[int(i)] for i in idx]
            print(
                f"Applied Kalman ML random decorrelation pre-subset{split_text}: "
                f"kept {len(self.samples)}/{before_subset} samples "
                f"(random_subset_fraction={float(random_subset_fraction):.6g}, seed={subset_seed})."
            )

        keep_fraction = cfg.get("keep_fraction", 1.0)
        target_samples_raw = cfg.get("target_samples")
        if target_samples_raw is None:
            if not 0.0 < float(keep_fraction) <= 1.0:
                raise ValueError("data.decorrelation.keep_fraction must be in (0, 1].")
            target_samples = max(1, int(round(len(self.samples) * float(keep_fraction))))
        else:
            target_samples = int(target_samples_raw)
        target_samples = max(min_samples, min(target_samples, len(self.samples)))
        if target_samples >= len(self.samples):
            return

        method = str(cfg.get("method", "greedy")).lower()
        if method not in {"greedy", "random"}:
            raise ValueError("data.decorrelation.method must be one of: greedy, random.")
        if method == "random":
            random_seed_raw = cfg.get("random_seed")
            random_seed = seed if random_seed_raw is None else int(random_seed_raw)
            rng = np.random.default_rng(random_seed)
            idx = np.sort(rng.choice(len(self.samples), size=target_samples, replace=False))
            before = len(self.samples)
            self.samples = [self.samples[int(i)] for i in idx]
            print(
                f"Applied Kalman ML random sample selection{split_text}: "
                f"kept {len(self.samples)}/{before} samples "
                f"(keep_fraction={float(keep_fraction):.6g}, seed={random_seed})."
            )
            return

        x, y, velocity = self._sample_decorrelation_arrays()
        n = float(x.shape[0])
        sum_x = x.sum(axis=0)
        sum_y = y.sum(axis=0)
        sum_xx = x.T @ x
        sum_xy = x.T @ y
        sum_yy = y.T @ y
        sample_xx = np.einsum("ni,nj->nij", x, x)
        sample_xy = np.einsum("ni,nj->nij", x, y)
        sample_yy = np.einsum("ni,nj->nij", y, y)

        greedy_candidates = int(cfg.get("greedy_candidates", 64))
        ridge_lambda = float(cfg.get("ridge_lambda", 1.0e-3))
        corr_weight = float(cfg.get("corr_weight", 1.0))
        r2_weight = float(cfg.get("r2_weight", 1.0))
        mean_accel_weight = float(cfg.get("mean_accel_weight", 0.0))
        show_progress = bool(cfg.get("progress", True))
        rng = np.random.default_rng(seed)
        before_score = self._score_decorrelation_stats(
            n,
            sum_x,
            sum_y,
            sum_xx,
            sum_xy,
            sum_yy,
            ridge_lambda=ridge_lambda,
            corr_weight=corr_weight,
            r2_weight=r2_weight,
            mean_accel_weight=mean_accel_weight,
        )
        current_score = before_score
        selected = np.ones(len(self.samples), dtype=bool)
        before_motion = self._decorrelation_motion_summary(y, velocity, selected)
        removals = range(len(self.samples) - target_samples)
        for _ in _progress_iter(removals, desc="Decorrelating Kalman ML samples", enabled=show_progress):
            candidates = np.nonzero(selected)[0]
            if 0 < greedy_candidates < candidates.size:
                candidates = rng.choice(candidates, size=greedy_candidates, replace=False)
            best_idx = None
            best_score = None
            for idx in candidates:
                score = self._score_decorrelation_stats(
                    n - 1.0,
                    sum_x - x[idx],
                    sum_y - y[idx],
                    sum_xx - sample_xx[idx],
                    sum_xy - sample_xy[idx],
                    sum_yy - sample_yy[idx],
                    ridge_lambda=ridge_lambda,
                    corr_weight=corr_weight,
                    r2_weight=r2_weight,
                    mean_accel_weight=mean_accel_weight,
                )
                if best_score is None or score["score"] < best_score["score"]:
                    best_idx = int(idx)
                    best_score = score
            if best_idx is None:
                break
            selected[best_idx] = False
            n -= 1.0
            sum_x -= x[best_idx]
            sum_y -= y[best_idx]
            sum_xx -= sample_xx[best_idx]
            sum_xy -= sample_xy[best_idx]
            sum_yy -= sample_yy[best_idx]
            current_score = best_score
        before = len(self.samples)
        after_motion = self._decorrelation_motion_summary(y, velocity, selected)
        self.samples = [sample for sample, keep in zip(self.samples, selected) if bool(keep)]
        print(
            f"Applied Kalman ML sample decorrelation{split_text}: "
            f"kept {len(self.samples)}/{before} samples "
            f"(feature_mode={cfg.get('feature_mode', 'motion_priors')}, greedy_candidates={greedy_candidates}, "
            f"score={before_score['score']:.6g}->{current_score['score']:.6g}, "
            f"mean_abs_corr={before_score['mean_abs_corr']:.6g}->{current_score['mean_abs_corr']:.6g}, "
            f"mean_r2={before_score['mean_r2']:.6g}->{current_score['mean_r2']:.6g}, "
            f"mean_accel_norm={before_score['mean_accel_norm']:.3g}->{current_score['mean_accel_norm']:.3g}, "
            f"|a| mean/median/p90={before_motion['abs_accel_mean']:.3g}/"
            f"{before_motion['abs_accel_median']:.3g}/{before_motion['abs_accel_p90']:.3g}->"
            f"{after_motion['abs_accel_mean']:.3g}/{after_motion['abs_accel_median']:.3g}/"
            f"{after_motion['abs_accel_p90']:.3g}, "
            f"turning |a_perp| mean/median/p90={before_motion['turning_accel_mean']:.3g}/"
            f"{before_motion['turning_accel_median']:.3g}/{before_motion['turning_accel_p90']:.3g}->"
            f"{after_motion['turning_accel_mean']:.3g}/{after_motion['turning_accel_median']:.3g}/"
            f"{after_motion['turning_accel_p90']:.3g}, "
            f"turning_fraction_mean={before_motion['turning_fraction_mean']:.3g}->"
            f"{after_motion['turning_fraction_mean']:.3g})."
        )

    def _apply_sample_limit(self) -> None:
        if self.max_samples is None or self.max_samples <= 0 or len(self.samples) <= self.max_samples:
            return
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(self.samples))[: self.max_samples]
        self.samples = [self.samples[i] for i in idx]

    def _augment_sample_boxes(self, sample: Dict[str, Any], *, rng: Any) -> tuple[np.ndarray, np.ndarray]:
        past = np.asarray(sample["past_boxes"], dtype=np.float32)
        future = np.asarray(sample["future_boxes"], dtype=np.float32)
        target = str(self.box_augmentation.get("target", "all")).lower()
        if target == "past":
            return _augment_boxes(past, self.box_augmentation, rng=rng), future.copy()
        if target == "future":
            return past.copy(), _augment_boxes(future, self.box_augmentation, rng=rng)
        combined = np.concatenate((past, future), axis=0)
        augmented = _augment_boxes(combined, self.box_augmentation, rng=rng)
        return augmented[: len(past)], augmented[len(past) :]

    def _apply_cache_box_augmentation(self) -> None:
        if not bool(self.box_augmentation.get("enabled", False)) or not bool(
            self.box_augmentation.get("cache", False)
        ):
            return
        rng = np.random.default_rng(self.seed)
        for sample in self.samples:
            past, future = self._augment_sample_boxes(sample, rng=rng)
            sample["past_boxes"] = past
            sample["future_boxes"] = future

    def _cache_key(self) -> str:
        payload = {
            "images_root": str(self.images_root),
            "labels_root": str(self.labels_root),
            "frame_size": self.frame_size,
            "representations": self.representations,
            "image_sizes": self.image_sizes,
            "source_image_sizes": self.source_image_sizes,
            "history_ms": self.history_ms,
            "forecast_ms": self.forecast_ms,
            "folders": self.folders,
            "labels_subdir": self.labels_subdir,
            "tracks_file": self.tracks_file,
            "label_time_unit": self.label_time_unit,
            "track_time_unit": self.track_time_unit,
            "time_align": self.time_align,
            "image_window_ms": self.image_window_ms,
            "image_window_mode": self.image_window_mode,
            "event_image_source": self.event_image_source,
            "events_root": str(self.events_root),
            "temporal_bins": self.temporal_bins,
            "cstr_max_count": self.cstr_max_count,
            "time_surface_tau_ms": self.time_surface_tau_ms,
            "representation_options": self.representation_options,
            "representation_channels": self.representation_channels,
            "verify_render_manifest": self.verify_render_manifest,
            "render_manifest_name": self.render_manifest_name,
            "window_tolerance_ms": self.window_tolerance_ms,
            "label_period_s": self.label_period_s,
            "min_track_duration_ms": self.min_track_duration_ms,
            "max_tracks": self.max_tracks,
            "max_samples": self.max_samples,
            "require_representations": self.require_representations,
            "sample_decorrelation": self.sample_decorrelation,
            "box_augmentation": self.box_augmentation,
            "representation_sequences": self.representation_sequences,
            "seed": self.seed,
            "cache_version": self.CACHE_VERSION,
        }
        if self.anchor_selection is not None:
            payload["anchor_selection"] = {
                folder: sorted(stems) for folder, stems in self.anchor_selection.items()
            }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _cache_path(self) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        retry_file_io(lambda: self.cache_dir.mkdir(parents=True, exist_ok=True),
                      description=f"Creating sample cache directory {self.cache_dir}")
        return self.cache_dir / f"kalman_ml_samples_{self._cache_key()}.pkl"

    def _load_cache(self):
        path = self._cache_path()
        if path is None:
            return None
        def read_samples():
            with path.open("rb") as f:
                return pickle.load(f)
        try:
            return retry_file_io(read_samples, description=f"Reading sample cache {path}")
        except Exception:
            return None

    def _save_cache(self) -> None:
        path = self._cache_path()
        if path is None:
            return
        def write_samples():
            with path.open("wb") as f:
                pickle.dump(self.samples, f)
        try:
            retry_file_io(write_samples, description=f"Writing sample cache {path}")
        except Exception:
            pass

    def __len__(self) -> int:
        return len(self.samples)

    def _input_image(self, rep: str, reference: Any) -> Path | np.ndarray:
        if not isinstance(reference, dict):
            path = Path(reference)
            if path.suffix == '.npy':
                return retry_file_io(lambda: np.load(path, allow_pickle=False),
                                     description=f"Reading input tensor {path}")
            if path.suffix == '.npz':
                def read_archive():
                    with np.load(path, allow_pickle=False) as archive:
                        return archive['tensor'].copy()
                return retry_file_io(read_archive, description=f"Reading input tensor {path}")
            return path
        source = self._indexed_events()
        folder = Path(reference['raw']).parent.parent.name
        end = int(reference['time_us'])
        start = end - max(1, round(self.image_window_ms * 1000))
        info = source.sequence_info[folder]
        tensor = render_event_tensor(
            source.events(folder, start, end), rep,
            width=info['width'], height=info['height'], start_us=start, end_us=end,
            output_size=self.source_image_sizes.get(rep), time_bins=self.temporal_bins,
            cstr_max_count=self.cstr_max_count,
            time_surface_tau_us=None if self.time_surface_tau_ms is None else self.time_surface_tau_ms * 1000,
            options=representation_options_for(rep, self.representation_options),
        )
        return tensor

    def _input_cache_key(self, rep: str, reference: Any, anchor_box: np.ndarray) -> bytes:
        # Selection settings (including max_samples, seed, folders and sequence
        # length) do not affect a particular image and must not partition it.
        cfg = resolve_spatial_cutout_config(self.spatial_cutout, rep)
        if rep not in self._input_cache_signatures:
            settings = {
                "version": IndexedInputCache.VERSION,
                "key_version": 2,
                "rep": rep,
                "image_size": self.image_sizes[rep],
                "source_image_size": self.source_image_sizes[rep],
                "normalization": _event_count_normalization_spec(
                    self.representation_channels[rep], rep=rep, cfg=cfg,
                ),
            }
            if self._is_indexed_rep(rep):
                base = _base_representation_name(rep).lower()
                opts = representation_options_for(rep, self.representation_options)
                # Match the integer window used by _input_image. Global renderer
                # settings only matter for representations that consume them.
                window_us = max(1, round(self.image_window_ms * 1000))
                settings["window_us"] = window_us
                if base in {"xt", "yt", "xt_my", "yt_mx", "xy_p45", "xy_m45", "yt_p45", "yt_m45"}:
                    settings["temporal_bins"] = self.temporal_bins
                if base == "cstr3_fixed":
                    settings["cstr_max_count"] = float(self.cstr_max_count)
                tau_us = window_us / 3 if self.time_surface_tau_ms is None else self.time_surface_tau_ms * 1000
                if base in {"time_surface", "time_surface_linear"}:
                    settings["include_activity"] = opts.get("include_activity", True)
                    if base == "time_surface":
                        settings["tau_us"] = float(opts["tau_ms"] * 1000 if "tau_ms" in opts else tau_us)
                elif base == "multi_channel_time_surface":
                    settings["decay_us"] = ([float(v * 1000) for v in opts["decay_ms"]]
                                            if "decay_ms" in opts else [tau_us / 4, tau_us / 2, tau_us])
                    settings["split_polarity"] = opts.get("split_polarity", False)
                elif base in {"event_stack", "xt_event_stack", "yt_event_stack", "voxel_grid"}:
                    settings.update(bins=opts.get("bins", 3),
                                    split_polarity=opts.get("split_polarity", False),
                                    renderer_normalization=opts.get("normalization", "max"))
                    if base in {"xt_event_stack", "yt_event_stack"}:
                        settings["temporal_bins"] = opts.get("time_bins", self.temporal_bins)
            self._input_cache_signatures[rep] = hashlib.sha256(
                json.dumps(settings, sort_keys=True).encode("utf-8")
            ).digest()
        indexed = self._is_indexed_rep(rep)
        source = reference["raw"] if indexed else str(reference)
        source_key = (indexed, source)
        if source_key not in self._input_cache_sources:
            # Fingerprint once per dataset/worker, avoiding RAW reads and a stat
            # for each cutout. Sources must remain unchanged during a run.
            def fingerprint():
                path = Path(source).resolve(strict=True)
                files = (path, path.with_suffix(".raw.tmp_index")) if indexed else (path,)
                stamps = []
                for file in files:
                    stat = file.stat()
                    stamps.append((str(file), stat.st_size, stat.st_mtime_ns))
                return json.dumps(stamps).encode("utf-8")
            self._input_cache_sources[source_key] = retry_file_io(
                fingerprint, description=f"Checking input cache source {source}",
            )
        key = hashlib.sha256(self._input_cache_signatures[rep])
        key.update(self._input_cache_sources[source_key])
        if indexed:
            key.update(str(int(reference["time_us"])).encode("ascii"))
        geometry = _fixed_spatial_cutout_geometry(
            self.source_image_sizes[rep], rep=rep, anchor_box=anchor_box, cfg=cfg,
        )
        fill = None
        if geometry is None:
            geometry = _spatial_cutout_bounds(
                rep=rep, image_size=self.image_sizes[rep], frame_size=self.frame_size,
                anchor_box=anchor_box, cfg=cfg,
            )
            if geometry == (0, 0, *self.image_sizes[rep]):
                geometry = None  # A full-image mask has no effect.
            if geometry is not None:
                fill = float(cfg.get("fill", cfg.get("fill_value", 0.0)))
            geometry = ("mask", geometry)
        else:
            left, top, width, height = geometry
            source_w, source_h = self.source_image_sizes[rep]
            if left < 0 or top < 0 or left + width > source_w or top + height > source_h:
                fill = float(cfg.get("fill", cfg.get("fill_value", 0.0)))
            geometry = ("crop", geometry)
        # Pixel geometry, rather than floating boxes, also shares identical
        # cutouts across tracks and ignores the unused XT/YT spatial axis.
        key.update(json.dumps((geometry, fill)).encode("ascii"))
        return key.digest()

    def _prepared_input(self, rep: str, reference: Any, anchor_box: np.ndarray) -> torch.Tensor:
        cache = getattr(self, "_input_cache", None)
        key = None
        if cache is not None and self._cache_representation(rep):
            key = self._input_cache_key(rep, reference, anchor_box)
            cached = cache.get(key)
            if cached is not None:
                return cached
            if getattr(self, "_input_cache_complete", False):
                raise RuntimeError(
                    f"Eager input cache miss for {rep}, reference {reference!r}. "
                    "Sources and preprocessing must stay unchanged after precomputation. "
                    "Rebuild the dataset to populate missing cutouts."
                )
        image = _load_image(
            self._input_image(rep, reference), self.image_sizes[rep],
            source_size=self.source_image_sizes[rep], rep=rep, frame_size=self.frame_size,
            anchor_box=anchor_box, spatial_cutout=self.spatial_cutout,
        )
        if image.shape[0] != self.representation_channels[rep]:
            raise ValueError(f'Input {rep} has {image.shape[0]} channels; expected {self.representation_channels[rep]}. '
                             'Check data.representation_options/representation_channels and stored tensor files.')
        if key is not None:
            cache.put(key, image)
        return image

    def __getitem__(self, idx: int) -> KalmanForecastSample:
        sample = self.samples[idx]
        if bool(self.box_augmentation.get("enabled", False)) and bool(
            self.box_augmentation.get("live", False)
        ):
            past_boxes, future_boxes = self._augment_sample_boxes(sample, rng=np.random)
        else:
            past_boxes = np.asarray(sample["past_boxes"], dtype=np.float32)
            future_boxes = np.asarray(sample["future_boxes"], dtype=np.float32)
        inputs = {}
        for rep, path_or_paths in sample["input_paths"].items():
            paths = path_or_paths if isinstance(path_or_paths, list) else [path_or_paths]
            images = [
                self._prepared_input(rep, path, past_boxes[-1])
                for path in paths
            ]
            inputs[rep] = torch.stack(images, dim=0) if isinstance(path_or_paths, list) else images[0]
        folder = sample["folder"]
        frame_key = f"{folder}/{sample['anchor_stem']}" if folder else sample["anchor_stem"]
        return KalmanForecastSample(
            inputs=inputs,
            past_boxes=torch.from_numpy(past_boxes.copy()),
            future_boxes=torch.from_numpy(future_boxes.copy()),
            past_times_s=torch.tensor(sample["past_times_s"], dtype=torch.float32),
            future_times_s=torch.tensor(sample["future_times_s"], dtype=torch.float32),
            frame_key=frame_key,
            frame_time_s=float(sample["anchor_time_s"]),
            track_id=int(sample["track_id"]),
            input_paths=dict(sample["input_paths"]),
        )

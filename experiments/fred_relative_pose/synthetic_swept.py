"""Build causal swept boxes from native 5 kHz labels while retaining sharp RGB."""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch


SWEEP_NS = 33_333_333
TARGET = "vehicle:target"


def sweep_projected_endpoints(boxes: torch.Tensor) -> torch.Tensor:
    """Approximate a predicted sweep by the union of consecutive frame boxes."""
    center, half = boxes[..., :2], .5 * boxes[..., 2:]
    lower, upper = center - half, center + half
    left_top = torch.minimum(lower[..., :-1, :], lower[..., 1:, :])
    right_bottom = torch.maximum(upper[..., :-1, :], upper[..., 1:, :])
    return torch.cat(((left_top + right_bottom) / 2, right_bottom - left_top), dim=-1)


def build_sweeps(path: Path, manifest: dict) -> list[dict]:
    """Union pixel bounds over [label time - SWEEP_NS, label time] for each track."""
    width, height = manifest["camera"]["image_size_px"]
    rows = []
    with (path / manifest["events"]["yolo_labels_path"]).open(encoding="utf-8") as stream:
        source = map(json.loads, stream)
        sample = next(source)
        source_start = sample["timestamp_ns"]
        window = deque()
        for frame in manifest["rgb"]["frames"]:
            end = frame["sensor_timestamp_ns"]
            start = end - SWEEP_NS
            while sample is not None and sample["timestamp_ns"] <= end:
                if sample["timestamp_ns"] >= start:
                    window.append(sample)
                sample = next(source, None)
            while window and window[0]["timestamp_ns"] < start:
                window.popleft()
            if not window or window[-1]["timestamp_ns"] != end:
                raise ValueError(f"Missing dense sample at RGB time {end} in {path}")
            extents, classes = {}, {}
            target_samples = 0
            for row in window:
                for label in row["labels"]:
                    track_id = label["track_id"]
                    x, y, w, h = label["bbox_xywhn"]
                    x0, y0, x1, y1 = x-w/2, y-h/2, x+w/2, y+h/2
                    if track_id in extents:
                        left, top, right, bottom = extents[track_id]
                        x0, y0, x1, y1 = min(x0, left), min(y0, top), max(x1, right), max(y1, bottom)
                    extents[track_id] = x0, y0, x1, y1
                    classes[track_id] = label["class_id"]
                    target_samples += track_id == TARGET
            objects = [{"track_id": track_id, "class_id": classes[track_id],
                        "bbox_swept_xyxy_px": [x0*width, y0*height, x1*width, y1*height],
                        "bbox_swept_xywhn": [(x0+x1)/2, (y0+y1)/2, x1-x0, y1-y0]}
                       for track_id, (x0, y0, x1, y1) in extents.items()]
            left, top, right, bottom = extents.get(TARGET, (0., 0., 1., 1.))
            valid = (start >= source_start and target_samples == len(window)
                     and min(left, top, 1-right, 1-bottom) > 1.e-8)
            rows.append({"frame_index": frame["index"], "reference_timestamp_ns": end,
                         "sweep_target_valid": valid, "sweep_source_samples": len(window), "objects": objects})
    return rows


def swept_target_boxes(path: Path, manifest: dict) -> np.ndarray:
    rgb = manifest["rgb"]
    if rgb.get("swept_annotation_window_ns") == SWEEP_NS:
        with (path / rgb["annotations_path"]).open(encoding="utf-8") as stream:
            rows = list(map(json.loads, stream))
    else:
        rows = build_sweeps(path, manifest)
    np.testing.assert_array_equal([row["reference_timestamp_ns"] for row in rows],
                                  [frame["sensor_timestamp_ns"] for frame in rgb["frames"]])
    return np.asarray([next((obj["bbox_swept_xywhn"] for obj in row["objects"]
                             if row["sweep_target_valid"] and obj["track_id"] == TARGET), [np.nan] * 4) for row in rows])


def publish(path: Path) -> None:
    """Publish the derived annotation sidecar for the simulator's native viewer."""
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rgb = manifest["rgb"]
    if rgb.get("swept_annotation_window_ns") == SWEEP_NS:
        return
    if manifest["capture"]["motion_blur"]:
        raise ValueError("Causal sweep publication expects instantaneous RGB")
    rows = build_sweeps(path, manifest)
    instant_path = rgb["annotations_path"]
    with (path / instant_path).open(encoding="utf-8") as stream:
        instant = list(map(json.loads, stream))
    (path / "rgb/swept_labels").mkdir(exist_ok=True)
    sidecar = "annotations/rgb_swept.jsonl"
    with (path / sidecar).open("w", encoding="utf-8") as stream:
        for row, old, frame in zip(rows, instant, rgb["frames"], strict=True):
            assert row["frame_index"] == old["frame_index"] == frame["index"]
            by_id = {obj["track_id"]: obj for obj in old["objects"]}
            for obj in row["objects"]:
                old_obj = by_id.get(obj["track_id"], {})
                obj.update({key: val for key, val in old_obj.items() if not key.startswith("bbox_swept_")})
                obj.setdefault("class_name", "uav" if obj["class_id"] == 0 else "propeller")
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            frame["instant_label_path"] = frame["label_path"]
            frame["label_path"] = f"swept_labels/{Path(frame['label_path']).name}"
            labels = (f"{obj['class_id']} " + " ".join(f"{v:.8f}" for v in obj["bbox_swept_xywhn"]) + "\n"
                      for obj in row["objects"])
            (path / "rgb" / frame["label_path"]).write_text("".join(labels), encoding="utf-8")
    rgb.update(instant_annotations_path=instant_path, annotations_path=sidecar,
               swept_annotation_window_ns=SWEEP_NS, yolo_box="causal swept box ending at the sharp RGB timestamp")
    pending = manifest_path.with_suffix(".json.pending")
    pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.replace(manifest_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--case", nargs="+")
    args = parser.parse_args()
    specs = json.loads((args.dataset / "suite.json").read_text(encoding="utf-8"))
    cases = args.case or [spec["case"] for spec in specs]
    for case in cases:
        publish(args.dataset / "captures" / case)
        print(f"Swept labels ready for {case}", flush=True)


if __name__ == "__main__":
    main()

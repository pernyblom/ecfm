"""Export an indexed synthetic FRED clip for UAVSim's native dataset viewer."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ecfm.utils.evt3_index import IndexedRawReader


def export_playback(sequence: Path, output: Path) -> int:
    event_dir = sequence / "Event"
    capture = json.loads((event_dir / "capture.json").read_text(encoding="utf-8"))
    width, height = capture["width"], capture["height"]
    with (sequence / "cleaned_tracks.txt").open(newline="", encoding="utf-8") as stream:
        annotations = {}
        for seconds, track_id, *box in csv.reader(stream):
            timestamp = round(float(seconds) * 1_000_000_000)
            x, y, w, h = map(float, box)
            annotations.setdefault(timestamp, []).append({
                "timestamp_ns": timestamp,
                "track_id": track_id,
                "class_name": "uav",
                "bbox_xyxy_px": [x, y, x + w, y + h],
                "bbox_xywhn": [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height],
            })

    reader = IndexedRawReader(event_dir / "events.raw")
    stop_us = int(reader.records["t"].max()) + reader.period_us + 1
    decoded = reader.read_window(0, stop_us)
    if not len(decoded):
        raise ValueError(f"No events found in {sequence}")
    events = np.empty(len(decoded), dtype=[("x", "<u2"), ("y", "<u2"), ("t", "<i8"), ("p", "?")])
    for column, field in enumerate(events.dtype.names):
        events[field] = decoded[:, column]

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "events.npz", events=events, image_size_px=[width, height])
    with (output / "boxes.jsonl").open("w", encoding="utf-8") as stream:
        for timestamp, boxes in sorted(annotations.items()):
            stream.write(json.dumps({"timestamp_ns": timestamp, "objects": boxes}) + "\n")
    manifest = {
        "format": "uavsim-multimodal-sequence-v2",
        "source": str(sequence.resolve()),
        "camera": {"image_size_px": [width, height]},
        "events": {"path": "events.npz", "count": len(events), "timestamp_unit": "us"},
        "annotations": {"path": "boxes.jsonl", "box_semantics": "FRED forecasting labels"},
        "rgb": {"frames": []},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return len(events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="FRED-format clip directory containing Event/")
    parser.add_argument("--output", type=Path, required=True, help="destination for the native playback view")
    args = parser.parse_args()
    count = export_playback(args.sequence, args.output)
    print(f"Exported {count:,} events to {args.output}")


if __name__ == "__main__":
    main()

"""Model label latency on a separate FRED view while keeping RAW times intact."""

import argparse
import json
import os
from pathlib import Path
import shutil


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def shift_sequence(source, destination, delay_us):
    info = json.loads((source / "Event/capture.json").read_text(encoding="utf-8"))
    labels = sorted((source / "Event_YOLO").glob("*.txt"), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    stamps = [int(path.stem.rsplit("_", 1)[-1]) for path in labels]
    start, stop = 0, len(labels)
    if "rendered_segment_s" in info:
        left, right = (round(t * 1_000_000) for t in info["rendered_segment_s"])
        first_anchor = next((i for i, t in enumerate(stamps) if t + delay_us - 100000 >= left), len(stamps))
        last_anchor = max((i for i, t in enumerate(stamps) if t + delay_us <= right), default=-1)
        start = max(start, first_anchor - 12)
        stop = min(stop, last_anchor + 25)
    while start < stop and stamps[start] + delay_us < 0:
        start += 1
    if stop - start < 37:
        return None
    event = destination / "Event"
    yolo = destination / "Event_YOLO"
    event.mkdir(parents=True)
    yolo.mkdir()
    for path, stamp in zip(labels[start:stop], stamps[start:stop]):
        prefix = path.stem.rsplit("_", 1)[0]
        shutil.copy2(path, yolo / f"{prefix}_{stamp + delay_us}.txt")
    rows = []
    for line in (source / "cleaned_tracks.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        timestamp, values = line.split(",", 1)
        tick = round(float(timestamp) * 1_000_000)
        if stamps[start] <= tick <= stamps[stop - 1]:
            rows.append(f"{(tick + delay_us) / 1e6:.6f},{values}\n")
    (destination / "cleaned_tracks.txt").write_text("".join(rows), encoding="utf-8")
    for name in ("events.raw", "events.raw.tmp_index"):
        link_or_copy(source / "Event" / name, event / name)
    info.update(label_delay_us=info.get("label_delay_us", 0) + delay_us, retime_shift_us=delay_us,
                retimed_label_frames=stop - start, label_source=str(source))
    (event / "capture.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return stop - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delay-ms", type=float, default=40.)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    args = parser.parse_args()
    base, output = args.base.resolve(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}")
    split_dir = output / "dataset_splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split, limit in (("train", args.train_limit), ("val", args.val_limit)):
        file = base / "dataset_splits" / f"{split}.txt"
        candidates = [line.strip().rstrip("/") for line in file.read_text(encoding="utf-8").splitlines()]
        completed = [i for i in candidates if (base / i / "Event/capture.json").is_file()][:limit]
        retained = []
        for folder in completed:
            length = shift_sequence(base / folder, output / folder, round(args.delay_ms * 1000))
            if length is not None:
                retained.append(folder)
        (split_dir / file.name).write_text("".join(f"{folder}/\n" for folder in retained), encoding="utf-8")
        print(f"{split} retained {len(retained)} of {len(completed)} captured scenarios.")
    manifest = {"labels_delay_ms": args.delay_ms, "source": str(base), "unchanged_events": True}
    (output / "retiming.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Cache aligned native-resolution events once for all representations."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import shutil
import time

import numpy as np
import yaml

OUT = Path("outputs/kalman_focus")
BASE = Path(__file__).parents[1] / "configs/base.yaml"
DURATION = 100_000
SIZE = 64
FIELDS = ("past_boxes", "past_times_s", "future_times_s", "future_boxes")


def config(root, out):
    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    cfg["data"].update(
        labels_root=str(root), cache_dir=str(out / "samples"), representations=["event_stack"],
        event_image_source="indexed", label_period_s=1/30, image_window_ms=DURATION/1000,
        split_files={s: str(root / f"dataset_splits/canonical/{s}_split.txt") for s in ("train", "test")},
        max_samples_train=24000, max_samples_train_eval=4000,
        image_sizes={"event_stack": [1280, 720], "time_surface": [1280, 720]},
    )
    return cfg


def crop(events, box, end):
    left, top = np.rint(box[:2].astype(float) * [1280, 720] - SIZE/2).astype(int)
    x, y, t, _ = events.T
    chosen = events[(x >= left) & (x < left+SIZE) & (y >= top) & (y < top+SIZE)
                    & (t >= end-DURATION) & (t < end)].copy()
    chosen[:, :3] -= [left, top, end-DURATION]
    return chosen.astype(np.int32)


def extract(path, rows):
    from ecfm.utils.evt3_index import IndexedRawReader
    if path.exists():
        return path.stem, len(rows)
    refs = [row["input_paths"]["event_stack"] for row in rows]
    reader = IndexedRawReader(refs[0]["raw"])
    ends = np.array([ref["time_us"] for ref in refs])
    events = []
    first = 0
    while first < len(rows):
        stop = np.searchsorted(ends, ends[first] + 350000)
        data = reader.read_window(int(ends[first])-DURATION, int(ends[stop-1]))
        for i in range(first, stop):
            lo, hi = np.searchsorted(data[:, 2], [ends[i]-DURATION, ends[i]])
            events.append(crop(data[lo:hi], rows[i]["past_boxes"][-1], int(ends[i])))
        first = stop
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, events=np.concatenate(events), offsets=np.cumsum([0]+list(map(len, events))),
             ends=ends, track=[row["track_id"] for row in rows],
             **{k: np.stack([r[k] for r in rows]) for k in FIELDS})
    tmp.replace(path)
    return path.stem, len(rows)


def test_view(root, out, data):
    """Rebuild the synthetic study's test view using only FRED and tracked code.

    The forecasting sampler uses the label filenames as its frame clock and
    reads boxes from cleaned_tracks.txt. It never needs the YOLO file contents.
    """
    from experiments.fred_relative_pose.coordinate_tracks import coordinate_tracks
    from ..train import read_split_file
    dest = out/"test_clock"
    settings = data | dict(coordinate_track_cache=str(out/"tracks"), coordinate_track_method="cleaned_script")
    for folder in read_split_file(Path(data["split_files"]["test"])):
        src = root/folder
        labels = dest/folder/"Event_YOLO"
        labels.mkdir(parents=True, exist_ok=True)
        tracks = src/"cleaned_tracks.txt"
        if not tracks.exists():
            tracks = coordinate_tracks(settings, folder)
        if tracks is None:
            raise FileNotFoundError(f"No tracks or coordinates for {folder}")
        shutil.copyfile(tracks, labels.parent/"cleaned_tracks.txt")
        clock = ((src/"Event_YOLO").glob("*.txt") if (src/"Event_YOLO").is_dir()
                 else (src/"Event/Frames").glob("*.png"))
        for path in clock:
            (labels/(path.stem+".txt")).touch()
    return dest


def main():
    from ..train import _build_dataset, _split_train_eval_folders
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/datasets/FRED"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--splits", nargs="+", default=["train", "train_eval", "test"])
    parser.add_argument("--test-labels", type=Path, help="Optional complete canonical-test label view")
    parser.add_argument("--build-test-labels", action="store_true", help="Build a complete test clock from FRED")
    parser.add_argument("--supplement", action="store_true", help="Only test folders missing cleaned tracks")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cfg = config(args.root, args.out)
    if "train" in args.splits:
        (args.out/"config.yaml").write_text(yaml.safe_dump(cfg))
    train, val = _split_train_eval_folders(cfg)
    used = set()
    started = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for split, folders in (("train", train), ("train_eval", val), ("test", None)):
            if split not in args.splits:
                continue
            if split == "test" and args.build_test_labels:
                args.test_labels = test_view(args.root, args.out, cfg["data"])
            if split == "test" and args.test_labels:
                cfg["data"].update(labels_root=str(args.test_labels), events_root=str(args.root))
                if args.supplement:
                    from ..train import read_split_file
                    folders = [name for name in read_split_file(Path(cfg["data"]["split_files"]["test"]))
                               if not (args.root/name/"cleaned_tracks.txt").exists()]
            dest = args.out / split
            dest.mkdir(exist_ok=True)
            ds = _build_dataset(cfg, split, folders_override=folders)
            groups = {}
            for row in ds.samples:
                groups.setdefault(row["folder"], []).append(row)
            assert used.isdisjoint(groups)
            used.update(groups)
            print(split, len(ds), len(groups), flush=True)
            jobs = [pool.submit(extract, dest/f"{folder}.npz",
                                sorted(rows, key=lambda x: x["input_paths"]["event_stack"]["time_us"]))
                    for folder, rows in sorted(groups.items(), key=lambda item: -len(item[1]))]
            for i, job in enumerate(as_completed(jobs), 1):
                print(split, i, job.result(), round(time.monotonic()-started), flush=True)


if __name__ == "__main__":
    main()

"""Train-domain control drawn exclusively from the V15 training partition."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import yaml

from ecfm.utils.evt3_index import IndexedRawReader
from .prepare import OUT, DURATION, crop, config


def batch(path, root, names):
    if path.exists():
        return path.stem
    events, track, ends, past, future, before, after = [], [], [], [], [], [], []
    for name in names:
        rows = np.loadtxt(root/name/"cleaned_tracks.txt", delimiter=",")
        assert rows.shape == (42, 6)
        clock = rows[:, 0]
        np.testing.assert_allclose(clock, np.arange(42)/30+.04, atol=1e-6)
        boxes = rows[:, 2:].copy()
        boxes[:, :2] += boxes[:, 2:]/2
        boxes = (boxes/[1280, 720, 1280, 720]).astype(np.float32)
        ts = np.rint(clock*1e6).astype(int)
        reader = IndexedRawReader(root/name/"Event/events.raw")
        raw = reader.read_window(int(ts[12])-DURATION, int(ts[16]))
        for i in range(12, 17):
            t = int(ts[i])
            lo, hi = np.searchsorted(raw[:, 2], [t-DURATION, t])
            events.append(crop(raw[lo:hi], boxes[i], t))
            track.append(int(name))
            ends.append(t)
            past.append(boxes[i-11:i+1])
            future.append(boxes[i+1:i+25])
            before.append(clock[i-11:i+1])
            after.append(clock[i+1:i+25])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, events=np.concatenate(events), offsets=np.cumsum([0]+list(map(len, events))),
             ends=ends, track=track, past_boxes=past, future_boxes=future,
             past_times_s=np.array(before, np.float32), future_times_s=np.array(after, np.float32))
    tmp.replace(path)
    return path.stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("outputs/fred_synthetic_forecasting/synthetic_v15_scale_calibrated"))
    parser.add_argument("--out", type=Path, default=OUT/"synthetic")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    names = [name.strip("/") for name in (args.root/"dataset_splits/train.txt").read_text().splitlines()]
    assert len(set(names)) == len(names) == 2400
    assert set(names).isdisjoint(name.strip("/") for name in
                                 (args.root/"dataset_splits/val.txt").read_text().splitlines())
    np.random.default_rng(1287).shuffle(names)
    cfg = config(args.root, args.out)
    cfg["data"].update(max_samples_train=10400, max_samples_train_eval=1600, split_files={})
    with ProcessPoolExecutor(args.workers) as pool:
        for split, scenes in (("train", names[:2080]), ("train_eval", names[2080:])):
            dest = args.out/split
            dest.mkdir(exist_ok=True)
            file = args.out/(split+".txt")
            file.write_text("".join(name+"/\n" for name in scenes))
            cfg["data"]["split_files"][split] = str(file)
            jobs = [pool.submit(batch, dest/f"{i//32}.npz", args.root, scenes[i:i+32])
                    for i in range(0, len(scenes), 32)]
            for j, job in enumerate(as_completed(jobs), 1):
                print(split, j, job.result(), flush=True)
    (args.out/"config.yaml").write_text(yaml.safe_dump(cfg))


if __name__ == "__main__":
    main()

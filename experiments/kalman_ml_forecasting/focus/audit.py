"""Audit recording splits, timestamps, cached crops and rendered tensors."""
import argparse
from pathlib import Path
import numpy as np
import yaml

from ecfm.utils.evt3_index import IndexedRawReader
from .formats import source_paths, BASES, encode
from .prepare import OUT, DURATION, SIZE, crop
from .summarize import REPORT, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    args.report.mkdir(exist_ok=True, parents=True)
    data = yaml.safe_load((args.out/"config.yaml").read_text())["data"]
    root = Path(data["labels_root"])
    used, rows = set(), []
    for split, expected, groups in [("train", 24000, 89), ("train_eval", 4000, 19), ("test", 101937, 47)]:
        paths = source_paths(args.out, split)
        assert len(paths) == groups and used.isdisjoint([p.stem for p in paths])
        used.update(p.stem for p in paths)
        total = 0
        for path in paths:
            reader = IndexedRawReader(root/path.stem/"Event/events.raw")
            with np.load(path) as a:
                ends = a["ends"]
                n = len(ends)
                total += n
                assert a["past_boxes"].shape == (n, 12, 4)
                assert a["future_boxes"].shape == (n, 24, 4)
                assert np.all(np.diff(ends) >= 0)
                assert np.allclose(a["past_times_s"][:, -1], ends/1e6, atol=1e-4, rtol=0)
                assert (a["future_times_s"][:, 0] > a["past_times_s"][:, -1]).all()
                events, offsets = a["events"], a["offsets"]
                assert offsets[-1] == len(events)
                assert ((events[:, :2] >= 0) & (events[:, :2] < SIZE)).all()
                assert ((events[:, 2] >= 0) & (events[:, 2] < DURATION)).all()
                i = n//2
                t = int(ends[i])
                raw = reader.read_window(t-DURATION, t)
                actual = events[offsets[i]:offsets[i+1]]
                np.testing.assert_array_equal(crop(raw, a["past_boxes"][i, -1], t), actual)
                for rep in BASES:
                    x = np.load(args.out/"images"/split/f"{path.stem}_{rep}.npy", mmap_mode="r")
                    assert x.shape == (n, 3, SIZE, SIZE)
                    np.testing.assert_array_equal(x[i], encode(actual, rep).astype(np.float16))
                rows.append(dict(split=split, folder=path.stem, windows=n, tracks=len(np.unique(a["track"])),
                                 empty=int((np.diff(offsets) == 0).sum()), median_events=np.median(np.diff(offsets)),
                                 checked_us=t, checked_events=len(actual)))
                del events
            print(split, path.stem, total, flush=True)
        assert total == expected
    write(args.report/"cohorts.csv", rows)


if __name__ == "__main__":
    main()

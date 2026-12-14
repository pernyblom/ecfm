"""Repeat RPM comparisons on matched scenes with changed sampling or OFF response."""
import argparse
from pathlib import Path
import numpy as np
import torch

from .prepare import OUT
from .rpm import inputs, win
from .formats import FORMATS, source_paths
from .summarize import Bootstrap, REPORT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    args.report.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    names = [p.name for p in source_paths(args.out, "fast")]
    assert len(names) == 96
    bs = Bootstrap(names)
    ref = {}
    for sensor in ("replay", "fast", "instant", "instant_fast"):
        rows = [inputs(args.out/sensor/name) for name in names]
        for task, high, low in [("common", "fast", "slow"), ("side", "right", "left")]:
            for name in (*FORMATS, "unscaled", "spectral"):
                order = win(np.array([r[high+"_"+name]-r[low+"_"+name] for r in rows]))
                key = name+"_"+task
                bs.add(sensor, key, order)
                if sensor == "replay":
                    ref[key] = order
                else:
                    bs.add(sensor+"-replay", key, order-ref[key])
                if sensor == "fast":
                    ref["high_"+key] = order
                if sensor == "instant":
                    ref["instant_"+key] = order
                if sensor == "instant_fast":
                    bs.add("instant_fast-fast", key, order-ref["high_"+key])
                    bs.add("instant_fast-instant", key, order-ref["instant_"+key])
    bs.save(args.report/"sensor.csv")


if __name__ == "__main__":
    main()

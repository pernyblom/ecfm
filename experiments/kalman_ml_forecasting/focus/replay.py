"""Run with the UAVSim interpreter. Change only the target's appearance or rotation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fred_synthetic_forecasting"))
from capture import render
from prepare import OUT, DURATION, SIZE, crop

SCENES = Path("outputs/fred_synthetic_forecasting/synthetic_v15_scale_calibrated")
ANCHOR = 14


def replay(root, folder, dest, hz, off_us, rates_only):
    from panda3d.core import Point2
    path = root / "scenarios" / f"{folder}.yaml"
    save = dest / f"{folder}.npz"
    if save.exists():
        return folder
    scenario = yaml.safe_load(path.read_text())
    target = Path(scenario["vehicles"][-1]["vehicle_spec"]).stem
    track = np.loadtxt(root/folder/"cleaned_tracks.txt", delimiter=",")
    boxes = track[:, 2:].copy()
    boxes[:, :2] += boxes[:, 2:] / 2
    boxes /= [1280, 720, 1280, 720]
    boxes = boxes.astype(np.float32)
    box = boxes[ANCHOR]
    times = track[:, 0]
    end = round(times[ANCHOR]*1e6)
    segment = ((end-DURATION-60000)/1e6, end/1e6)
    origin = np.rint(box[:2].astype(float)*[1280, 720]-SIZE/2).astype(int)
    roi = tuple(map(int, np.r_[np.maximum(0, origin-2), np.minimum([1280, 720], origin+SIZE+2)]))
    rows = []
    def record(t, props, camera, lens, rates):
        projected = []
        for prop in props:
            point = Point2()
            lens.project(prop.getPos(camera), point)
            projected.append([(1+point.x)*640, (1-point.y)*360])
        rows.append((round(t*1e6)-(end-DURATION), np.asarray(projected)-origin,
                     np.abs(rates)*60/(2*np.pi)))

    def scene(**kwargs):
        events, _ = render(path, .38, 2.1, hz, 0., True, "calibrated",
                           segment=segment, roi=roi, keep_pixel_bursts=True, fit_target_box=True,
                           motion_attitude=True, target_scale_xy=(.66, .53), contrast_spread=.6,
                           off_response_us=off_us, on_contrast_scale=1.12, size_contrast_slope=.85,
                           **kwargs)
        return crop(events[:, [0, 1, 3, 2]], box, end)

    full = scene(pose_sink=record)
    ticks, hubs, rpm = map(np.array, zip(*rows))
    # Assign the two leftmost hubs at mid-window once; follow their identities.
    mid = np.argmin(abs(ticks-DURATION/2))
    side = np.ones(4)
    side[np.argsort(hubs[mid, :, 0])[:2]] = -1
    data = dict(full=full, hubs=hubs, ticks=ticks, rpm=rpm, side=side, target=target,
                past_boxes=boxes[ANCHOR-11:ANCHOR+1], future_boxes=boxes[ANCHOR+1:ANCHOR+25],
                past_times_s=times[ANCHOR-11:ANCHOR+1].astype(np.float32),
                future_times_s=times[ANCHOR+1:ANCHOR+25].astype(np.float32))
    if not rates_only:
        data.update(body=scene(hide_propellers=True), blades=scene(hide_body=True),
                    empty=scene(hide_propellers=True, hide_body=True),
                    phase=scene(rotor_control={"phase": .73}), fixed=scene(rotor_control={"fixed": 1.}))
    for key, factor in dict(slow=.8, fast=1.2, left=1-.2*side, right=1+.2*side).items():
        data[key] = scene(rotor_control={"fixed": factor})
    tmp = save.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(save)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SCENES)
    parser.add_argument("--dest", type=Path, default=OUT/"replay")
    parser.add_argument("--hz", type=int, default=4800)
    parser.add_argument("--off-us", type=float, default=180.)
    parser.add_argument("--rates-only", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (args.hz != 4800 or args.off_us != 180. or args.rates_only) and args.dest == OUT/"replay":
        parser.error("Use a separate --dest for sensor controls")
    args.dest.mkdir(parents=True, exist_ok=True)
    names = (args.root/"dataset_splits/val.txt").read_text().strip().splitlines()
    start = time.monotonic()
    names = [name.strip("/") for name in names[args.start:][:args.limit]]
    todo = [name for name in names if not (args.dest/f"{name}.npz").exists()]
    # Recycle graphics contexts periodically to bound driver memory.
    chunk = 6 * args.workers
    done = len(names)-len(todo)
    for offset in range(0, len(todo), chunk):
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(replay, args.root, name, args.dest, args.hz, args.off_us, args.rates_only)
                    for name in todo[offset:offset+chunk]]
            for job in as_completed(jobs):
                done += 1
                print(done, job.result(), round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    main()

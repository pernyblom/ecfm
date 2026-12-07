"""Re-render the target region at a higher source rate and retain background events."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import yaml

from uavsim.synthetic_dataset.evt3 import write_evt3

from capture import combine_region, completed, publish_event_directory, render, target_region

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ecfm.utils.evt3_index import IndexedRawReader


def refine_job(base, output, folder, rate, recovery_us, off_response_us, keep_pixel_bursts=False,
               fit_target_box=False):
    destination = output / folder
    if completed(destination):
        return folder, None
    start = time.monotonic()
    source = base / folder
    path = base / "scenarios" / f"{folder}.yaml"
    scenario = yaml.safe_load(path.read_text(encoding="utf-8"))
    size = scenario["vehicles"][0]["gimbal"]["image_size"]
    roi = tuple(map(int, target_region(scenario["forecasting_replay"], size)))
    metadata = json.loads((source / "Event/capture.json").read_text(encoding="utf-8"))
    profile = metadata.get("density_profile", "standard")
    fast, info = render(
        path, metadata["camera_motion_scale"], metadata["contrast_scale"], rate,
        metadata["event_camera"]["temporal_noise_rate_hz"], metadata["fred_density"],
        profile, metadata.get("banking", False), recovery_us=recovery_us, off_response_us=off_response_us,
        roi=roi, keep_pixel_bursts=keep_pixel_bursts, fit_target_box=fit_target_box,
    )
    end = round(info["duration_s"] * 1_000_000)
    old = IndexedRawReader(source / "Event/events.raw").read_window(0, end + 1)
    events, outside_count = combine_region(old[:, [0, 1, 3, 2]], fast, roi)
    # Give the refinement the same filename and time references as the label source.
    destination.mkdir(exist_ok=True)
    shutil.copytree(source / "Event_YOLO", destination / "Event_YOLO", dirs_exist_ok=True)
    shutil.copy2(source / "cleaned_tracks.txt", destination)
    info.update(events=len(events), region_events=len(fast), background_events=outside_count,
                source_event_file=str(source / "Event/events.raw"),
                positive_fraction=float(events[:, 2].mean()) if len(events) else None)
    with tempfile.TemporaryDirectory(prefix="refine_", dir=destination) as temp:
        staged = Path(temp) / "Event"
        staged.mkdir()
        write_evt3(staged / "events.raw", events, *size, end)
        (staged / "capture.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        publish_event_directory(staged, destination)
    return folder, (len(events), len(fast), time.monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Original rendered forecasting dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--val", type=int, default=150)
    parser.add_argument("--source-rate", type=int, default=1200)
    parser.add_argument("--recovery-us", type=int, default=100)
    parser.add_argument("--off-response-us", type=float, default=1000.)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--keep-pixel-bursts", action="store_true",
                        help="Apply density calibration to whole pixels to preserve their event intervals")
    parser.add_argument("--fit-target-box", action="store_true",
                        help="Set target scale by its limiting axis and the sampled visible box")
    args = parser.parse_args()
    base, output = args.base.resolve(), args.output.resolve()
    if base == output:
        parser.error("Use a separate output directory for refined streams.")
    if min(args.train, args.val, args.workers) < 1:
        parser.error("Training count, validation count and worker count must be positive.")
    if args.source_rate < 30 or args.recovery_us < 0 or args.off_response_us < 0:
        parser.error("Use a source rate of at least 30 Hz and nonnegative sensor times.")
    options = vars(args) | {"base": str(base), "output": str(output)}
    split_dir = output / "dataset_splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest = output / "refinement.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        existing.setdefault("keep_pixel_bursts", False)
        existing.setdefault("fit_target_box", False)
        if options != existing:
            parser.error("Existing refinement settings differ from this invocation.")
    manifest.write_text(json.dumps(options, indent=2) + "\n", encoding="utf-8")
    folders = []
    total = 0
    for split, limit in (("val", args.val), ("train", args.train)):
        file = base / "dataset_splits" / f"{split}.txt"
        candidates = [line.strip().rstrip("/") for line in file.read_text(encoding="utf-8").splitlines()]
        selected = [name for name in candidates if completed(base / name)][:limit]
        if len(selected) != limit:
            parser.error(f"Found only {len(selected)} complete recordings for {split}")
        (split_dir / file.name).write_text("".join(f"{name}/\n" for name in selected), encoding="utf-8")
        total += len(selected)
        folders.extend(name for name in selected if not completed(output / name))
    finished = total - len(folders)
    print(f"Refining {len(folders)} sequences, {finished}/{total} already complete", flush=True)
    failures = []
    batch = args.workers * 10
    for start in range(0, len(folders), batch):
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(refine_job, base, output, folder, args.source_rate,
                                       args.recovery_us, args.off_response_us, args.keep_pixel_bursts,
                                       args.fit_target_box): folder
                       for folder in folders[start:start + batch]}
            for future in as_completed(futures):
                try:
                    folder, result = future.result()
                except Exception as error:
                    failures.append(futures[future])
                    print(f"{futures[future]} failed: {error}", flush=True)
                    continue
                finished += 1
                if result:
                    count, fast, seconds = result
                    print(f"{finished}/{total} {folder} {count:,} events "
                          f"({fast:,} high-rate) in {seconds:.1f}s",
                          flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} refinements failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()

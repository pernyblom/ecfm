"""Extend the three historical ensemble members with a nested cohort of replay clips."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import yaml

from .airframes import FRED_AIRFRAMES
from .background_activity import build_sequence
from .generate import AIRFRAMES
from .mix_capture import EVENT_FILES, resolved_scenario, split_names
from .retime_labels import link_or_copy
from .sampling import select_anchors


MEMBERS = {
    "resnet": ("synthetic_v15_peripheral_warm", "config.yaml", 40000),
    "spatial": ("synthetic_v8_positions", "physical.yaml", 0),
    "compact": ("synthetic_v10_events_compact", "config.yaml", 40000),
}
BUDGETS = (12000, 24000, 36000)
PROXY = dict(zip(AIRFRAMES, FRED_AIRFRAMES, strict=True))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_split(path, folders):
    path.write_text("".join(f"{folder}/\n" for folder in folders), encoding="utf-8")


def link_once(source, destination):
    if not destination.exists():
        link_or_copy(source, destination)


def reuse_recording(source, destination):
    for subdir in ("Event", "Event_YOLO"):
        (destination / subdir).mkdir(parents=True, exist_ok=True)
    for label in (source / "Event_YOLO").glob("*.txt"):
        link_once(label, destination / "Event_YOLO" / label.name)
    for name in EVENT_FILES:
        link_once(source / "Event" / name, destination / "Event" / name)
    link_once(source / "cleaned_tracks.txt", destination / "cleaned_tracks.txt")


def capture_dataset(output, member):
    return output / "datasets" / ("resnet_base" if member == "resnet" else member)


def training_dataset(output, member):
    return output / "datasets" / member


def added_folders(replay):
    # The generator uses the archived replay seed and keeps its donor split.
    # Skip its first 2,400 draws, which mostly recur in the archived datasets.
    folders = split_names(replay, "train")
    if len(folders) != 7200:
        raise ValueError(f"Expected a 7,200-clip replay, found {len(folders)}.")
    return folders[2400:]


def prepare_scenarios(root, output, replay, member):
    run, config, delay = MEMBERS[member]
    historical = yaml.safe_load((root / run / config).read_text(encoding="utf-8"))["data"]
    reference = Path(historical["labels_root"])
    folders = added_folders(replay)
    capture = capture_dataset(output, member)
    dataset = training_dataset(output, member)
    for path in (capture, dataset):
        (path / "scenarios").mkdir(parents=True, exist_ok=True)
        (path / "dataset_splits").mkdir(exist_ok=True)
        for split in ("train", "val"):
            name = f"{split}_motion_sources.txt"
            orig = reference / "dataset_splits" / name
            donor = replay / "dataset_splits" / name
            if orig.read_bytes() != donor.read_bytes():
                raise ValueError(f"The continuation changed the {split} donor partition.")
            link_once(donor, path / "dataset_splits" / name)
    proxy_specs = root / "synthetic_v15_scale_calibrated" / "airframes"
    for folder in folders:
        source = replay / folder
        destination = capture / folder
        (destination / "Event_YOLO").mkdir(parents=True, exist_ok=True)
        scenario = resolved_scenario(replay / "scenarios" / f"{folder}.yaml")
        spec = scenario["forecasting_replay"]
        spec["label_delay_us"] = delay
        if member == "resnet":
            target = scenario["vehicles"][-1]
            proxy = PROXY[Path(target["vehicle_spec"]).stem]
            new_span = FRED_AIRFRAMES[proxy].span
            target["initial"]["position_ned_m"][0] *= new_span / spec["nominal_span_m"]
            target["vehicle_spec"] = (proxy_specs / f"{proxy}.yaml").as_posix()
            spec["nominal_span_m"] = new_span
        (capture / "scenarios" / f"{folder}.yaml").write_text(
            yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8",
        )
        for label in (source / "Event_YOLO").glob("*.txt"):
            prefix, tick = label.stem.rsplit("_", 1)
            link_once(label, destination / "Event_YOLO" / f"{prefix}_{int(tick) + delay}.txt")
        track = source / "cleaned_tracks.txt"
        if not delay:
            link_once(track, destination / track.name)
        else:
            track_rows = (line.split(",", 1) for line in track.read_text(encoding="utf-8").splitlines())
            (destination / track.name).write_text(
                "".join(f"{float(t) + delay / 1e6:.6f},{values}\n" for t, values in track_rows), encoding="utf-8",
            )
    write_split(capture / "dataset_splits/train.txt", folders)
    if dataset != capture:
        write_split(dataset / "dataset_splits/train.txt", folders)
    print(f"Prepared {len(folders):,} new {member} scenarios.", flush=True)


def complete_peripheral(root, output, replay, budget, workers):
    source = capture_dataset(output, "resnet")
    target = training_dataset(output, "resnet")
    reference = root / "synthetic_v15_peripheral" / "background_activity.json"
    options = json.loads(reference.read_text(encoding="utf-8"))
    simulator = Path(json.loads((replay / "generation.json").read_text(encoding="utf-8"))["simulator"])
    folders = added_folders(replay)[:(budget - BUDGETS[0]) // 5]
    ready = [folder for folder in folders if (target / folder / "Event" / "capture.json").is_file()]
    pending = sorted(set(folders) - set(ready))
    if any((target / folder).exists() for folder in pending):
        raise ValueError("An unfinished peripheral export needs inspection before resuming.")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        tasks = [executor.submit(build_sequence, source, target, folder, simulator, options["seed"],
                                 options["peak_quantiles"], None) for folder in pending]
        for i, task in enumerate(tasks, 1):
            task.result()
            if i % 200 == 0 or i == len(tasks):
                print(f"Peripheral captures {i}/{len(tasks)}", flush=True)
    write_json(target / "background_activity.json", {
        "base": str(source), "reference": str(reference), "seed": options["seed"],
        "peak_quantiles": options["peak_quantiles"], "completed_training_clips": len(folders),
    })


def anchor_manifest(cfg, output, replay, member, budget):
    from experiments.kalman_ml_forecasting.train import _build_dataset

    archive = Path(cfg["data"]["labels_root"])
    manifest = defaultdict(list)
    old = _build_dataset(cfg, "train")
    for row in old.samples:
        manifest[row["folder"]].append(row["anchor_stem"])
    if len(old) != BUDGETS[0] or len(manifest) != 2400:
        raise ValueError(f"The archived {member} cohort has {len(old)} windows from {len(manifest)} clips.")
    if budget == BUDGETS[0]:
        return manifest
    target = training_dataset(output, member)
    # Select once from all 4,800 new clips, then take nested prefixes. Sorting
    # offsets within each clip keeps the original adjacent-window density.
    folders = added_folders(replay)
    offsets = select_anchors(folders, 5 * len(folders), "dense", 62109)
    delay = MEMBERS[member][2]
    for folder in folders[:(budget - BUDGETS[0]) // 5]:
        if any(not (target / folder / "Event" / f).is_file() for f in EVENT_FILES):
            raise FileNotFoundError(f"The capture for {member} {folder} is incomplete.")
        manifest[folder] = [f"Video_{folder}_frame_{round(frame * 1_000_000 / 30) + delay}"
                            for frame in offsets[folder]]
    for folder in split_names(archive, "train") + split_names(archive, "val"):
        reuse_recording(archive / folder, target / folder)
    return manifest


def prepare_runs(root, output, replay, member, budget, seeds):
    name, file, _ = MEMBERS[member]
    previous = root / name
    cfg = yaml.safe_load((previous / file).read_text(encoding="utf-8"))
    manifest = anchor_manifest(cfg, output, replay, member, budget)
    cohort = output / "cohorts" / f"{member}_{budget}"
    cohort.mkdir(parents=True, exist_ok=True)
    train_file = cohort / "train.txt"
    anchor_file = cohort / "anchors.json"
    write_split(train_file, sorted(manifest))
    write_json(anchor_file, dict(manifest))
    data = cfg["data"]
    if budget > BUDGETS[0]:
        dataset = str(training_dataset(output, member))
        data.update(labels_root=dataset, events_root=dataset)
    data.update(train_anchor_file=str(anchor_file), max_samples_train=budget)
    data["split_files"]["train"] = str(train_file)
    for seed in seeds:
        run = output / "runs" / f"{member}_{budget}_s{seed}"
        run.mkdir(parents=True, exist_ok=True)
        data["instance_cache"]["mode"] = "eager" if seed == seeds[0] and budget > BUDGETS[0] else "lazy"
        data["instance_cache"]["precompute"] = {"num_workers": 6 if budget == 36000 else 3, "log_every": 100}
        save_every = {12000: 0, 24000: 1, 36000: cfg["train"]["epochs"]}[budget]
        cfg["train"].update(seed=seed, checkpoint_dir=str(run), log_file=str(run / "train.log"),
                            metrics_jsonl=str(run / "metrics.jsonl"), resume_checkpoint=str(previous / "initial.pt"),
                            checkpoint_every=save_every)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"{member} {budget:,} windows, {len(manifest):,} clips, seeds {seeds}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scenarios", "peripheral", "runs"))
    parser.add_argument("--member", choices=MEMBERS, required=True)
    parser.add_argument("--root", type=Path, default=Path("outputs/fred_synthetic_forecasting"))
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=BUDGETS[-1])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=(123, 321, 725))
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "ensemble_scaling"
    replay = output / "stock_replay"
    if args.stage == "scenarios":
        prepare_scenarios(root, output, replay, args.member)
    elif args.stage == "peripheral":
        if args.member != "resnet":
            parser.error("The peripheral export only applies to the ResNet member.")
        complete_peripheral(root, output, replay, args.budget, args.workers)
    else:
        prepare_runs(root, output, replay, args.member, args.budget, args.seeds)


if __name__ == "__main__":
    main()

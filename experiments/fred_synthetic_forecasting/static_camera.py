"""Replay a matched ensemble cohort with a fixed camera and save native playback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

import yaml

from .background_activity import build_sequence
from .ensemble_scaling import BUDGETS, MEMBERS, link_once, reuse_recording, write_json, write_split
from .export_playback import export_playback
from .mix_capture import EVENT_FILES, resolved_scenario


CAPTURE_OPTIONS = {
    "resnet": [
        "--density-profile", "calibrated", "--motion-attitude", "--off-response-us", "180",
        "--region-source-rate", "2200", "--target-scale-xy", ".66", ".53", "--contrast-spread", ".6",
        "--temporal-noise", ".08", "--on-contrast-scale", "1.12", "--size-contrast-slope", ".85",
    ],
    "spatial": ["--density-profile", "broad", "--banking", "--off-response-us", "1000",
                "--region-source-rate", "1200"],
    "compact": ["--density-profile", "calibrated", "--banking", "--off-response-us", "1000",
                "--region-source-rate", "1500", "--target-scale-xy", ".75", ".62"],
}


def load_config(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_config(path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def capture_root(output, member):
    return output / "datasets" / ("resnet_base" if member == "resnet" else member)


def training_root(output, member):
    return output / "datasets" / member


def run_dir(output, arm, member, budget, seed):
    return output / "runs" / f"{arm}_{member}_{budget}_s{seed}"


def split_ids(path):
    return [line.strip().rstrip("/") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def reuse_fixed_capture(previous, output, member, folder):
    source = training_root(previous, member) / folder
    metadata = source / "Event" / "capture.json"
    if not metadata.is_file():
        return False
    if json.loads(metadata.read_text(encoding="utf-8"))["camera_motion_scale"] != 0:
        raise ValueError(f"{source} was rendered with camera motion.")

    capture = capture_root(output, member) / folder
    source_tracks = source / "cleaned_tracks.txt"
    if source_tracks.read_bytes() != (capture / "cleaned_tracks.txt").read_bytes():
        raise ValueError(f"{source} does not match the cohort labels.")
    if member == "resnet":
        base = capture_root(previous, member) / folder
        reuse_recording(base, capture)
        destination = training_root(output, member) / folder
        reuse_recording(source, destination)
        scenarios = training_root(output, member) / "scenarios"
        scenarios.mkdir(exist_ok=True)
        link_once(capture.parent / "scenarios" / f"{folder}.yaml", scenarios / f"{folder}.yaml")
    else:
        destination = capture
        reuse_recording(source, destination)

    native = previous / "native" / member / folder
    if (native / "manifest.json").is_file():
        manifest = json.loads((native / "manifest.json").read_text(encoding="utf-8"))
        target = output / "native" / member / folder
        target.mkdir(parents=True, exist_ok=True)
        for key in ("events", "annotations"):
            path = manifest[key]["path"]
            link_once(native / path, target / path)
        manifest["source"] = str(destination.resolve())
        write_json(target / "manifest.json", manifest)
    return True


def prepare_member(root, output, budget, member, seeds, reuse=None):
    archive = root / "ensemble_scaling"
    archive_run = archive / "runs" / f"{member}_{budget}_s{seeds[0]}"
    data = load_config(archive_run / "config.yaml")["data"]
    archive_labels = Path(data["labels_root"])
    name, config_name, _ = MEMBERS[member]
    original_labels = Path(load_config(root / name / config_name)["data"]["labels_root"])
    continuation = capture_root(archive, member)
    folder_lists = {split: split_ids(Path(data["split_files"][split])) for split in ("train", "val")}
    if set(folder_lists["train"]) & set(folder_lists["val"]):
        raise ValueError(f"{member} training and validation overlap.")
    manifest = json.loads(Path(data["train_anchor_file"]).read_text(encoding="utf-8"))
    if set(manifest) != set(folder_lists["train"]) or sum(map(len, manifest.values())) != budget:
        raise ValueError(f"{member} archived anchor manifest does not match the requested budget.")

    capture = capture_root(output, member)
    (capture / "scenarios").mkdir(parents=True, exist_ok=True)
    (capture / "dataset_splits").mkdir(exist_ok=True)
    reused = 0
    for split, folders in folder_lists.items():
        write_split(capture / "dataset_splits" / f"{split}.txt", folders)
        donors = original_labels / "dataset_splits" / f"{split}_motion_sources.txt"
        link_once(donors, capture / "dataset_splits" / donors.name)
        for folder in folders:
            scenario_name = f"{folder}.yaml"
            target_scenario = capture / "scenarios" / scenario_name
            if not target_scenario.is_file():
                candidates = [p / "scenarios" / scenario_name for p in (archive_labels, continuation, original_labels)]
                scenario = next((p for p in candidates if p.is_file()), None)
                if scenario is None:
                    raise FileNotFoundError(f"No archived {member} scenario for {folder}.")
                save_config(target_scenario, resolved_scenario(scenario))
            source = archive_labels / folder
            target = capture / folder
            (target / "Event_YOLO").mkdir(parents=True, exist_ok=True)
            link_once(source / "cleaned_tracks.txt", target / "cleaned_tracks.txt")
            for label in (source / "Event_YOLO").glob("*.txt"):
                link_once(label, target / "Event_YOLO" / label.name)
            final = training_root(output, member) / folder
            if reuse is not None and not (final / "Event" / "capture.json").is_file():
                reused += reuse_fixed_capture(reuse, output, member, folder)

    static = training_root(output, member)
    (static / "dataset_splits").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        for suffix in (".txt", "_motion_sources.txt"):
            metadata = f"{split}{suffix}"
            link_once(capture / "dataset_splits" / metadata, static / "dataset_splits" / metadata)

    for seed in seeds:
        cfg = load_config(archive / "runs" / f"{member}_{budget}_s{seed}" / "config.yaml")
        for arm in ("moving_joint", "static_joint"):
            run = run_dir(output, arm, member, budget, seed)
            path = run / "config.yaml"
            if arm == "moving_joint" and path.is_file():
                continue
            cfg["data"]["spatial_cutout"]["event_count_normalization"] = "joint_max"
            cfg["data"]["instance_cache"]["mode"] = "lazy"
            if arm == "static_joint":
                cfg["data"].update(labels_root=str(static), events_root=str(static))
            cfg["train"].update(checkpoint_dir=str(run), log_file=str(run / "train.log"),
                                metrics_jsonl=str(run / "metrics.jsonl"))
            save_config(path, cfg)
    print(f"{member}: prepared {len(folder_lists['train']):,} train and {len(folder_lists['val']):,} validation clips, "
          f"reused {reused:,} fixed-camera captures.", flush=True)


def add_peripheral(dataset, target, folder, simulator, settings):
    with tempfile.TemporaryDirectory(prefix="peripheral_", dir=target) as temp:
        staged = Path(temp)
        (staged / "scenarios").mkdir()
        build_sequence(dataset, staged, folder, simulator, settings["seed"], settings["peak_quantiles"], None)
        destination = target / folder
        (destination / "Event_YOLO").mkdir(parents=True, exist_ok=True)
        for label in (staged / folder / "Event_YOLO").glob("*.txt"):
            link_once(label, destination / "Event_YOLO" / label.name)
        link_once(staged / folder / "cleaned_tracks.txt", destination / "cleaned_tracks.txt")
        link_once(staged / "scenarios" / f"{folder}.yaml", target / "scenarios" / f"{folder}.yaml")
        (staged / folder / "Event").rename(destination / "Event")


def capture_member(root, output, member, simulator, sim_python, workers, ids):
    dataset = capture_root(output, member)
    script = Path(__file__).with_name("capture.py").resolve()
    command = [str(sim_python), "-u", str(script), "--dataset", str(dataset), "--workers", str(workers),
               "--camera-motion-scale", "0", "--contrast-scale", "2.1", "--fred-density",
               "--recovery-us", "100", "--forecast-windows-only", *CAPTURE_OPTIONS[member]]
    available = [sequence for split in ("train", "val") for sequence in split_ids(dataset / "dataset_splits" / f"{split}.txt")]
    folders = ids or available
    if not set(folders) <= set(available):
        raise ValueError(f"Unknown cohort clip IDs for {member}.")
    if ids:
        command.extend(["--ids", *ids])
    subprocess.run(command, check=True)
    if member != "resnet":
        return
    settings = json.loads((root / "synthetic_v15_peripheral" / "background_activity.json").read_text(encoding="utf-8"))
    target = training_root(output, member)
    (target / "scenarios").mkdir(parents=True, exist_ok=True)
    pending = [folder for folder in folders if not all((target / folder / "Event" / name).is_file()
                                                       for name in EVENT_FILES)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(add_peripheral, dataset, target, folder, simulator, settings) for folder in pending]
        for i, task in enumerate(tasks, 1):
            task.result()
            if i % 200 == 0 or i == len(tasks):
                print(f"{member} peripheral activity: {i:,}/{len(tasks):,}", flush=True)


def native_member(output, member, workers, ids):
    source = training_root(output, member)
    folders = ids or [sequence for split in ("train", "val") for sequence in split_ids(source / "dataset_splits" / f"{split}.txt")]
    native = output / "native" / member
    pending = [folder for folder in folders if not (native / folder / "manifest.json").is_file()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(export_playback, source / folder, native / folder) for folder in pending]
        empty = []
        for i, (folder, task) in enumerate(zip(pending, tasks, strict=True), 1):
            if task.result() == 0:
                empty.append(folder)
            if i % 200 == 0 or i == len(tasks):
                print(f"{member} native exports: {i:,}/{len(tasks):,}", flush=True)
    if empty:
        print(f"{member} silent captures: {', '.join(empty)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "capture", "native"))
    parser.add_argument("--root", type=Path, default=Path("outputs/fred_synthetic_forecasting"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reuse", type=Path,
                        help="Reuse matching fixed-camera captures and native playback from this experiment.")
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=12000)
    parser.add_argument("--members", nargs="+", choices=MEMBERS, default=list(MEMBERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[123])
    parser.add_argument("--simulator", type=Path, default=Path("../uav_control"))
    parser.add_argument("--sim-python", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ids", nargs="+", help="Capture or export only these clip IDs.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers requires a positive integer.")
    root = args.root.resolve()
    output = (args.output or root / f"static_camera_joint_{args.budget}").resolve()
    reuse = args.reuse.resolve() if args.reuse is not None else None
    if reuse == output:
        parser.error("--reuse and --output must be different directories.")
    simulator = args.simulator.resolve()
    sim_python = (args.sim_python or simulator / ".venv/Scripts/python.exe").resolve()
    if args.stage == "prepare":
        if reuse is not None:
            settings = json.loads((reuse / "settings.json").read_text(encoding="utf-8"))
            if settings["camera_motion_scale"] != 0 or settings["capture_options"] != CAPTURE_OPTIONS:
                raise ValueError(f"{reuse} has different fixed-camera capture settings.")
        output.mkdir(parents=True, exist_ok=True)
        real = load_config(root / "real_events" / "config.yaml")
        real["data"]["spatial_cutout"]["event_count_normalization"] = "joint_max"
        save_config(output / "real_validation_joint.yaml", real)
        write_json(output / "settings.json", {"budget": args.budget, "seeds": args.seeds, "members": args.members,
                                             "camera_motion_scale": 0, "event_count_normalization": "joint_max",
                                             "capture_options": CAPTURE_OPTIONS,
                                             "reuse": str(reuse) if reuse is not None else None})
    for member in args.members:
        if args.stage == "prepare":
            prepare_member(root, output, args.budget, member, args.seeds, reuse)
        elif args.stage == "capture":
            capture_member(root, output, member, simulator, sim_python, args.workers, args.ids)
        else:
            native_member(output, member, args.workers, args.ids)


if __name__ == "__main__":
    main()

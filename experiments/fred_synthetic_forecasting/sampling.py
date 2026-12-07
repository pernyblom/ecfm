"""Prepare equal-budget sampling comparisons for 42-frame synthetic FRED clips."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .mix_capture import link_sequence, split_names
from .retime_labels import link_or_copy


PRIMARY_ARMS = ("dense", "spaced", "single")
ARMS = {"dense": 5, "spaced": 2, "single": 1, "balanced_pairs": 2}
ANCHOR_FRAMES = np.arange(11, 17)


def reuse_reference(dataset, reference):
    """Keep the original captures and add only the continuation of the replay."""
    split_dir = dataset / "dataset_splits"
    master_train = split_names(dataset, "train")
    old_train = split_names(reference, "train")
    old_val = split_names(reference, "val")
    if len(master_train) <= len(old_train) or set(master_train) & set(old_train + old_val):
        raise ValueError("The continuation needs more clips and a separate ID range.")
    for split in ("train", "val"):
        filename = f"{split}_motion_sources.txt"
        if (split_dir / filename).read_bytes() != (reference / "dataset_splits" / filename).read_bytes():
            raise ValueError(f"Different FRED donor folders for {split}.")
    prefix = 0
    for folder, resumed in zip(old_train, master_train):
        if (reference / "scenarios" / f"{folder}.yaml").read_bytes() != (
            dataset / "scenarios" / f"{resumed}.yaml"
        ).read_bytes():
            break
        prefix += 1
    if prefix < len(old_train) - 256:
        raise ValueError("The continuation must use the controls of the original replay.")
    for folder in old_train + old_val:
        link_sequence(reference / folder, dataset / folder)
        path = Path("scenarios") / f"{folder}.yaml"
        link_or_copy(reference / path, dataset / path)
    for split, folders in (("train", old_train + master_train[len(old_train):]), ("val", old_val)):
        (split_dir / f"{split}.txt").write_text("".join(f"{folder}/\n" for folder in folders), encoding="utf-8")
    (dataset / "sampling_reuse.json").write_text(
        json.dumps({
            "reference": str(reference), "reused_training_clips": len(old_train),
            "reused_validation_clips": len(old_val), "identical_training_prefix": prefix,
            "first_new_training_clip": master_train[len(old_train)],
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Reused {len(old_train)} training and {len(old_val)} validation captures from {reference}")
    print(f"The first {prefix} training scenarios are identical to the continuation.")


def select_anchors(folders, windows, arm, seed):
    """Use nested clip cohorts and balance anchor offsets within each cohort."""
    per_clip = ARMS[arm]
    if windows <= 0 or windows % per_clip or windows // per_clip > len(folders):
        raise ValueError(f"Cannot select {windows} windows for {arm} from {len(folders)} clips.")
    rng = np.random.default_rng(seed)
    clips = rng.permutation(folders)[:windows // per_clip]
    offset_cycle = np.resize(rng.permutation(len(ANCHOR_FRAMES)), len(clips))
    result = {}
    for folder, offset in zip(clips, offset_cycle):
        if arm == "dense":
            frames = np.delete(ANCHOR_FRAMES, offset)
        elif arm == "spaced":
            frames = ANCHOR_FRAMES[[0, -1]]
        elif arm == "balanced_pairs":
            first = offset % 3
            frames = ANCHOR_FRAMES[[first, first + 3]]
        else:
            frames = ANCHOR_FRAMES[[offset]]
        result[str(folder)] = frames.tolist()
    return result


def overlap_statistics(selected):
    gaps = np.asarray([gap for frames in selected.values() for gap in np.diff(frames)])
    label_counts = [36 + frames[-1] - frames[0] for frames in selected.values()]
    event_window_ms = 100
    return {
        "clips": len(selected),
        "windows": sum(map(len, selected.values())),
        "unique_clip_box_frames": sum(label_counts),
        "median_adjacent_anchor_gap_ms": float(np.median(gaps) * (1000 / 30)) if gaps.size else None,
        "median_adjacent_event_overlap_ms": (
            float(np.median(np.maximum(0, event_window_ms - gaps * (1000 / 30)))) if gaps.size else None
        ),
        "median_adjacent_shared_box_frames": float(np.median(36 - gaps)) if gaps.size else None,
        "anchor_frame_counts": {
            int(frame): sum(frame in frames for frames in selected.values()) for frame in ANCHOR_FRAMES
        },
    }


def prepare(args):
    dataset = args.dataset.resolve()
    generation = json.loads((dataset / "generation.json").read_text(encoding="utf-8"))
    if generation.get("label_delay_std_ms", 0):
        raise ValueError("This experiment expects one shared annotation delay.")
    delay_us = round(generation["label_delay_ms"] * 1000)
    folders = (dataset / "dataset_splits/train.txt").read_text(encoding="utf-8").splitlines()
    folders = sorted(line.strip().rstrip("/") for line in folders if line.strip())
    folders = folders[:args.clip_limit]
    if args.captured_only:
        folders = [name for name in folders if (dataset / name / "Event/capture.json").is_file()]
    source = yaml.safe_load(args.template.read_text(encoding="utf-8"))
    output = args.output.resolve()
    selections = {}
    for arm in args.arms:
        run = output / f"{args.modality}_{args.windows}_{arm}_s{args.seed}"
        if (run / "config.yaml").exists():
            raise FileExistsError(run / "config.yaml")
        selections[run] = select_anchors(folders, args.windows, arm, args.cohort_seed)
    for run, selected in selections.items():
        manifest = {
            folder: [f"Video_{folder}_frame_{round(frame * 1_000_000 / 30) + delay_us}" for frame in frames]
            for folder, frames in selected.items()
        }
        run.mkdir(parents=True, exist_ok=True)
        config_path = run / "config.yaml"
        anchor_file = run / "anchors.json"
        anchor_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (run / "overlap.json").write_text(json.dumps(overlap_statistics(selected), indent=2) + "\n", encoding="utf-8")
        train_file = run / "train.txt"
        train_file.write_text("".join(f"{folder}/\n" for folder in sorted(selected)), encoding="utf-8")
        data = dict(source["data"])
        data.update(
            labels_root=str(dataset), events_root=str(dataset), train_anchor_file=str(anchor_file),
            split_files={"train": str(train_file), "val": str(args.val_split.resolve())},
            max_samples_train=args.windows, max_samples_train_eval=args.val_windows,
        )
        events = args.modality == "events"
        data["representations"] = ["event_stack"] if events else []
        if not events:
            data.update(event_image_source="rendered", instance_cache={"enabled": False})
        train = dict(source["train"])
        train.update(
            seed=args.seed, epochs=args.epochs, batch_size=64 if events else 128,
            num_workers=args.workers if events else 0, checkpoint_dir=str(run),
            log_file=str(run / "train.log"), metrics_jsonl=str(run / "metrics.jsonl"), resume_checkpoint=None,
        )
        config_path.write_text(yaml.safe_dump(source | {"data": data, "train": train}, sort_keys=False), encoding="utf-8")
        print(f"{config_path}  ({len(manifest)} clips, {args.windows} windows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reuse-reference", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--val-split", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--modality", choices=("boxes", "events"))
    parser.add_argument("--windows", type=int)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=PRIMARY_ARMS)
    parser.add_argument("--val-windows", type=int, default=2400)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--cohort-seed", type=int, default=82149)
    parser.add_argument("--clip-limit", type=int, help="Limit the candidate pool before filtering captures")
    parser.add_argument("--captured-only", action="store_true")
    args = parser.parse_args()
    if args.reuse_reference:
        reuse_reference(args.dataset.resolve(), args.reuse_reference.resolve())
        return
    if any(getattr(args, name) is None for name in ("template", "val_split", "output", "modality", "windows")):
        parser.error("Provide --template, --val-split, --output, --modality and --windows to prepare runs.")
    if args.clip_limit is not None and args.clip_limit < 1:
        parser.error("--clip-limit must be positive.")
    prepare(args)


if __name__ == "__main__":
    main()

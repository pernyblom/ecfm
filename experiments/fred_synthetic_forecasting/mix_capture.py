"""Combine sensor and airframe captures while keeping motion splits disjoint."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import yaml

from .retime_labels import link_or_copy


EVENT_FILES = ("events.raw", "events.raw.tmp_index", "capture.json")


def split_names(dataset, split):
    return [line.rstrip("/") for line in (dataset / "dataset_splits" / f"{split}.txt").read_text(
        encoding="utf-8",
    ).splitlines() if line]


def resolved_scenario(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    references = [(data["environment"], "texture")]
    references.extend((node, "model") for node in data["scene"])
    references.extend((node, "vehicle_spec") for node in data["vehicles"])
    for node, key in references:
        if key in node:
            node[key] = (path.parent / node[key]).resolve().as_posix()
    return data


def link_sequence(source, destination):
    (destination / "Event_YOLO").mkdir(parents=True)
    (destination / "Event").mkdir()
    for path in (source / "Event_YOLO").glob("*.txt"):
        link_or_copy(path, destination / "Event_YOLO" / path.name)
    for name in EVENT_FILES:
        link_or_copy(source / "Event" / name, destination / "Event" / name)
    link_or_copy(source / "cleaned_tracks.txt", destination / "cleaned_tracks.txt")


def match_motion(datasets, split):
    reference = split_names(datasets[0], split)
    sources = datasets[0] / "dataset_splits" / f"{split}_motion_sources.txt"
    motion = set(sources.read_text(encoding="utf-8").splitlines())
    for dataset in datasets[1:]:
        actual = dataset / "dataset_splits" / f"{split}_motion_sources.txt"
        if split_names(dataset, split) != reference or set(actual.read_text(encoding="utf-8").splitlines()) != motion:
            raise ValueError(f"{dataset} has different {split} trajectory provenance.")
    return reference, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=94318)
    parser.add_argument("--all-variants", action="store_true", help="Keep every available capture of each trajectory")
    args = parser.parse_args()
    datasets = [path.resolve() for path in args.datasets]
    output = args.output.resolve()
    if len(set(datasets)) < 2 or (output.exists() and any(output.iterdir())):
        parser.error("Provide different source datasets and a fresh output directory.")
    splits = {split: match_motion(datasets, split) for split in ("train", "val")}
    if set(splits["train"][0]) & set(splits["val"][0]):
        raise ValueError("Training and validation trajectories overlap.")
    (output / "scenarios").mkdir(parents=True)
    (output / "dataset_splits").mkdir()
    rng = np.random.default_rng(args.seed)
    entries = {}
    for split, (folders, sources) in splits.items():
        selected = []
        counts = Counter()
        for folder in folders:
            candidates = [dataset for dataset in datasets
                          if all((dataset / folder / "Event" / name).is_file() for name in EVENT_FILES)]
            if not candidates:
                continue
            if not args.all_variants:
                candidates = [candidates[int(rng.integers(len(candidates)))]]
            for dataset in candidates:
                new_folder = str(20000 + len(entries))
                scenario = resolved_scenario(dataset / "scenarios" / f"{folder}.yaml")
                link_sequence(dataset / folder, output / new_folder)
                path = output / "scenarios" / f"{new_folder}.yaml"
                path.write_text(yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")
                entries[new_folder] = {"dataset": str(dataset), "folder": folder, "split": split}
                selected.append(new_folder)
                counts[dataset.name] += 1
        if not selected:
            raise ValueError(f"No captures were available for {split}.")
        link_or_copy(sources, output / "dataset_splits" / sources.name)
        (output / "dataset_splits" / f"{split}.txt").write_text(
            "".join(f"{folder}/\n" for folder in selected), encoding="utf-8",
        )
        print(f"{split}: {len(selected):,} event captures from {dict(counts)}", flush=True)
    (output / "mixture.json").write_text(json.dumps({"seed": args.seed, "sequences": entries}, indent=2) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    main()

"""Prepare matched visual-geometry ablations of the V13 replay clips."""

import argparse
from copy import deepcopy
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import yaml

from .mix_capture import EVENT_FILES, resolved_scenario, split_names
from .retime_labels import link_or_copy


ARMS = ("control", "body", "propeller", "both", "soft_blades")
ANCHORS = (11, 16)


def vary_appearance(vehicle, arm, width_px, seed, clip_id):
    """Keep the original rotor dynamics and vary the geometry of the rendered mesh."""
    variant = deepcopy(vehicle)
    body_seed, propeller_seed = np.random.SeedSequence([seed, clip_id]).spawn(2)
    prop = vehicle["prop"]
    rotor_radius = float(prop["blade_length_m"])
    appearance = variant["appearance"]
    if arm in {"body", "both"}:
        rng = np.random.default_rng(body_seed)
        parts = {part["name"]: part for part in appearance["parts"]}
        shell = parts["shell"]
        hubs = np.abs([rotor["position_body_m"][:2] for rotor in vehicle["rotors"]]).max(axis=0)
        factors = rng.uniform([.73, .63, .63], [1.32, 1.50, 1.53])
        length, width, height = np.minimum(
            np.asarray(shell["size_m"]) * factors, [2 * hubs[0] + .7 * rotor_radius, 2 * hubs[1], np.inf],
        ).tolist()
        shell.update(size_m=[length, width, height], position_body_m=[-.04 * length, 0., -.13 * height])
        style = str(rng.choice(["body", "box", "ellipsoid"], p=[.43, .22, .35]))
        shell.update(type=style, roundness=float(rng.uniform(.55, 1.15)))
        parts["camera"].update(
            size_m=[.16 * length, float(rng.uniform(.32, .62)) * width, .35 * height],
            position_body_m=[.44 * length, 0., .14 * height],
        )
        parts["frame"]["arm_radius_m"] *= float(rng.uniform(.62, 1.40))
        guard_thickness = float(rng.uniform(.72, 1.26))
        for name, part in parts.items():
            if name.startswith("guard-"):
                part["radius_m"] *= guard_thickness
    if arm in {"propeller", "both"}:
        rng = np.random.default_rng(propeller_seed)
        clarity = float(np.clip((width_px - 19) / 37, 0, 1))
        radius = rotor_radius * float(rng.uniform(.53 + .15 * clarity, 1.08 + .14 * clarity))
        centers = [rotor["position_body_m"][:2] for rotor in vehicle["rotors"]]
        clearance = .48 * min(math.dist(a, b) for a, b in combinations(centers, 2))
        if any(part["name"].startswith("guard-") for part in appearance["parts"]):
            clearance = min(clearance, .96 * rotor_radius)
        radius = min(radius, clearance)
        chord = prop["blade_chord_m"] * float(rng.uniform(.46 + .12 * clarity, 1.22 + .18 * clarity))
        chord = min(chord, .43 * radius)
        variant["prop"]["blade_length_m"] = radius
        variant["prop"]["blade_chord_m"] = chord
        variant["prop"]["blade_thickness_m"] = .17 * chord
    return variant


def small_blade_visibility(width_px, seed, clip_id):
    rng = np.random.default_rng(np.random.SeedSequence([seed, clip_id, 12]))
    resolved = float(np.clip((width_px - 19.) / 37., 0, 1))
    return float((1 - resolved) * rng.uniform(.10, .45) + resolved * rng.uniform(.72, 1.))


def select_pilot(source, folders, count, seed):
    """Round-robin across box width and apparent speed groups."""
    groups = {}
    rng = np.random.default_rng(seed)
    for folder in rng.permutation(folders):
        labels = np.loadtxt(source / folder / "cleaned_tracks.txt", delimiter=",")
        center = labels[:, 2:4] + .5 * labels[:, 4:6]
        speed = float(np.linalg.norm(center[13] - center[10]) / (labels[13, 0] - labels[10, 0]))
        width = float(labels[list(ANCHORS), 4].mean())
        key = (int(np.searchsorted([21., 42., 84.], width, side="right")),
               int(np.searchsorted([100., 250.], speed, side="right")))
        groups.setdefault(key, []).append(str(folder))
    selected = []
    for i in range(max(map(len, groups.values()))):
        for group in groups.values():
            if i < len(group):
                selected.append(group[i])
                if len(selected) == count:
                    return sorted(selected)
    raise ValueError(f"Only {len(selected)} clips eligible for the pilot.")


def get_plan(source, output, clips, pilot, seed):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if (plan["source"], len(plan["train"]), len(plan["pilot"]), plan["seed"]) != (
            str(source), clips, pilot, seed,
        ):
            raise ValueError("This output folder uses a different geometry study plan.")
        return plan
    folders = sorted(split_names(source, "train"))[:clips]
    if len(folders) != clips or not 1 <= pilot <= clips:
        raise ValueError("Provide a pilot and a full clip count within the source split.")
    plan = {"source": str(source), "seed": seed, "train": folders, "val": split_names(source, "val"),
            "pilot": select_pilot(source, folders, pilot, seed)}
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (output / "pilot.txt").write_text("\n".join(plan["pilot"]) + "\n", encoding="utf-8")
    return plan


def prepare(source, output, arm, clips, pilot, seed, pilot_only):
    plan = get_plan(source, output, clips, pilot, seed)
    folders = plan["pilot" if pilot_only else "train"]
    dataset = output / arm
    scenarios = dataset / "scenarios"
    scenarios.mkdir(parents=True, exist_ok=True)
    split = dataset / "dataset_splits"
    split.mkdir(exist_ok=True)
    for kind in ("train", "val"):
        (split / f"{kind}.txt").write_text("".join(f"{folder}/\n" for folder in plan[kind]), encoding="utf-8")
    for folder in folders:
        target_path = scenarios / f"{folder}.yaml"
        if target_path.exists():
            continue
        scenario = resolved_scenario(source / "scenarios" / target_path.name)
        if arm != "control":
            reference = output / "control" / folder / "Event" / "capture.json"
            metadata = json.loads(reference.read_text(encoding="utf-8"))
            replay = scenario["forecasting_replay"]
            replay["reference_span_xy_m"] = metadata["reference_span_xy_m"]
            target = next(vehicle for vehicle in scenario["vehicles"] if vehicle["name"] == "target")
            model_path = Path(target.pop("vehicle_spec"))
            base = yaml.safe_load(model_path.read_text(encoding="utf-8"))["vehicle"]
            labels = np.loadtxt(source / folder / "cleaned_tracks.txt", delimiter=",")
            width = float(labels[list(ANCHORS), 4].mean())
            geometry_arm = "both" if arm == "soft_blades" else arm
            variant = vary_appearance(base, geometry_arm, width, seed, int(folder))
            if arm == "soft_blades":
                replay["propeller_opacity"] = small_blade_visibility(width, seed, int(folder))
            appearance = variant["appearance"] | target.pop("appearance", {})
            target.update(variant, appearance=appearance)
        (dataset / folder).mkdir(exist_ok=True)
        target_path.write_text(yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")
    if not pilot_only:
        for folder in plan["val"]:
            events = dataset / folder / "Event"
            events.mkdir(parents=True, exist_ok=True)
            for name in EVENT_FILES:
                if not (events / name).is_file():
                    link_or_copy(source / folder / "Event" / name, events / name)
    print(f"{arm}: prepared {len(folders)} scenarios in {dataset}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--clips", type=int, default=3600)
    parser.add_argument("--pilot", type=int, default=120)
    parser.add_argument("--seed", type=int, default=37182)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output.resolve(), args.arm, args.clips, args.pilot, args.seed, args.pilot_only)


if __name__ == "__main__":
    main()

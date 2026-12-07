"""Fit an independent-clip motion generator using only FRED training folders."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from experiments.kalman_ml_forecasting.data.track_dataset import _read_tracks
from experiments.kalman_ml_forecasting.train import _build_dataset, _split_train_eval_folders


FPS = 30
FRAME_SIZE = (1280, 720)


def training_clips(cfg, length, stride, max_clips, seed):
    train_folders, eval_folders = _split_train_eval_folders(cfg)
    if not train_folders or not eval_folders or set(train_folders) & set(eval_folders):
        raise ValueError("Calibration requires a disjoint folder-level validation split.")
    dataset = _build_dataset(cfg, "train", folders_override=train_folders)
    frame_w, frame_h = dataset.frame_size
    clips = []
    source_folders = []
    for folder, frames in dataset.frames_by_folder.items():
        if not frames:
            continue
        label_times = np.asarray([frame.time_s for frame in frames])
        for rows in _read_tracks(dataset._tracks_path(folder)).values():
            times, x, y, w, h = np.asarray(rows).T
            times = dataset._align_track_times(times * dataset.track_time_unit, label_times)
            usable_times = label_times[(label_times >= times[0]) & (label_times <= times[-1])]
            gaps = np.flatnonzero(np.diff(usable_times) > 1.5 / FPS) + 1
            for contiguous in np.split(usable_times, gaps):
                if len(contiguous) < length:
                    continue
                v = np.stack([np.interp(contiguous, times, values) for values in (x, y, w, h)], axis=-1)
                v[:, :2] += v[:, 2:] / 2
                v /= (frame_w, frame_h, frame_w, frame_h)
                for start in range(0, len(v) - length + 1, stride):
                    clip = v[start:start + length]
                    if np.all(clip[:, 2:] > 0):
                        clips.append(clip)
                        source_folders.append(folder)
    rng = np.random.default_rng(seed)
    if not clips:
        raise ValueError(f"No usable training trajectories of {length} contiguous label frames.")
    keep = rng.choice(len(clips), min(len(clips), max_clips), replace=False)
    return np.stack([clips[i] for i in keep]), np.asarray(source_folders)[keep], train_folders, eval_folders


def assign_clusters(values, centers):
    labels = []
    for start in range(0, len(values), 4096):
        chunk = values[start:start + 4096]
        distance = (centers * centers).sum(axis=1) - 2 * chunk @ centers.T
        labels.extend(distance.argmin(axis=1))
    return np.asarray(labels)


def fit_mixture(clips, clusters, seed):
    """Cluster low-frequency motion and estimate full covariance per cluster."""
    rng = np.random.default_rng(seed)
    values = clips.copy()
    values[..., 2:] = np.log(values[..., 2:])
    values = values.reshape(len(values), -1)
    mean = values.mean(axis=0)
    scale = values.std(axis=0).clip(1e-5)
    values = (values - mean) / scale
    _, basis = np.linalg.eigh(np.cov(values, rowvar=False))
    basis = basis[:, ::-1].copy()
    scores = values @ basis
    # Preserve the influence of displacement, curvature and changing scale
    # without letting annotation noise dominate the mixture assignment.
    leading = scores[:, :24]
    weights = leading.std(axis=0).clip(1e-5) ** 0.65
    features = (leading / weights).astype(np.float32)
    centers = features[rng.choice(len(values), clusters, replace=False)]
    for _ in range(35):
        labels = assign_clusters(features, centers)
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, features)
        counts = np.bincount(labels, minlength=clusters)
        occupied = counts > 0
        centers[occupied] = sums[occupied] / counts[occupied, None]
        centers[~occupied] = features[rng.choice(len(values), (~occupied).sum(), replace=False)]

    dimension = min(40, scores.shape[1])
    major = scores[:, :dimension]
    minor = scores[:, dimension:]
    global_cov = np.cov(major, rowvar=False)
    global_minor_var = minor.var(axis=0)
    output = {"weights": [], "means": [], "factors": [], "minor_scale": []}
    for cluster in range(clusters):
        members = labels == cluster
        count = int(members.sum())
        if count < 10:
            continue
        local = major[members]
        covariance = np.cov(local, rowvar=False)
        # Shrink toward the pooled covariance in small clusters.
        shrinkage = 4 / (count + 4)
        covariance = covariance * (1 - shrinkage) + global_cov * shrinkage
        output["weights"].append(count)
        output["means"].append(local.mean(axis=0))
        output["factors"].append(np.linalg.cholesky(covariance + np.eye(dimension) * 1e-8))
        output["minor_scale"].append(np.sqrt(
            minor[members].var(axis=0) * (1 - shrinkage) + global_minor_var * shrinkage
        ))
    arrays = {key: np.asarray(value) for key, value in output.items()}
    return dict(arrays, offset=mean, scale=scale, basis=basis, length=clips.shape[1])


def draw_clips(model, count, rng, *, dispersion=1.0, annotation_noise=1.0):
    weights = model["weights"]
    groups = rng.choice(len(weights), size=count, p=weights / weights.sum())
    major = rng.standard_normal(model["means"][groups].shape)
    major = model["means"][groups] + dispersion * np.einsum("bij,bj->bi", model["factors"][groups], major)
    minor = rng.standard_normal(model["minor_scale"][groups].shape)
    minor *= model["minor_scale"][groups] * annotation_noise
    samples = np.concatenate((major, minor), axis=1)
    samples = (samples @ model["basis"].T) * model["scale"] + model["offset"]
    clips = samples.reshape(count, int(model["length"]), 4)
    clips[..., 2:] = np.exp(clips[..., 2:])
    return clips


def fit_prototypes(clips, source_folders, model, dimension=64):
    """Approximate training-window motion with a reduced trajectory basis."""
    values = clips.copy()
    values[..., 2:] = np.log(values[..., 2:])
    values = (values.reshape(len(values), -1) - model["offset"]) / model["scale"]
    basis = model["basis"][:, :dimension]
    return {
        "length": clips.shape[1], "basis": basis, "offset": model["offset"], "scale": model["scale"],
        "prototypes": (values @ basis).astype(np.float32), "source_folders": source_folders,
    }


def draw_warped_clips(model, count, rng, *, dispersion=1.0, annotation_noise=1.0):
    """Mix nearby motion prototypes and transform their spatial and temporal coordinates."""
    pool = model["prototypes"]
    primary = pool[rng.integers(len(pool), size=count)]
    candidates = pool[rng.integers(len(pool), size=(count, 48))]
    weights = pool[:, :20].std(axis=0).clip(1e-5)
    distance = ((candidates[:, :, :20] - primary[:, None, :20]) / weights) ** 2
    partner = candidates[np.arange(count), distance.mean(axis=2).argmin(axis=1)]
    blend = rng.uniform(.025, .11, size=(count, 1)) * dispersion
    scores = (1 - blend) * primary + blend * partner
    trajectories = (scores @ model["basis"].T) * model["scale"] + model["offset"]
    clips = trajectories.reshape(count, int(model["length"]), 4)
    t = np.linspace(-1, 1, clips.shape[1])
    for clip in clips:
        # A monotonic phase warp changes maneuver timing while retaining both ends.
        phase = t + rng.uniform(-.085, .085) * (1 - t**2) + rng.uniform(-.07, .07) * t * (1 - t**2)
        clip[:] = np.stack([np.interp(phase, t, column) for column in clip.T], axis=1)
        center = clip[:, :2].mean(axis=0)
        angle = rng.normal(0, .055) * dispersion
        stretch = rng.normal(1, .075, size=2)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        clip[:, :2] = ((clip[:, :2] - center) * FRAME_SIZE @ rotation * stretch) / FRAME_SIZE + center
        clip[:, :2] += rng.normal(0, (.012, .015), size=2) * dispersion
        if rng.random() < .20:
            clip[:, 0] = 1 - clip[:, 0]
        clip[:, 2:] += rng.normal(0, .08, size=2) * dispersion
    clips[..., 2:] = np.exp(clips[..., 2:])
    clips += rng.normal(0, annotation_noise * .7, size=clips.shape) / np.tile(FRAME_SIZE, 2)
    return clips


def draw_replay_clips(model, count, rng, *, dispersion=1.0, annotation_noise=1.0):
    """Preserve annotation-scale variations separately from continuous motion."""
    pool = model["prototypes"]
    basis = model["basis"]
    primary = pool[rng.integers(len(pool), size=count)]
    primary_boxes = ((primary @ basis.T) * model["scale"] + model["offset"]).reshape(count, -1, 4)
    pitches = np.asarray(FRAME_SIZE)
    length = primary_boxes.shape[1]
    time = np.linspace(-1, 1, length)
    samples, physical = [], []
    for source in primary_boxes:
        # Smooth the visual path and apply the source label variations at
        # independently warped times to the synthetic annotations.
        curve = np.pad(source, ((3, 3), (0, 0)), mode="edge")
        kernel = np.array([1., 2., 3., 4., 3., 2., 1.]) / 16
        curve = np.stack([np.convolve(column, kernel, mode="valid") for column in curve.T], axis=1)
        observation = source - curve
        phase = time + rng.uniform(-.041, .041) * (1 - time**2) + rng.uniform(-.035, .035) * time * (1 - time**2)
        warp = np.stack([np.interp(phase, time, column) for column in curve.T], axis=1)
        center = warp[:, :2].mean(axis=0)
        camera_swing = rng.normal(0, .0035, size=(2, 2)) * dispersion
        drift = (1 - time**2)[:, None] * (camera_swing[0] + time[:, None] * camera_swing[1])
        warp[:, :2] = center + (warp[:, :2] - center) * rng.normal(1, .05, size=2) + drift
        warp[:, :2] += rng.normal(0, (.008, .015), size=2) * dispersion
        warp[:, 2:] += rng.normal(0, .045, size=2) * dispersion
        index = np.rint((phase + 1) * (length - 1) / 2).astype(int)
        obs_scale = rng.uniform(.72, 1.35) * annotation_noise
        observed = warp + observation[index] * obs_scale
        observed[:, :2] += rng.normal(0, .45 * annotation_noise, size=(length, 2)) / pitches
        if rng.random() < .12:
            warp[:, 0] = 1 - warp[:, 0]
            observed[:, 0] = 1 - observed[:, 0]
        physical.append(warp)
        samples.append(observed)
    samples = np.stack(samples)
    physical = np.stack(physical)
    samples[..., 2:] = np.exp(samples[..., 2:])
    physical[..., 2:] = np.exp(physical[..., 2:])
    return samples, physical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Real box training configuration")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz mixture")
    parser.add_argument("--length", type=int, default=54)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--max-clips", type=int, default=55_000)
    parser.add_argument("--clusters", type=int, default=180)
    parser.add_argument("--seed", type=int, default=4321)
    parser.add_argument("--prototype-output", type=Path, help="Optional motion basis for the warped scenario sampler")
    parser.add_argument("--prototype-dim", type=int, default=64)
    args = parser.parse_args()
    if args.length < 37 or min(args.stride, args.max_clips, args.clusters, args.prototype_dim) < 1:
        parser.error("Provide at least 37 label frames and positive fit parameters.")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    clips, source_folders, train, val = training_clips(cfg, args.length, args.stride, args.max_clips, args.seed)
    print(f"Fitting {len(clips):,} clips of {args.length} frames from {len(train)} training folders.", flush=True)
    model = fit_mixture(clips, min(args.clusters, max(1, len(clips) // 10)), args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, **model)
    if args.prototype_output:
        args.prototype_output.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(args.prototype_output, **fit_prototypes(clips, source_folders, model, args.prototype_dim))
    provenance = {
        "config": str(args.config.resolve()), "train_folders": train, "withheld_folders": val,
        "fit_clips": len(clips), "length": args.length, "stride": args.stride,
        "clusters": len(model["weights"]), "seed": args.seed,
    }
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if args.prototype_output:
        args.prototype_output.with_suffix(".json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8",
        )
    print(f"Saved {len(model['weights'])} components to {args.output}", flush=True)


if __name__ == "__main__":
    main()

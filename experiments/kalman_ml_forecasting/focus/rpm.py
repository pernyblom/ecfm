"""Two-alternative forced choice tests on matched interventions, by scene."""
import argparse
from pathlib import Path
import numpy as np
import torch

from .evaluate import PROBE
from .formats import FORMATS, base, encode, transform
from .prepare import OUT, SIZE, DURATION


def win(delta, tol=1e-8):
    return .5 + .5*np.sign(np.where(abs(delta) <= tol, 0, delta))


def paired_probe(delta):
    """Learn a direction on training pairs, evaluate the held-out ordering.

    Both sides of a comparison always stay in the same scene fold. Unit length
    prevents a few very large feature changes dominating the ridge fit.
    """
    z = delta.astype(float)
    z /= np.maximum(1.e-10, np.linalg.norm(z, axis=1, keepdims=True))
    scores = np.zeros(len(z))
    folds = np.random.default_rng(411).permutation(len(z)) % 5
    for fold in range(5):
        a = z[folds != fold]
        w = np.linalg.solve(a.T@a + np.eye(a.shape[1]), a.sum(0))
        scores[folds == fold] = z[folds == fold]@w
    return win(scores)


def activity(s, key, side_map):
    scores = {}
    for rep in ("event_stack", "time_surface", "cstr3_fixed"):
        raw = torch.from_numpy(encode(s[key], rep).astype(np.float16)).float()
        for name in FORMATS:
            if base(name) != rep:
                continue
            image = transform(raw, name).numpy().astype(float)
            # Use explicit counts when present, total activation otherwise.
            mass = image[1] if name == "cstr3_fixed" else image.sum(axis=0)
            scores[name] = (mass*side_map).sum()
        if rep == "event_stack":
            scores["unscaled"] = (raw.numpy().sum(0)*side_map).sum()
    return scores


def spectral(s, key, differential):
    """Privileged timing control. Compare coherence at two known blade-pass rates.

    Within-pixel, same-polarity pairs only. Use projected rotor identity for
    differential rates. A comparison requiring these data is not a deployable
    estimator of real RPM.
    """
    x, y, t, p = s[key].T
    if not len(t):
        return 0.
    blades = 3 if str(s["target"]) == "cineape20_proxy" else 2
    hz = blades * s["rpm"][0, 0] / 60  # initial unscaled hover rate
    ids = (y*SIZE+x)*2+p
    if differential:
        hubs = s["hubs"][np.searchsorted(s["ticks"], t)]
        nearest = np.square(hubs-np.column_stack([x+.5, y+.5])[:, None]).sum(-1).argmin(1)
        ids = ids*2 + (s["side"][nearest] > 0)
    count = np.bincount(ids)
    side = (np.arange(len(count)) % 2)*2-1 if differential else 1
    def power(factor):
        phase = t*(2*np.pi*hz*factor/1e6)
        total = np.bincount(ids, np.cos(phase))**2 + np.bincount(ids, np.sin(phase))**2
        return np.sum(side*(total-count)/np.maximum(count, 1))
    return power(1.2)-power(.8)


def inputs(scene):
    rows = {}
    with np.load(scene) as s:
        mid = np.argmin(abs(s["ticks"]-DURATION/2))
        pix = np.stack(np.indices((SIZE, SIZE))[::-1], axis=-1)+.5
        nearest = ((pix[:, :, None]-s["hubs"][mid])**2).sum(-1).argmin(-1)
        for key in PROBE:
            differential = key in ("left", "right")
            side_map = s["side"][nearest] if differential else 1.
            scores = activity(s, key, side_map)
            scores["spectral"] = spectral(s, key, differential)
            rows.update({key+"_"+k: v for k, v in scores.items()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--replay-root", type=Path, help="Parent of the replay directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.out
    with np.load(out/"simulation.npz") as sim:
        rows = [inputs((args.replay_root or out)/"replay"/f"{i}.npz") for i in sim["scene"]]
        values = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        results = {"scene": sim["scene"]}
        for task, high, low in [("common", "fast", "slow"), ("side", "right", "left")]:
            for name in (*FORMATS, "unscaled", "spectral"):
                key = f"{task}_{name}"
                diff = values[f"{high}_{name}"]-values[f"{low}_{name}"]
                results[key] = win(diff)
                if name in FORMATS:
                    features = sim[f"{name}_{high}_features"]-sim[f"{name}_{low}_features"]
                    results[key+"_probe"] = paired_probe(features)
    np.savez(out/"rpm.npz", **results)


if __name__ == "__main__":
    main()

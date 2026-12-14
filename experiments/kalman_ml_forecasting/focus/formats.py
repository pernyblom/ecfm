"""Shared transforms for training, real interventions and controlled replays."""
from pathlib import Path
import numpy as np
import torch

from ecfm.utils.event_representations import render_event_tensor
from .prepare import DURATION, SIZE, FIELDS

FORMATS = ("log_stack", "binary", "cstr3_fixed", "cstr2", "time_surface", "peak_stack")
BASES = ("event_stack", "cstr3_fixed", "time_surface")
SEEDS = (123, 456, 789)


def base(name):
    if name in ("log_stack", "binary", "peak_stack"):
        return "event_stack"
    return "cstr3_fixed" if name == "cstr2" else name


def transform(x, name):
    if name == "binary":
        return (x > 0).float()
    if name == "log_stack":
        return x.log1p() / np.log(21.)
    if name == "peak_stack":
        return x / x.amax(dim=(-3, -2, -1), keepdim=True).clamp(min=1)
    if name == "cstr2":
        x = x.clone()
        x[..., 1, :, :] = 0.
    return x


def encode(events, rep):
    # All operations are local. No full-frame normalization before cropping.
    return render_event_tensor(events, rep, width=SIZE, height=SIZE, start_us=0, end_us=DURATION,
                               cstr_max_count=20., options={"normalization": "none"}
                               if rep == "event_stack" else None)


def source_paths(out, split):
    paths = (p for p in (Path(out)/split).glob("*.npz") if p.stem.isdigit())
    return sorted(paths, key=lambda p: int(p.stem))


def windows(archive):
    events, offsets = archive["events"], archive["offsets"]
    for a, b in zip(offsets[:-1], offsets[1:]):
        yield events[a:b]


def cache_images(path):
    dest = path.parent.parent/"images"/path.parent.name
    dest.mkdir(exist_ok=True, parents=True)
    missing = {rep: dest/f"{path.stem}_{rep}.npy" for rep in BASES}
    missing = {rep: output for rep, output in missing.items() if not output.exists()}
    if not missing:
        return
    with np.load(path) as a:
        shape = (len(a["track"]), 3, SIZE, SIZE)
        arrays = {rep: np.lib.format.open_memmap(output.with_suffix(".tmp"), mode="w+",
                                                 dtype=np.float16, shape=shape)
                  for rep, output in missing.items()}
        for i, events in enumerate(windows(a)):
            for rep in arrays:
                arrays[rep][i] = encode(events, rep)
        arrays.clear()
        for output in missing.values():
            output.with_suffix(".tmp").replace(output)


def images(out, split, name, device="cuda"):
    if name == "boxes":
        return None
    tensors = []
    for path in source_paths(out, split):
        data = np.load(out/"images"/split/f"{path.stem}_{base(name)}.npy")
        tensors.append(torch.from_numpy(data).to(device))
    return transform(torch.cat(tensors).float(), name).contiguous(memory_format=torch.channels_last)


def metadata(out, split):
    records = []
    for path in source_paths(out, split):
        with np.load(path) as a:
            records.append({k: a[k] for k in (*FIELDS, "ends", "track")}
                           | {"folder": np.full(len(a["ends"]), int(path.stem))})
    return {k: np.concatenate([r[k] for r in records]) for k in records[0]}


if __name__ == "__main__":
    import argparse
    from .prepare import OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for split in ("train", "train_eval", "test"):
        for path in source_paths(args.out, split):
            cache_images(path)
            print(split, path.stem, flush=True)

"""Masks and controls defined using the input events only."""
import numpy as np

from .prepare import SIZE


def cycling(events):
    """Count quick opposite-polarity transitions per pixel (not RPM labels)."""
    pixel = events[:, 1]*SIZE+events[:, 0]
    order = np.argsort(pixel, kind="stable")
    p = pixel[order]
    t, sign = events[order, 2], events[order, 3]
    change = ((p[1:] == p[:-1]) & (sign[1:] != sign[:-1]) &
              (np.diff(t) > 0) & (np.diff(t) <= 2000))
    return np.bincount(p[1:][change], minlength=SIZE**2).reshape(SIZE, SIZE) >= 4


def masks(events, box, rng):
    """Pair active pixels by radius and exact event count within each window."""
    y, x = np.indices((SIZE, SIZE)) + .5 - SIZE/2
    radius = np.hypot(y, x)
    counts = np.bincount(events[:, 1]*SIZE+events[:, 0], minlength=SIZE**2).reshape(SIZE, SIZE)
    roi = radius <= np.clip(.55*np.sqrt(box[2]*1280*box[3]*720), 8, 30)
    active = roi & (counts > 0)
    cycle = cycling(events)
    strata = counts*100 + (radius//5)
    pair = np.zeros((2, SIZE*SIZE), bool)
    for key in np.unique(strata[active & cycle]):
        group = active & (strata == key)
        a, b = np.flatnonzero(group & cycle), np.flatnonzero(group & ~cycle)
        n = min(len(a), len(b))
        if n:
            pair[0, rng.choice(a, n, replace=False)] = True
            pair[1, rng.choice(b, n, replace=False)] = True
    pair = pair.reshape(2, SIZE, SIZE)
    return pair, np.array([active.sum(), (active & cycle).sum(), pair[0].sum(),
                           counts[pair[0]].sum(), counts[pair[1]].sum()])


def permute_counts(images, name, rng):
    """Shuffle multiplicities among occupied locations within each time bin."""
    altered = images.copy()
    if name not in ("log_stack", "peak_stack", "cstr3_fixed"):
        raise ValueError(name)
    for image in altered:
        channels = image[1:2] if name == "cstr3_fixed" else image
        for channel in channels:
            active = channel > 0
            channel[active] = rng.permutation(channel[active])
    return altered

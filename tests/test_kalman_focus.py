"""Checks for the matched representation and component experiments."""
from pathlib import Path
import numpy as np
import torch

from ecfm.utils.event_representations import render_event_tensor
from experiments.kalman_ml_forecasting.focus.formats import encode, transform, BASES
from experiments.kalman_ml_forecasting.focus.prepare import config, crop, DURATION
from experiments.kalman_ml_forecasting.focus.heatmaps import patches
from experiments.kalman_ml_forecasting.focus.agreement import correlations
from experiments.kalman_ml_forecasting.focus.evaluate import iou
from experiments.kalman_ml_forecasting.focus.intervene import masks, permute_counts
from experiments.kalman_ml_forecasting.focus.rpm import win, paired_probe
from experiments.kalman_ml_forecasting.focus.summarize import Bootstrap
from experiments.kalman_ml_forecasting.models.factory import build_model
from experiments.forecasting.metrics import miou


def test_native_render_equivalence():
    rng = np.random.default_rng(42)
    end = 22_345_123
    e = rng.integers([590, 315, end-DURATION, 0], [690, 415, end, 2], (3000, 4))
    events = np.vstack([e, [640, 360, end-DURATION-1, 1], [640, 360, end, 0]])
    box = np.array([.5, .5, .1, .1])
    local = crop(events, box, end)
    assert np.all((local[:, 2] >= 0) & (local[:, 2] < DURATION))
    for rep in BASES:
        ref = render_event_tensor(events, rep, width=1280, height=720, start_us=end-DURATION,
                                  end_us=end, options={"normalization": "none"} if rep == "event_stack" else None,
                                  cstr_max_count=20.)
        np.testing.assert_array_equal(encode(local, rep), ref[:, 328:392, 608:672])
    for name in ("cstr2", "cstr3_fixed"):
        actual = transform(torch.tensor(encode(local, "cstr3_fixed")), name)
        expected = render_event_tensor(local, name, width=64, height=64, start_us=0, end_us=DURATION,
                                       cstr_max_count=20.)
        np.testing.assert_array_equal(actual.numpy(), expected)


def test_paired_lesions():
    events = np.array([[x, 32, i*500, i % 2 if x == 31 else 1] for i in range(6) for x in (31, 32)])
    masks2, stats = masks(events, [0, 0, .1, .1], np.random.default_rng(22))
    assert masks2[0, 32, 31] and masks2[1, 32, 32]
    assert list(stats) == [2, 1, 1, 6, 6]
    keep = patches()
    assert keep[0].all() and (keep[1:].sum((1, 2, 3)) == 64**2-8**2).all()
    assert (~keep[1:]).any(0).all()


def test_count_shuffle():
    x = np.random.default_rng(11).integers(0, 5, (2, 3, 10, 10))
    for name in ("log_stack", "cstr3_fixed"):
        altered = permute_counts(x, name, np.random.default_rng(99))
        np.testing.assert_array_equal(altered > 0, x > 0)
        np.testing.assert_array_equal(np.sort(x, axis=None), np.sort(altered, axis=None))
        assert not np.array_equal(altered[:, 1], x[:, 1])
        if name == "cstr3_fixed":
            np.testing.assert_array_equal(altered[:, ::2], x[:, ::2])


def test_cached_filter_forward():
    cfg = config(Path("."), Path("."))
    cfg["data"]["representations"] = []
    model = build_model(cfg, torch.device("cpu")).eval()
    past = torch.rand(3, 12, 4)
    t = torch.arange(36).expand(3, -1)/30
    filtered = model.kalman_filter.filter_history(past, t[:, :12])
    with torch.no_grad():
        normal = model({}, past, t[:, :12], t[:, 12:])
        cached = model({}, past, t[:, :12], t[:, 12:], filtered_history=filtered)
    torch.testing.assert_close(normal, cached)
    truth = torch.rand_like(normal)
    torch.testing.assert_close(iou(normal, truth).mean(), miou(normal, truth, (1280, 720)))


def test_paired_statistics():
    # Orthogonal maps for different seeds. Self comparisons would inflate agreement.
    maps = np.eye(3)[:, None, :]
    np.testing.assert_array_equal(correlations(maps, maps), [0.])
    repeated = np.repeat(maps[:1], 3, axis=0)
    np.testing.assert_array_equal(correlations(repeated, repeated), [1.])
    np.testing.assert_array_equal(win(np.array([-1., 0., 1.])), [0., .5, 1.])
    assert np.all(paired_probe(np.ones((20, 3))) == 1.)
    assert np.all(paired_probe(np.zeros((20, 3))) == .5)
    bs = Bootstrap([1, 1, 2], sampling=100)
    v, reps = bs.reduce(np.array([1., 1., 4.]))
    assert v == 2. and set(reps) == {1., 2., 4.}

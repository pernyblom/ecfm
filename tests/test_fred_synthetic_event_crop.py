from types import SimpleNamespace

import numpy as np
import torch

from experiments.fred_relative_pose.synthetic_audit import FRAME, event_crop_windows
from experiments.kalman_ml_forecasting.data.track_dataset import TrackKalmanForecastDataset, _prepare_event_tensor


def test_same_event_window_gives_identical_fred_and_synthetic_crops():
    rep = "event_stack"
    width, height = FRAME
    source_size = (640, 360)
    cutout = {"mode": "fixed_pixels", "size_px": [64, 64]}
    options = {rep: {"bins": 6, "split_polarity": True, "normalization": "max"}}
    data = {"event_window_ms": 100., "representations": [rep], "image_sizes": {rep: source_size},
            "spatial_cutout": cutout, "representation_options": options}
    end = 150_000
    anchor = np.array([.5, .5, .08, .08], dtype=np.float32)
    # At half resolution this crop covers native x coordinates [576, 704).
    events = np.array([(610, 360, 49_999, 1), (575, 360, 50_000, 1), (576, 360, 50_000, 1),
                       (703, 360, 149_999, 0), (704, 360, 149_999, 0), (620, 360, end, 0)], dtype=np.int64)
    native = np.empty(len(events), dtype=[("x", "u2"), ("y", "u2"), ("t", "u8"), ("p", "?")])
    for column, key in enumerate(("x", "y", "t", "p")):
        native[key] = events[:, column]
    calls = []

    def indexed_events(folder, start_us, end_us):
        calls.append((folder, start_us, end_us))
        return events[(events[:, 2] >= start_us) & (events[:, 2] < end_us)]

    source = SimpleNamespace(sequence_info={"clip": {"width": width, "height": height}}, events=indexed_events)
    forecast = SimpleNamespace(_indexed_events=lambda: source, image_window_ms=100., source_image_sizes={rep: source_size},
                               temporal_bins=224, cstr_max_count=None, time_surface_tau_ms=None, representation_options=options)
    fred_full = TrackKalmanForecastDataset._input_image(forecast, rep, {"raw": "clip/Event/events.raw", "time_us": end})
    fred = _prepare_event_tensor(fred_full, (64, 64), source_size=source_size, rep=rep, frame_size=FRAME,
                                 anchor_box=anchor, spatial_cutout=cutout)
    [(synthetic, full, window, count)] = event_crop_windows(native, anchor[None], np.array([end*1000]), FRAME, data)

    assert calls == [("clip", 50_000, 150_000)]
    assert window == (50_000, 150_000) and count == 4
    np.testing.assert_array_equal(full, fred_full)
    torch.testing.assert_close(synthetic, fred, atol=0, rtol=0)
    assert synthetic.shape == (12, 64, 64)
    assert synthetic[0, 32, 0] > 0 and synthetic[-1, 32, -1] > 0
    assert synthetic.count_nonzero() == 2

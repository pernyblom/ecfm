import json
from argparse import Namespace

import numpy as np
import pytest
import torch

from experiments.fred_synthetic_forecasting.airframes import FRED_AIRFRAMES, vehicle_spec
from experiments.fred_synthetic_forecasting.background_activity import peripheral_sources, thin_target_bursts
from experiments.fred_synthetic_forecasting.export_playback import export_playback
from experiments.fred_synthetic_forecasting.generate import independent_acceleration, scenario_for, write_labels
from experiments.fred_synthetic_forecasting.geometry_study import small_blade_visibility, vary_appearance
from experiments.fred_synthetic_forecasting.photoreceptor import FallingResponse
from experiments.fred_synthetic_forecasting.retime_labels import shift_sequence
from experiments.fred_synthetic_forecasting.sampling import overlap_statistics, prepare, select_anchors
from experiments.fred_synthetic_forecasting.study import stack_interventions
from experiments.fred_synthetic_forecasting.trails import pixel_gaps
from experiments.kalman_ml_forecasting.data.track_dataset import TrackKalmanForecastDataset
from experiments.kalman_ml_forecasting.models.event_stack_moments import EventStackMomentsEncoder


def test_geometry_arms_apply_the_same_independent_draws_and_preserve_rotor_rates():
    base = vehicle_spec(FRED_AIRFRAMES["air75_proxy"])
    control, body, propeller, both = [
        vary_appearance(base, arm, width_px=19, seed=37182, clip_id=10001)
        for arm in ("control", "body", "propeller", "both")
    ]
    assert control == base
    assert body["appearance"] == both["appearance"] != base["appearance"]
    assert propeller["appearance"] == base["appearance"]
    assert propeller["prop"] == both["prop"] != base["prop"]
    assert body["prop"] == base["prop"]
    assert propeller["prop"]["blade_length_m"] <= .96 * base["prop"]["blade_length_m"]
    assert all(variant["rotors"] == base["rotors"] for variant in (body, propeller, both))
    for key in ("max_rpm", "thrust_coeff_n_per_rad2", "torque_coeff_nm_per_rad2", "blade_count"):
        assert both["prop"][key] == base["prop"][key]


def test_blade_visibility_increases_with_apparent_size_for_the_same_clip():
    visibility = [small_blade_visibility(width, 37182, 10001) for width in (10, 30, 70)]
    assert 0 < visibility[0] < visibility[1] < visibility[2] <= 1
    assert .10 <= visibility[0] <= .45
    assert .72 <= visibility[2] <= 1.


def test_sampling_uses_nested_cohorts_and_the_same_window_budget():
    folders = [str(i) for i in range(60)]
    dense = select_anchors(folders, 60, "dense", 123)
    spaced = select_anchors(folders, 60, "spaced", 123)
    single = select_anchors(folders, 60, "single", 123)
    balanced = select_anchors(folders, 60, "balanced_pairs", 123)
    assert dense.keys() < spaced.keys() < single.keys()
    assert [overlap_statistics(arm)["windows"] for arm in (dense, spaced, single)] == [60] * 3
    assert set(overlap_statistics(single)["anchor_frame_counts"].values()) == {10}
    assert overlap_statistics(spaced)["median_adjacent_event_overlap_ms"] == 0
    assert overlap_statistics(spaced)["median_adjacent_shared_box_frames"] == 31
    assert balanced.keys() == spaced.keys()
    assert set(overlap_statistics(balanced)["anchor_frame_counts"].values()) == {10}
    assert overlap_statistics(balanced)["median_adjacent_event_overlap_ms"] == 0


def test_sampling_limits_the_candidate_pool_before_filtering_captures(tmp_path):
    dataset = tmp_path / "dataset"
    split = dataset / "dataset_splits"
    split.mkdir(parents=True)
    (split / "train.txt").write_text("10002/\n10001/\n10000/\n", encoding="utf-8")
    (dataset / "generation.json").write_text('{"label_delay_ms": 40}', encoding="utf-8")
    template = tmp_path / "template.yaml"
    template.write_text("data: {}\ntrain: {}\n", encoding="utf-8")
    for folder in ("10000", "10002"):
        capture = dataset / folder / "Event" / "capture.json"
        capture.parent.mkdir(parents=True)
        capture.write_text("{}", encoding="utf-8")
    options = Namespace(
        dataset=dataset, template=template, val_split=split / "val.txt", output=tmp_path / "runs",
        modality="events", arms=["single"], windows=2, seed=123, cohort_seed=12, clip_limit=2,
        captured_only=True, val_windows=2, epochs=1, workers=0,
    )
    with pytest.raises(ValueError, match="from 1 clips"):
        prepare(options)
    capture = dataset / "10001" / "Event" / "capture.json"
    capture.parent.mkdir(parents=True)
    capture.write_text("{}", encoding="utf-8")
    prepare(options)
    manifest = options.output / "events_2_single_s123" / "anchors.json"
    assert set(json.loads(manifest.read_text(encoding="utf-8"))) == {"10000", "10001"}


def test_anchor_selection_filters_before_capping_and_has_its_own_cache(tmp_path):
    write_labels(tmp_path / "10000", 10000, np.tile((.5, .5, .1, .1), (42, 1)), delay_us=40000)
    kwargs = dict(
        images_root=tmp_path, labels_root=tmp_path, frame_size=(1280, 720), representations=[],
        image_sizes={}, history_ms=400, forecast_ms=800, label_period_s=1 / 30,
        min_track_duration_ms=1200, folders=["10000"], cache_dir=tmp_path / "cache",
    )
    unrestricted = TrackKalmanForecastDataset(**kwargs)
    stems = [sample["anchor_stem"] for sample in unrestricted.samples]
    assert stems[::5] == ["Video_10000_frame_406667", "Video_10000_frame_573333"]
    for stem in (stems[0], stems[-1]):
        dataset = TrackKalmanForecastDataset(
            **kwargs, anchor_selection={"10000": [stem]}, max_samples=1,
        )
        assert [sample["anchor_stem"] for sample in dataset.samples] == [stem]


def test_playback_preserves_forecasting_box_corners_and_label_clock(tmp_path, monkeypatch):
    sequence = tmp_path / "10000"
    write_labels(sequence, 10000, np.array([[.5, .25, .125, .1]]), delay_us=40000)
    event_dir = sequence / "Event"
    event_dir.mkdir()
    (event_dir / "capture.json").write_text('{"width": 1280, "height": 720}', encoding="utf-8")
    reader = Namespace(records={"t": np.array([40000])}, period_us=2000,
                       read_window=lambda *_: np.array([[640, 180, 40000, 1]]))
    monkeypatch.setattr("experiments.fred_synthetic_forecasting.export_playback.IndexedRawReader", lambda _: reader)
    output = tmp_path / "playback"

    assert export_playback(sequence, output) == 1

    row = json.loads((output / "boxes.jsonl").read_text(encoding="utf-8"))
    assert row["timestamp_ns"] == 40_000_000
    assert row["objects"][0]["bbox_xyxy_px"] == [560, 144, 720, 216]
    assert row["objects"][0]["bbox_xywhn"] == [.5, .25, .125, .1]
    with np.load(output / "events.npz") as recording:
        assert recording["events"]["t"].tolist() == [40000]


def test_independent_acceleration_swaps_paths_without_changing_anchor_state():
    length = 54
    anchor = 20
    displacement = np.arange(length) - anchor
    acceleration_path = np.maximum(0, displacement) ** 2
    positions = np.array([.2, .4, .6, .8])
    velocities = np.array([.001, -.003, .005, -.002])
    accelerations = np.array([.0001, .0002, -.0003, .0004])
    physical = np.full((len(positions), length, 4), .05)
    physical[..., 0] = (
        positions[:, None] + velocities[:, None] * displacement + accelerations[:, None] * acceleration_path
    )
    labels = physical.copy()
    labels[..., 0] += .001

    shuffled_labels, shuffled = independent_acceleration(labels, physical, np.random.default_rng(42))

    np.testing.assert_allclose(shuffled[:, :anchor + 1], physical[:, :anchor + 1])
    np.testing.assert_allclose(shuffled_labels - shuffled, labels - physical)
    linear_fde = positions + velocities * displacement[-1]
    new_acceleration = (shuffled[:, -1, 0] - linear_fde) / acceleration_path[-1]
    np.testing.assert_allclose(np.sort(new_acceleration), np.sort(accelerations))
    assert np.all(~np.isclose(new_acceleration, accelerations))


def test_falling_response_slows_dark_falls_and_passes_light_rises():
    sensor = FallingResponse(1000)
    sensor.step(np.array([[.9, .9]]), 0)
    dark, bright = sensor.step(np.array([[.02, .45]]), 400)[0]
    assert dark > bright
    assert bright > .45
    np.testing.assert_array_equal(sensor.step(np.array([[.95, .95]]), 800), [[.95, .95]])


def test_same_pixel_spacing_preserves_combined_and_polarity_specific_gaps():
    events = np.array([[0, 1, 100, 1], [1, 1, 105, 0], [0, 1, 200, 0],
                       [1, 1, 208, 0], [0, 1, 225, 0]])
    gaps = pixel_gaps(events, 8)
    np.testing.assert_array_equal(gaps["all"], [100, 25, 103])
    np.testing.assert_array_equal(gaps["same_off"], [25, 103])
    np.testing.assert_array_equal(gaps["opposite"], [100])


def test_event_stack_moments_retain_direction_across_time_bins():
    encoder = EventStackMomentsEncoder(3, 42)
    with torch.no_grad():
        encoder.proj.weight.copy_(torch.eye(42))
        encoder.proj.bias.zero_()
    stack = torch.zeros(1, 3, 32, 32)
    stack[0, torch.arange(3), 15, [8, 15, 23]] = 1
    pooled = encoder(stack).pooled
    assert torch.all(torch.diff(pooled[0, [0, 14, 28]]) > 0)
    torch.testing.assert_close(pooled, encoder(stack * .2).pooled)
    assert torch.isfinite(encoder(torch.zeros_like(stack)).pooled).all()


def test_airframe_selection_keeps_replay_and_sensor_inputs_matched(tmp_path):
    boxes = np.tile([.5, .5, .08, .05], (42, 1))
    simulator = tmp_path / "simulator"
    scenarios = tmp_path / "scenarios"
    stock = scenario_for(boxes, simulator, scenarios, np.random.default_rng(42), (1280, 720), 120)
    proxies = scenario_for(boxes, simulator, scenarios, np.random.default_rng(42), (1280, 720), 120,
                           tmp_path / "airframes")
    assert stock["environment"] == proxies["environment"]
    assert stock["scene"] == proxies["scene"]
    assert stock["vehicles"][0] == proxies["vehicles"][0]
    assert stock["vehicles"][1]["vehicle_spec"] != proxies["vehicles"][1]["vehicle_spec"]
    assert {k for k, v in stock["forecasting_replay"].items()
            if v != proxies["forecasting_replay"][k]} == {"nominal_span_m"}


def test_event_interventions_preserve_spatial_and_temporal_accounting():
    stack = torch.rand(2, 3, 32, 32)
    history = torch.tensor([.45, .55, .013, .010]).expand(2, 12, 4)
    variants = stack_interventions(stack, history, torch.tensor([640, 360]))
    torch.testing.assert_close(variants["target vicinity"] + variants["surroundings"], stack)
    assert torch.count_nonzero(variants["target vicinity"]) > 0
    assert torch.count_nonzero(variants["surroundings"]) > 0
    for mode in ("averaged time bins", "reversed time bins"):
        torch.testing.assert_close(variants[mode].sum(dim=1), stack.sum(dim=1))


def test_peripheral_sources_respect_crop_and_recovery():
    size = (1280, 720)
    centers = np.array([[.4, .45], [.6, .55]])
    existing = np.array([[640, 380, 200_000, 1]])
    events = peripheral_sources(existing, centers, (150_000, 250_000), size, np.random.default_rng(42), 60.)
    offset = np.abs(events[:, :2] / size - [.5, .5])
    half_size = np.asarray([.1 + 33 / 640, .05 + 33 / 360])
    assert len(events) and (offset > half_size).any(axis=1).all()
    assert events[:, 2].min() >= 150_000 and events[:, 2].max() < 250_000
    assert pixel_gaps(events, size[0])["all"].min() >= 100


def test_target_density_thinning_preserves_complete_bursts():
    observations = np.tile([0., 1., 624., 350., 32., 20.], (42, 1))
    observations[:, 0] = np.arange(42) / 30
    times = np.arange(6) * 300 + 350000
    events = np.concatenate([
        np.column_stack((np.full(6, 640), np.full(6, 360), times + offset, np.arange(6) % 2))
        for offset in (0, 9000, 18000)
    ])
    outside = np.array([[30, 40, 390000, 1]])
    retained = thin_target_bursts(np.concatenate((events, outside)), observations, (1280, 720),
                                  np.array([3, 10, 30]), np.array([1, 3, 9]), np.random.default_rng(16))
    assert 1 < len(retained) < len(events) + 1
    np.testing.assert_array_equal(retained[-1:], outside)
    for burst in events.reshape(3, 6, 4):
        overlapping = np.isin(burst[:, 2], retained[:, 2])
        assert overlapping.all() or not overlapping.any()


def test_retiming_labels_keeps_raw_clock_and_requires_complete_event_windows(tmp_path):
    source = tmp_path / "source"
    labels = source / "Event_YOLO"
    event = source / "Event"
    labels.mkdir(parents=True)
    event.mkdir()
    timestamps = [round(i * 1_000_000 / 30) for i in range(42)]
    for t in timestamps:
        (labels / f"Video_7_frame_{t}.txt").write_text("0 .5 .5 .05 .05\n", encoding="utf-8")
    (source / "cleaned_tracks.txt").write_text(
        "".join(f"{t / 1e6:.6f},7,40,40,6,6\n" for t in timestamps), encoding="utf-8",
    )
    (event / "capture.json").write_text(json.dumps({"rendered_segment_s": [.24, .566667]}), encoding="utf-8")
    (event / "events.raw").write_bytes(b"same events")
    (event / "events.raw.tmp_index").write_bytes(b"same index")

    shifted = tmp_path / "shifted"
    assert shift_sequence(source, shifted, 40000) == 40
    assert (shifted / "Event_YOLO/Video_7_frame_40000.txt").is_file()
    assert (shifted / "Event/events.raw").read_bytes() == b"same events"

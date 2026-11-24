import json

import numpy as np
import torch

from experiments.fred_relative_pose.synthetic_swept import (
    SWEEP_NS, TARGET, build_sweeps, publish, sweep_projected_endpoints, swept_target_boxes,
)


def test_sweeps_use_only_dense_samples_in_the_trailing_interval(tmp_path):
    width, height = 100, 80
    times = [0, 50_000_000, 60_000_000]
    manifest = {"camera": {"image_size_px": [width, height]}, "capture": {"motion_blur": False},
                "events": {"yolo_labels_path": "events/labels.jsonl"}, "rgb": {
                    "annotations_path": "annotations/rgb.jsonl",
                    "frames": [{"index": i, "sensor_timestamp_ns": t, "label_path": f"labels/{i}.txt"}
                               for i, t in enumerate(times)],
                }}
    for folder in ("events", "annotations", "rgb"):
        (tmp_path / folder).mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    source = [(0, .30), (times[1]-SWEEP_NS-1, .85), (times[1]-SWEEP_NS, .25),
              (30_000_000, .35), (times[1], .55), (times[2], .95)]
    with (tmp_path / "events/labels.jsonl").open("w") as stream:
        for t, x in source:
            stream.write(json.dumps({"timestamp_ns": t, "labels": [
                {"class_id": 0, "track_id": TARGET, "bbox_xywhn": [x, .5, .1, .2]},
            ]}) + "\n")
    original = [{"frame_index": i, "reference_timestamp_ns": t, "objects": [
        {"class_id": 0, "class_name": "uav", "track_id": TARGET, "bbox_end_xyxy_px": [20, 32, 30, 48]},
    ]} for i, t in enumerate(times)]
    original_text = "".join(json.dumps(row) + "\n" for row in original)
    (tmp_path / "annotations/rgb.jsonl").write_text(original_text)

    rows = build_sweeps(tmp_path, manifest)
    assert [row["sweep_target_valid"] for row in rows] == [False, True, False]
    assert rows[1]["sweep_source_samples"] == 3
    np.testing.assert_allclose(rows[1]["objects"][0]["bbox_swept_xyxy_px"], [20, 32, 60, 48])

    publish(tmp_path)
    updated = json.loads((tmp_path / "manifest.json").read_text())
    np.testing.assert_equal(swept_target_boxes(tmp_path, updated)[[0, 2]], np.full((2, 4), np.nan))
    np.testing.assert_allclose(swept_target_boxes(tmp_path, updated)[1], [.4, .5, .4, .2])
    assert (tmp_path / "rgb" / updated["rgb"]["frames"][1]["label_path"]).is_file()
    assert original_text == (tmp_path / updated["rgb"]["instant_annotations_path"]).read_text()
    assert updated["rgb"]["frames"][1]["instant_label_path"] == "labels/1.txt"


def test_predicted_sweep_unions_only_consecutive_endpoint_boxes():
    boxes = torch.tensor([[[1., 1., 2., 2.], [2., 1., 2., 2.], [2., 2., 1., 1.]]])
    expected = torch.tensor([[[1.5, 1., 3., 2.], [2., 1.25, 2., 2.5]]])
    torch.testing.assert_close(sweep_projected_endpoints(boxes), expected)

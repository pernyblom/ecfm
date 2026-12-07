"""Replay identical images through different event-pixel recovery models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import yaml

from uavsim.event_camera import EventCameraConfig, EventCameraSimulator

from capture import render
from photoreceptor import FallingResponse


RECOVERY_US = (20, 50, 100, 200, 500)


class EventProbe:
    def __init__(self, names, roi, cropped=False, blur_sigmas=None):
        self.names = names
        self.roi = roi
        self.cropped = cropped
        self.blur_sigmas = blur_sigmas or {}
        self.blurs = set(self.blur_sigmas.values()) - {0.}
        self.cameras = {
            name: EventCameraSimulator(EventCameraConfig(
                positive_threshold=.29, negative_threshold=.24, threshold_std=.015,
                recovery_time_us=recovery, noise_seed=423,
            ))
            for name, recovery, _ in names
        }
        self.events = {name: [] for name, _, _ in names}
        self.off_response = {name: FallingResponse(tau) for name, _, tau in names if tau}

    def __call__(self, frame, time_us):
        x0, y0, x1, y1 = self.roi
        if not self.cropped:
            frame = np.ascontiguousarray(frame[y0:y1, x0:x1])
        frames = {0.: frame}
        for sigma in self.blurs:
            frames[sigma] = cv2.GaussianBlur(frame, (0, 0), sigma)
        for name, _, off_tau_us in self.names:
            prepared = frames[self.blur_sigmas.get(name, 0.)]
            if off_tau_us:
                prepared = self.off_response[name].step(prepared, time_us)
            events = self.cameras[name].step(prepared, time_us)
            if len(events):
                self.events[name].append(np.column_stack((
                    events["x"].astype(np.int64) + x0, events["y"].astype(np.int64) + y0,
                    events["t"].astype(np.int64), events["p"],
                )))

    def arrays(self, segment_start):
        # Exclude initialization transients from exported diagnostics.
        arrays = {}
        for name, packets in self.events.items():
            events = np.concatenate(packets) if packets else np.empty((0, 4), dtype=np.int64)
            arrays[f"events_{name}"] = events[events[:, 2] >= segment_start + 80000]
        return arrays


def substitute_airframe(scenario, source, output, airframe):
    variant = deepcopy(scenario)
    name = Path(airframe).stem
    for node in variant["vehicles"]:
        model = (source.parent / node["vehicle_spec"]).resolve()
        if node["name"] == "target":
            model = airframe if isinstance(airframe, Path) else model.with_name(f"{name}.yaml")
        node["vehicle_spec"] = model.as_posix()
    environment = variant["environment"]
    environment["texture"] = (source.parent / environment["texture"]).resolve().as_posix()
    for obj in variant["scene"]:
        if "model" in obj:
            obj["model"] = (source.parent / obj["model"]).resolve().as_posix()
    path = output / f"{source.stem}_{name}.yaml"
    path.write_text(yaml.safe_dump(variant, sort_keys=False), encoding="utf-8")
    return path


def airframe_events(path, scenario, output, high_rate, segment, roi, airframes, sensor_sweep, spatial_sampling):
    arrays = {}
    for airframe in airframes:
        variant = substitute_airframe(scenario, path, output, airframe)
        rates = (high_rate,) if sensor_sweep else (120, high_rate)
        for source_rate in rates:
            name = Path(airframe).stem
            taus = (0, 250, 500, 1000) if sensor_sweep else (0, 1000)
            variants = [(f"{name}_{source_rate}hz_off{tau}us", 100, tau) for tau in taus]
            blurred = [(f"{label}_blur", recovery, tau) for label, recovery, tau in variants] if sensor_sweep else []
            probe = EventProbe(variants + blurred, roi, cropped=True,
                               blur_sigmas={label: .55 for label, _, _ in blurred})
            render(variant, .12, 1., source_rate, 0., False, frame_sink=probe, segment=segment,
                   roi=roi, fit_target_box=True, target_scale_xy=(.75, .62), spatial_sampling=spatial_sampling)
            arrays.update(probe.arrays(round(segment[0] * 1e6)))
    return arrays


def capture_case(path, output, high_rate, refine, fit_target_box, airframes, sensor_sweep, spatial_sampling):
    scenario = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec = scenario["forecasting_replay"]
    boxes = np.asarray(spec["boxes_cxcywh"])
    size = scenario["vehicles"][0]["gimbal"]["image_size"]
    rate = spec["label_rate_hz"]
    label_times = np.rint(np.arange(len(boxes)) * 1e6 / rate).astype(np.int64)
    anchor_indices = np.arange(18, min(29, len(boxes)), 3)
    segment = (label_times[anchor_indices[0]] / 1e6 - .22, label_times[anchor_indices[-1]] / 1e6)
    selected = boxes[(label_times >= segment[0] * 1e6 - 40000) & (label_times <= segment[1] * 1e6 + 40000)]
    lo = np.floor(np.min(selected[:, :2] - 2 * selected[:, 2:], axis=0) * size)
    hi = np.ceil(np.max(selected[:, :2] + 2 * selected[:, 2:], axis=0) * size)
    roi = tuple(np.concatenate((np.maximum(lo, 0), np.minimum(hi, size))).astype(int))
    high_variants = [(f"{high_rate}hz_{us}us_props", us, 0) for us in RECOVERY_US]
    high_variants += [(f"{high_rate}hz_50us_off{tau}us_props", 50, tau) for tau in (1000, 3000)]
    jobs = [
        (120, False, [("120hz_100us_props", 100, 0)]),
        (high_rate, False, high_variants),
        (high_rate, True, [(f"{high_rate}hz_50us_no_props", 50, 0)]),
    ]
    if refine:
        jobs = [(high_rate, False, [
            (f"{high_rate}hz_{us}us_off{tau}us_props", us, tau)
            for us in (75, 100, 150) for tau in (500, 1000, 1500)
        ])]
    if airframes:
        arrays = airframe_events(path, scenario, output, high_rate, segment, roi, airframes, sensor_sweep, spatial_sampling)
    else:
        arrays = {}
        for source_rate, hide, variants in jobs:
            probe = EventProbe(variants, roi)
            render(path, .12, 1., source_rate, 0., False, frame_sink=probe, segment=segment,
                   hide_propellers=hide, fit_target_box=fit_target_box)
            arrays.update(probe.arrays(round(segment[0] * 1e6)))
    np.savez_compressed(output / f"{path.stem}.npz", boxes=boxes, label_times_us=label_times,
                        image_size=np.asarray(size), anchor_indices=anchor_indices, **arrays)
    return path.stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--high-rate", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--refine", action="store_true", help="Sweep near-100 µs recovery with a slow OFF response")
    parser.add_argument("--fit-target-box", action="store_true")
    airframes = parser.add_mutually_exclusive_group()
    airframes.add_argument("--airframes", nargs="+", choices=("quad_compact", "quad_x", "quad_plus",
                           "quad_heavy_lift", "quad_racer_5in"), help="Compare stock airframes on identical paths")
    airframes.add_argument("--airframe-specs", nargs="+", type=Path, help="Compare custom UAVSim vehicle specs")
    parser.add_argument("--sensor-sweep", action="store_true", help="Sweep falling response and optical blur by airframe")
    parser.add_argument("--spatial-sampling", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    variants = args.airframes or [path.resolve(strict=True) for path in args.airframe_specs or []]
    if (args.sensor_sweep or args.spatial_sampling != 1) and not variants:
        parser.error("Sensor sweeps and spatial oversampling require --airframes or --airframe-specs")
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = [executor.submit(capture_case, path.resolve(), args.output.resolve(), args.high_rate,
                                args.refine, args.fit_target_box, variants, args.sensor_sweep, args.spatial_sampling)
                for path in args.scenarios]
        for job in jobs:
            print(f"Finished {job.result()}", flush=True)


if __name__ == "__main__":
    main()

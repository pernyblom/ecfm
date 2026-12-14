"""Replay generated scenarios in UAVSim and write event-only indexed FRED sequences.

Run this script with the UAVSim interpreter so it can import Panda3D and UAVSim.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import yaml

from uavsim import Simulation
from uavsim.event_camera import EventCameraConfig, EventCameraSimulator
from uavsim.math3d import Quat
from uavsim.synthetic_dataset.evt3 import write_evt3
from uavsim.synthetic_dataset.geometry import project_node_bounds
from uavsim.synthetic_dataset.motion_blur import srgb8_to_linear_gray
from uavsim.viewer import PandaViewer

from photoreceptor import FallingResponse


def interpolate_boxes(boxes, times, rate):
    """Smooth annotation noise and interpolate continuously between labels."""
    padded = np.pad(boxes, ((2, 0), (0, 0)), mode="edge")
    weights = np.array([11., 3., 2.]) / 16
    smooth = np.stack([np.convolve(column, weights, mode="valid") for column in padded.T], axis=1)
    slopes = np.diff(smooth, axis=0, prepend=smooth[:1])
    position = np.clip(times * rate, 0, len(boxes) - 1)
    left = np.minimum(position.astype(int), len(boxes) - 2)
    u = (position - left)[:, None]
    return ((2 * u**3 - 3 * u**2 + 1) * smooth[left] + (u**3 - 2 * u**2 + u) * slopes[left]
            + (-2 * u**3 + 3 * u**2) * smooth[left + 1] + (u**3 - u**2) * slopes[left + 1])


def density_efficiencies(noise_seed, profile):
    """Draw correlated foreground and background sensor efficiencies."""
    rng = np.random.default_rng(noise_seed ^ 0x5EED)
    common, background = rng.random(2)
    knots = (0., .45, .8, 1.)
    foreground, outside = (
        ((.022, .110, .58, 1.), (.09, .38, .90, 1.)) if profile in {"broad", "calibrated"}
        else ((.014, .085, .43, 1.), (.028, .20, .72, 1.))
    )
    foreground_keep = np.exp(np.interp(common, knots, np.log(foreground)))
    background_keep = np.exp(np.interp(.50 * (common + background), knots, np.log(outside)))
    if profile == "calibrated":
        foreground_keep = min(1., 3.2 * foreground_keep)
        background_keep = min(1., 1.8 * background_keep)
    return rng, float(foreground_keep), float(background_keep)


def target_region(spec, image_size, segment=None):
    boxes = np.asarray(spec["boxes_cxcywh"], dtype=float)
    if segment is not None:
        time = np.arange(len(boxes)) / spec["label_rate_hz"]
        start, stop = np.clip(segment, time[0], time[-1])
        boxes = boxes[(time >= start - .04) & (time <= stop + .04)]
    centers = boxes[:, :2] * image_size
    half_size = boxes[:, 2:] * image_size * .80 + 12
    lo = np.maximum(0, np.floor((centers - half_size).min(axis=0)))
    hi = np.minimum(image_size, np.ceil((centers + half_size).max(axis=0)))
    return tuple(map(int, np.concatenate((lo, hi))))


def combine_region(background, region_events, roi):
    x0, y0, x1, y1 = roi
    outside = ((background[:, 0] < x0) | (background[:, 0] >= x1)
               | (background[:, 1] < y0) | (background[:, 1] >= y1))
    combined = np.concatenate((background[outside], region_events))
    return combined[np.argsort(combined[:, 3], kind="stable")], int(outside.sum())


class RegionCapture:
    """Render a sensor-aligned rectangle with the original pixel field of view."""

    def __init__(self, viewer, view, full_lens, image_size, roi, spatial_sampling=1):
        x0, y0, x1, y1 = roi
        width, height = image_size
        self.size = (x1 - x0, y1 - y0)
        self.raster_size = tuple(value * spatial_sampling for value in self.size)
        lens = full_lens.makeCopy()
        film_width, film_height = full_lens.getFilmSize()
        lens.setFocalLength(full_lens.getFocalLength())
        lens.setFilmSize(film_width * self.size[0] / width, film_height * self.size[1] / height)
        lens.setFilmOffset(film_width * ((x0 + x1) / (2 * width) - .5),
                           film_height * (.5 - (y0 + y1) / (2 * height)))
        self.viewer = viewer
        self.view = view
        self.full_lens = full_lens
        self.lens = lens
        self.buffer = viewer.app.win.makeTextureBuffer("forecasting-region", *self.raster_size)
        self.camera = viewer.app.makeCamera(self.buffer, scene=viewer.app.render, lens=lens)
        self.camera.reparentTo(viewer.app.render)
        self.camera.node().setCameraMask(viewer._clean_capture_mask)
        viewer._clean_capture_buffer.setActive(False)

    def frame(self):
        viewer = self.viewer
        viewer._apply_view_camera(self.view, self.camera, self.full_lens)
        viewer.weather_renderer.update(self.camera, self.lens, self.raster_size, viewer.sim.time_s, self.view.name)
        viewer.app.graphicsEngine.renderFrame()
        screenshot = self.buffer.getScreenshot()
        if screenshot is None:
            return None
        width, height = self.raster_size
        rgb = np.frombuffer(screenshot.getRamImageAs("RGB"), dtype=np.uint8).reshape(height, width, 3)
        return np.ascontiguousarray(rgb[::-1, :, ::-1])


def render(path, motion_scale, contrast_scale, source_rate, temporal_noise, fred_density,
           density_profile="standard", banking=False, *, frame_sink=None, segment=None,
           hide_propellers=False, recovery_us=100, off_response_us=0., roi=None,
           keep_pixel_bursts=False, fit_target_box=False, target_scale_xy=(1., 1.), optical_blur_sigma=0.,
           motion_attitude=False, contrast_spread=0., spatial_sampling=1, on_contrast_scale=1.,
           size_contrast_slope=0., hide_body=False, rotor_control=None, pose_sink=None):
    """Render a replay, optionally changing part visibility or rotor motion.

    rotor_control accepts a phase offset in radians and/or a fixed rate
    multiplier (scalar or per rotor). pose_sink receives time, rotor nodes,
    camera, lens and signed angular velocities at each rendered frame.
    """
    if rotor_control is not None and not motion_attitude:
        raise ValueError("Rotor interventions require motion_attitude")
    import cv2
    from panda3d.core import Mat4, TransparencyAttrib, loadPrcFileData

    cv2.setNumThreads(1)
    loadPrcFileData("", "notify-level-display error\nnotify-level-device error\nwin-size 64 64")
    scenario = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec = scenario["forecasting_replay"]
    if spec["version"] != 1:
        raise ValueError(f"{path} has an unsupported replay version")
    propeller_opacity = float(spec.get("propeller_opacity", 1.))
    if not 0. <= propeller_opacity <= 1.:
        raise ValueError(f"{path} has an invalid propeller_opacity")
    sim = Simulation.from_yaml(path)
    observer = sim.vehicles["observer"]
    target = sim.vehicles["target"]
    camera = observer.gimbal
    image_size = width, height = camera.image_size
    focal = width / (2 * math.tan(math.radians(camera.fov_deg / 2)))
    rate = spec["label_rate_hz"]
    source_rate = source_rate or spec["render_rate_hz"]
    boxes = np.asarray(spec["boxes_cxcywh"], dtype=float)
    duration = (len(boxes) - 1) / rate + spec.get("label_delay_us", 0) / 1e6
    start, stop = segment or (0., duration)
    frame_ids = np.arange(math.floor(start * source_rate), math.ceil(stop * source_rate) + 1)
    times = (frame_ids + .16 * (2 * np.mod(frame_ids * .6180339887498949, 1) - 1)) / source_rate
    times[0] = max(0., times[0])
    if times[-1] < stop:
        index = frame_ids[-1] + 1
        times = np.append(times, (index + .16 * (2 * (index * .6180339887498949 % 1) - 1)) / source_rate)
    smoothed = interpolate_boxes(boxes, times, rate)
    phase = spec["camera_phase_rad"]
    swing = math.radians(spec["camera_rate_deg_s"] * motion_scale)
    pan = swing * np.sin(.9 * times + phase) / .9
    tilt = math.radians(spec["camera_pitch_deg"]) + .45 * swing * np.sin(1.3 * times - phase) / 1.3
    roll = .09 * swing * np.sin(2.1 * times + phase)
    target_yaw = np.radians(spec["target_yaw_deg"] + times * spec["target_yaw_rate_deg_s"])
    observer_pos = observer.dynamics.state.position_ned.copy()
    dynamics = target.dynamics
    rotor_rates = np.asarray([
        rotor.spin * (rotor.prop or dynamics.model.prop).max_rad_s * dynamics.model.hover_throttle
        for rotor in dynamics.rotors
    ])
    sensor = dict(spec["event_camera"])
    threshold_gain = contrast_scale
    if contrast_spread:
        contrast_rng = np.random.default_rng(sensor["noise_seed"] ^ 0xC017)
        threshold_gain *= float(np.clip(np.exp(contrast_rng.normal(0., contrast_spread)), .28, 2.5))
    if size_contrast_slope:
        apparent_width = np.median(boxes[:, 2]) * width
        threshold_gain *= float(np.clip((45 / apparent_width)**size_contrast_slope, .43, 1.8))
    sensor["positive_threshold"] *= threshold_gain * on_contrast_scale
    sensor["negative_threshold"] *= threshold_gain
    if density_profile == "broad":
        sensor["positive_threshold"] *= 1.55
    elif density_profile == "calibrated":
        sensor["positive_threshold"] *= 1.35
    sensor["temporal_noise_rate_hz"] = temporal_noise
    sensor["recovery_time_us"] = recovery_us
    event_sim = EventCameraSimulator(EventCameraConfig(**sensor), color_order="bgr")
    photoreceptor = FallingResponse(off_response_us) if off_response_us else None
    rng, foreground_keep, background_keep = density_efficiencies(sensor["noise_seed"], density_profile)
    viewer = PandaViewer(sim, tracking_windows=False, enable_trackers=False, start_simulation=False,
                        headless=True, window_size=(64, 64))
    for display_region in viewer.app.win.getDisplayRegions():
        display_region.setActive(False)
    view = viewer.active_view
    viewer._prepare_clean_capture(view)
    lens = viewer._clean_capture_camera.node().getLens()
    capture_camera = viewer._clean_capture_camera
    target_node = viewer.vehicle_nodes["target"]
    # Guard rims use several static tube meshes. Merge the body without merging the rotors.
    if not target_node.find("**/guard-0-0").isEmpty():
        target_node.find("body-visual").flattenStrong()
    scale_view = tuple(target_scale_xy) != (1., 1.)
    chunks = []
    x0, y0 = (0, 0) if roi is None else roi[:2]
    keep_map = None
    if keep_pixel_bursts and fred_density:
        sensor_shape = (height, width) if roi is None else (roi[3] - y0, roi[2] - x0)
        keep_map = rng.random(sensor_shape, dtype=np.float32)
    previous_position = previous_velocity = None
    acceleration = np.zeros(3)
    course_velocity = np.zeros(3)
    yaw_shift = 0.
    rotor_angle = rotor_rates * times[0] + phase
    if motion_attitude:
        attitude_rng = np.random.default_rng(sensor["noise_seed"] ^ 0xA7717)
        rotor_angle += attitude_rng.uniform(0, math.tau, len(rotor_rates))
        heading_affinity = attitude_rng.uniform(.25, .80)
    if rotor_control is not None:
        rotor_angle += rotor_control.get("phase", 0.)
    try:
        # Set the apparent area scale from the actual Panda mesh at a known depth.
        target.dynamics.state.position_ned = observer_pos + observer.dynamics.state.orientation.rotate(
            np.asarray([10., 0., 0.])
        )
        viewer._sync_vehicle_nodes()
        viewer._apply_view_camera(view, capture_camera, lens)
        reference_span = spec.get("reference_span_xy_m")
        if reference_span is not None:
            span_xy = np.asarray(reference_span, dtype=float)
            if span_xy.shape != (2,) or not np.isfinite(span_xy).all() or np.any(span_xy <= 0):
                raise ValueError(f"{path} has an invalid reference_span_xy_m")
        else:
            reference = project_node_bounds(viewer.vehicle_nodes["target"], capture_camera, lens, image_size)
            span_xy = np.full(2, spec["nominal_span_m"])
            if reference is not None:
                w, h = reference["bbox_xywhn"][2:]
                span_xy = 10 / focal * np.asarray([w * width, h * height])
        span = math.sqrt(float(np.prod(span_xy)))
        # Apply visibility changes after computing scale from the complete mesh.
        if hide_body:
            target_node.find("body-visual").hide()
            for housing in target_node.findAllMatches("**/motor-housing"):
                housing.hide()
        if hide_propellers:
            for blade in viewer.propeller_nodes["target"]:
                blade.hide()
        elif propeller_opacity < 1.:
            for blade in viewer.propeller_nodes["target"]:
                blade.setTransparency(TransparencyAttrib.MAlpha)
                blade.setAlphaScale(propeller_opacity)
        region = RegionCapture(viewer, view, lens, image_size, roi, spatial_sampling) if roi is not None else None
        for i, t in enumerate(times):
            rate_scale = 1.
            sim.time_s = float(t)
            attitude = Quat.from_euler(float(roll[i]), float(tilt[i]), float(pan[i]))
            observer.dynamics.state.orientation = attitude
            cx, cy, w, h = smoothed[i]
            if fit_target_box:
                depth = focal * max(span_xy[0] / max(w * width, 1), span_xy[1] / max(h * height, 1))
            else:
                depth = focal * span / math.sqrt(max(w * width * h * height, 1))
            depth = max(.65, depth)
            ray = np.array([1., (cx - .5) * width / focal, (cy - .5) * height / focal])
            position = observer_pos + attitude.rotate(ray * depth)
            yaw = float(target_yaw[i])
            body_roll = body_pitch = 0.
            if (banking or motion_attitude) and previous_position is not None:
                dt = t - times[i - 1]
                velocity = (position - previous_position) / dt
                if previous_velocity is not None:
                    instantaneous = (velocity - previous_velocity) / dt
                    acceleration += dt / (.16 + dt) * (instantaneous - acceleration)
                if motion_attitude:
                    course_velocity += dt / (.22 + dt) * (velocity - course_velocity)
                    if np.linalg.norm(course_velocity[:2]) > .8:
                        course = math.atan2(course_velocity[1], course_velocity[0])
                        delta = math.remainder(course - yaw, math.tau)
                        yaw_shift += dt / (.30 + dt) * (heading_affinity * delta - yaw_shift)
                    yaw += yaw_shift
                    thrust = np.linalg.norm(acceleration - [0., 0., 9.80665]) / 9.80665
                    rate_scale = math.sqrt(float(np.clip(thrust, .55, 1.65)))
                    if rotor_control is not None:
                        rate_scale = rotor_control.get("fixed", rate_scale)
                    rotor_angle = np.remainder(rotor_angle + rotor_rates * dt * rate_scale, math.tau)
                forward, right, _ = Quat.from_euler(0., 0., yaw).inverse_rotate(acceleration)
                body_roll = float(np.clip(math.atan2(right, 9.81), -.60, .60))
                body_pitch = float(np.clip(math.atan2(-forward, 9.81), -.60, .60))
                previous_velocity = velocity
            previous_position = position
            target.dynamics.state.position_ned = position
            target.dynamics.state.orientation = Quat.from_euler(body_roll, body_pitch, yaw)
            target.dynamics.propeller_angle = (rotor_angle if motion_attitude
                                                else np.remainder(rotor_rates * t + phase, math.tau))
            if scale_view:
                target_node.clearTransform()
            viewer._sync_vehicle_nodes()
            if scale_view:
                viewer._apply_view_camera(view, capture_camera, lens)
                camera_pose = Mat4(target_node.getMat(capture_camera))
                for row in range(3):
                    camera_pose.setCell(row, 0, camera_pose.getCell(row, 0) * target_scale_xy[0])
                    camera_pose.setCell(row, 2, camera_pose.getCell(row, 2) * target_scale_xy[1])
                target_node.setMat(capture_camera, camera_pose)
            if pose_sink is not None:
                pose_sink(t, viewer.propeller_nodes["target"], capture_camera, lens, rotor_rates * rate_scale)
            frame = viewer._window_frame_bgr(include_debug=False) if region is None else region.frame()
            if frame is None:
                raise RuntimeError(f"No rendered frame at {t:.6f}s in {path}")
            gray = srgb8_to_linear_gray(frame)
            if region is not None and spatial_sampling > 1:
                gray = cv2.resize(gray, region.size, interpolation=cv2.INTER_AREA).clip(0, 1)
            if optical_blur_sigma:
                gray = cv2.GaussianBlur(gray, (0, 0), optical_blur_sigma).clip(0, 1)
            timestamp_us = round(t * 1_000_000)
            if frame_sink is not None:
                frame_sink(gray, timestamp_us)
                continue
            if photoreceptor is not None:
                gray = photoreceptor.step(gray, timestamp_us)
            events = event_sim.step(gray, timestamp_us)
            if fred_density and len(events):
                foreground = ((np.abs((events["x"] + x0) / width - cx) < w * .85)
                              & (np.abs((events["y"] + y0) / height - cy) < h * .85))
                keep = np.where(foreground, foreground_keep, background_keep)
                noise = rng.random(len(events)) if keep_map is None else keep_map[events["y"], events["x"]]
                events = events[noise < keep]
            if len(events):
                chunks.append(events)
    finally:
        viewer.app.destroy()
    count = sum(len(chunk) for chunk in chunks)
    output = np.empty((count, 4), dtype=np.int64)
    start = 0
    for chunk in chunks:
        end = start + len(chunk)
        output[start:end, 0] = chunk["x"] + x0
        output[start:end, 1] = chunk["y"] + y0
        output[start:end, 2] = chunk["p"]
        output[start:end, 3] = chunk["t"]
        start = end
    info = {"scenario": path.name, "width": width, "height": height, "duration_s": duration,
            "render_rate_hz": source_rate, "event_camera": sensor, "camera_motion_scale": motion_scale,
            "contrast_scale": contrast_scale, "fred_density": fred_density,
            "contrast_spread": contrast_spread,
            "on_contrast_scale": on_contrast_scale,
            "size_contrast_slope": size_contrast_slope,
            "density_profile": density_profile, "banking": banking,
            "off_response_us": off_response_us,
            "high_rate_region": roi,
            "keep_pixel_bursts": keep_pixel_bursts,
            "fit_target_box": fit_target_box,
            "target_scale_xy": target_scale_xy,
            "optical_blur_sigma": optical_blur_sigma,
            "motion_attitude": motion_attitude,
            "propeller_opacity": propeller_opacity,
            "reference_span_xy_m": span_xy.tolist(),
            "foreground_keep": foreground_keep if fred_density else 1.,
            "background_keep": background_keep if fred_density else 1.,
            "positive_fraction": float(output[:, 2].mean()) if len(output) else None, "events": count}
    return output, info


def completed(folder):
    return all((folder / "Event" / name).is_file()
               for name in ("events.raw", "events.raw.tmp_index", "capture.json"))


def publish_event_directory(staged, folder):
    destination = folder / "Event"
    for delay in (.05, .1, .2, .4, .8, 1.5, None):
        try:
            staged.rename(destination)
            return
        except PermissionError:
            if completed(folder):
                return
            if delay is None or destination.exists():
                raise
            time.sleep(delay)


def capture_one(path, folder, motion_scale, contrast_scale, source_rate, temporal_noise, fred_density,
                density_profile="standard", banking=False, recovery_us=100, off_response_us=0.,
                forecast_windows_only=False, region_source_rate=None, target_scale_xy=(1., 1.),
                optical_blur_sigma=0., motion_attitude=False, contrast_spread=0., region_spatial_sampling=1,
                on_contrast_scale=1., size_contrast_slope=0.):
    if completed(folder):
        return folder.name, None
    start = time.monotonic()
    segment = roi = None
    if forecast_windows_only or region_source_rate:
        scenario = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = scenario["forecasting_replay"]
        if forecast_windows_only:
            rate = spec["label_rate_hz"]
            lag = spec.get("label_delay_us", 0) / 1e6
            segment = (12 / rate - .16 + lag, (len(spec["boxes_cxcywh"]) - 25) / rate + lag)
        if region_source_rate:
            roi = target_region(spec, scenario["vehicles"][0]["gimbal"]["image_size"], segment)
    events, info = render(path, motion_scale, contrast_scale, source_rate, temporal_noise, fred_density,
                          density_profile, banking, recovery_us=recovery_us, off_response_us=off_response_us,
                          segment=segment, fit_target_box=bool(roi), target_scale_xy=target_scale_xy,
                          optical_blur_sigma=optical_blur_sigma, motion_attitude=motion_attitude,
                          contrast_spread=contrast_spread, on_contrast_scale=on_contrast_scale,
                          size_contrast_slope=size_contrast_slope)
    if roi is not None:
        local, _ = render(
            path, motion_scale, contrast_scale, region_source_rate, temporal_noise, fred_density,
            density_profile, banking, recovery_us=recovery_us, off_response_us=off_response_us, segment=segment,
            roi=roi, keep_pixel_bursts=True, fit_target_box=True, target_scale_xy=target_scale_xy,
            optical_blur_sigma=optical_blur_sigma, motion_attitude=motion_attitude, contrast_spread=contrast_spread,
            spatial_sampling=region_spatial_sampling, on_contrast_scale=on_contrast_scale,
            size_contrast_slope=size_contrast_slope,
        )
        events, outside_count = combine_region(events, local, roi)
        info.update(region_source_rate_hz=region_source_rate, high_rate_region=roi,
                    region_spatial_sampling=region_spatial_sampling,
                    events=len(events), region_events=len(local), background_events=outside_count,
                    positive_fraction=float(events[:, 2].mean()) if len(events) else None)
    if segment is not None:
        info["rendered_segment_s"] = segment
        info["label_delay_us"] = spec.get("label_delay_us", 0)
    # Publish both files as one directory; a failed write leaves a retryable sequence.
    with tempfile.TemporaryDirectory(prefix="capture_", dir=folder) as temp:
        staged = Path(temp) / "Event"
        staged.mkdir()
        write_evt3(staged / "events.raw", events, info["width"], info["height"],
                   round(info["duration_s"] * 1_000_000))
        (staged / "capture.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        publish_event_directory(staged, folder)
    return folder.name, (len(events), time.monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--ids", nargs="+", help="Render selected numeric scenarios")
    parser.add_argument("--split", choices=("train", "val"), help="Render only this generated split")
    parser.add_argument("--limit", type=int, help="Use the first N selected scenarios, including completed captures")
    parser.add_argument("--camera-motion-scale", type=float, default=1.)
    parser.add_argument("--contrast-scale", type=float, default=1.)
    parser.add_argument("--contrast-spread", type=float, default=0.,
                        help="Log standard deviation of an extra per-scene contrast-threshold gain")
    parser.add_argument("--on-contrast-scale", type=float, default=1.,
                        help="Scale the ON threshold independently of the OFF threshold")
    parser.add_argument("--size-contrast-slope", type=float, default=0.,
                        help="Calibrate the contrast gain against median apparent target width")
    parser.add_argument("--source-rate", type=int, help="Override the scenario's render rate")
    parser.add_argument("--temporal-noise", type=float, default=0.)
    parser.add_argument("--fred-density", action="store_true",
                        help="Use calibrated foreground and background event thinning")
    parser.add_argument("--density-profile", choices=("standard", "broad", "calibrated"), default="standard",
                        help="Choose the population of event efficiencies and ON contrast thresholds")
    parser.add_argument("--banking", action="store_true",
                        help="Tilt the target using causally estimated world-frame acceleration")
    parser.add_argument("--motion-attitude", action="store_true",
                        help="Couple yaw and rotor rate to the measured replay motion")
    parser.add_argument("--recovery-us", type=int, default=100, help="Minimum spacing between pixel events")
    parser.add_argument("--off-response-us", type=float, default=0.,
                        help="Reference falling luminance time constant for the photoreceptor approximation")
    parser.add_argument("--forecast-windows-only", action="store_true",
                        help="Render the interval needed by 400/800 ms forecasting with a 100 ms history stack")
    parser.add_argument("--region-source-rate", type=int,
                        help="Render the target rectangle again at this rate and retain its full pixel resolution")
    parser.add_argument("--region-spatial-sampling", type=int, choices=(1, 2, 3), default=1,
                        help="Render additional samples per sensor pixel axis before averaging linear irradiance")
    parser.add_argument("--target-scale-xy", type=float, nargs=2, default=(1., 1.),
                        help="Scale the visual target in the camera axes to model loose annotations")
    parser.add_argument("--optical-blur-sigma", type=float, default=0.,
                        help="Gaussian point spread on linear irradiance, in sensor pixels")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Provide a positive number of workers and optional sequence limit.")
    if args.region_spatial_sampling != 1 and args.region_source_rate is None:
        parser.error("--region-spatial-sampling requires --region-source-rate.")
    if (args.camera_motion_scale < 0 or min(args.contrast_scale, args.on_contrast_scale) <= 0
            or args.temporal_noise < 0 or args.contrast_spread < 0
            or args.size_contrast_slope < 0
            or args.recovery_us < 0 or args.off_response_us < 0 or args.optical_blur_sigma < 0
            or min(args.target_scale_xy) <= 0
            or (args.region_source_rate is not None and args.region_source_rate < 30)
            or (args.source_rate is not None and args.source_rate < 30)):
        parser.error("Use a positive contrast scale and a source rate of at least 30 Hz.")
    dataset = args.dataset.resolve()
    paths = sorted((dataset / "scenarios").glob("*.yaml")) if args.ids is None else [
        dataset / "scenarios" / f"{sequence}.yaml" for sequence in args.ids
    ]
    if args.split:
        split_path = dataset / "dataset_splits" / f"{args.split}.txt"
        ids = {line.strip().rstrip("/") for line in split_path.read_text(encoding="utf-8").splitlines()}
        paths = [path for path in paths if path.stem in ids]
    if not paths or any(not p.is_file() for p in paths):
        parser.error("Could not find every requested scenario")
    paths = [p for p in paths[:args.limit] if not completed(dataset / p.stem)]
    print(f"Rendering {len(paths)} scenarios.", flush=True)
    failed = []
    block_size = args.workers * 16
    for start in range(0, len(paths), block_size):
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            queued = {
                executor.submit(capture_one, path, dataset / path.stem, args.camera_motion_scale,
                                args.contrast_scale, args.source_rate, args.temporal_noise,
                                args.fred_density, args.density_profile, args.banking,
                                args.recovery_us, args.off_response_us, args.forecast_windows_only,
                                args.region_source_rate, args.target_scale_xy, args.optical_blur_sigma,
                                args.motion_attitude, args.contrast_spread, args.region_spatial_sampling,
                                args.on_contrast_scale, args.size_contrast_slope): path.stem
                for path in paths[start:start + block_size]
            }
            for i, future in enumerate(as_completed(queued), start + 1):
                try:
                    name, result = future.result()
                except Exception as error:
                    failed.append(queued[future])
                    print(f"{queued[future]} failed: {error}", flush=True)
                    continue
                if result is not None:
                    count, elapsed = result
                    print(f"{i}/{len(paths)} {name} {count:,} events in {elapsed:.1f}s", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} captures failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()

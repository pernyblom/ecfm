"""Build controlled v2 UAV simulator scenarios for a frozen-checkpoint audit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess

import yaml


# Commands are NED velocity in m/s. Transients in actual flight come from the
# simulator controller, motor lag, and rigid-body dynamics.
YAW_SWEEP = {0.: 0., 1.05: 95., 1.85: 95., 2.6: -60., 3.35: -60., 4.35: 15.}
MOTIONS = {
    "hover": [(0., (0, 0, 0))],
    "lateral": [(0., (0, 0, 0)), (1.05, (0, 4.2, 0)), (1.65, (0, 4.2, 0)),
                (2.08, (0, -4.0, 0)), (2.75, (0, -4.0, 0)), (3.5, (0, 0, 0))],
    "axial": [(0., (0, 0, 0)), (1.02, (-4., 0, 0)), (1.72, (-4., 0, 0)),
              (2.32, (3.5, 0, 0)), (3., (3.5, 0, 0)), (3.7, (0, 0, 0))],
    "vertical": [(0., (0, 0, 0)), (1.13, (0, 0, -3.3)), (1.74, (0, 0, -2.)),
                 (2.22, (0, 0, 2.6)), (2.95, (0, 0, 2.6)), (3.75, (0, 0, 0))],
    "turn": [(0., (0, 0, 0)), (1.05, (1.5, 3.8, -.7)), (1.8, (-2.4, 2.2, .9)),
             (2.55, (-2.0, -3.0, -.8)), (3.35, (1.8, -1.6, 1.0)), (4.05, (0, 0, 0))],
    "yaw": [(time, (0, 0, 0)) for time in YAW_SWEEP],
}
# Horizontal FOV, forward distance, rightward offset, height above the target, and roll.
CAMERAS = {
    "wide": (57., 13., -1., -.15, 0.),
    "tele": (34., 24., 2.2, 5.5, 8.),
    "near": (73., 9., 1.8, -3.2, -12.),
    "far": (41., 34., -4.5, 5., 5.),
}
CASES = [
    ("hover", "wide"), ("lateral", "wide"), ("lateral", "tele"), ("lateral", "near"),
    ("axial", "wide"), ("axial", "tele"), ("vertical", "wide"), ("vertical", "tele"),
    ("turn", "wide"), ("turn", "near"), ("turn", "far"),
    ("yaw", "wide"), ("yaw", "near"),
]

FAST_CASES = [
    ("lateral", "wide"), ("lateral", "tele"), ("lateral", "near"),
    ("axial", "wide"), ("vertical", "wide"), ("turn", "wide"), ("turn", "far"),
]
FAST_VIEWS = {**CAMERAS, "wide": (57., 16., -1., -.15, 0.), "tele": (34., 28., 2.2, 5.5, 8.),
              "near": (73., 11., 1.8, -3.2, -12.)}

# Name, airframe, flight program, FOV, camera distance/offset/elevation/roll, backdrop.
TRANSFER_CASES = (
    ("compact_street", "quad_compact", "lateral", (49., 13., -1.5, -4., 5.), "urban"),
    ("plus_sunset", "quad_plus", "axial", (37., 22., 3., 5., -4.), "sunset"),
    ("heavy_meadow", "quad_heavy_lift", "lateral", (48., 29., -3., -9., 7.), "meadow"),
    ("racer_pines", "quad_racer_5in", "turn", (72., 9., 1., -2., -9.), "trees"),
    ("compact_courtyard", "quad_compact", "turn", (53., 13., 2., -2.5, 0.), "urban"),
    ("plus_meadow", "quad_plus", "vertical", (60., 14.5, -2., -3.5, 6.), "meadow"),
    ("heavy_industrial", "quad_heavy_lift", "turn", (39., 34., 5., 8., -6.), "urban"),
    ("racer_sunset", "quad_racer_5in", "lateral", (45., 17., -1., -2.8, 11.), "sunset"),
    ("compact_pines_up", "quad_compact", "axial", (55., 12., 1., -6.5, -7.), "trees"),
    ("heavy_sunset_up", "quad_heavy_lift", "vertical", (49., 26., -3., -16., 5.), "sunset"),
)


def fast_commands(motion: str) -> list[tuple]:
    """Repeat bounded maneuvers instead of letting fast passes leave the frame."""
    period = {"lateral": 5.6, "axial": 5.2}.get(motion, 4.4)
    commands = []
    for i in range(151):
        t = i / 10
        phase = math.tau * t / period
        v = math.cos(phase)
        velocity = {
            "lateral": (0., 8.8 * v, 0.),
            "axial": (-6.8 * v, 0., 0.),
            "vertical": (0., 0., 4.6 * v),
            "turn": (5.6 * math.cos(phase + .5), 6.6 * math.cos(phase + 1.5), 1.8 * math.cos(2 * phase)),
            "observer": (1.6 * v, 1.3 * math.cos(phase + .9), .35 * math.cos(phase + .4)),
        }[motion]
        commands.append((t, velocity))
    return commands


def control(commands, yaw: float | dict[float, float]) -> dict:
    return {"source": "script", "interpolate": "linear", "timeline": [
        {"time_s": t, "mode": "velocity", "target_velocity_ned_m_s": list(v),
         "target_yaw_deg": yaw[t] if isinstance(yaw, dict) else yaw}
        for t, v in commands
    ]}


def generate(simulator: Path, output: Path, image_size: tuple[int, int], profile: str = "original") -> list[dict]:
    """Write simulator YAMLs and one capture protocol manifest."""
    fast = profile == "fast-long"
    specifications = [(motion, camera, "quad_x", True, False) for motion, camera in (FAST_CASES if fast else CASES)]
    specifications += [
        ("lateral", "wide", "quad_x", False, False),
        ("axial", "near", "quad_racer_5in", True, False),
        ("turn", "wide", "quad_x", True, True),
    ]
    paths = []
    scenarios = output / "scenarios"
    scenarios.mkdir(parents=True, exist_ok=True)
    for motion, camera_name, vehicle, props, moving in specifications:
        case = f"{motion}_{camera_name}"
        if not props:
            case += "_no_props"
        if vehicle != "quad_x":
            case += "_racer"
        if moving:
            case += "_moving_camera"
        fov, forward, right, elevation, roll = (FAST_VIEWS if fast else CAMERAS)[camera_name]
        aim_east = 0.
        if fast and motion == "turn":
            aim_east = -5.5
            if camera_name == "wide":
                forward = 22.
        target_altitude = 11.
        pitch = math.degrees(math.atan2(-elevation, math.hypot(forward, right)))
        yaw = math.degrees(math.atan2(aim_east - right, forward))
        target_spec = simulator / "vehicles" / f"{vehicle}.yaml"
        target_yaw = {"lateral": 12., "axial": 42., "turn": -38., "vertical": 28., "hover": 30., "yaw": 0.}[motion]
        camera_commands = [(0., (0, 0, 0))]
        if moving:
            camera_commands = fast_commands("observer") if fast else [
                *camera_commands, (1., (1., 1.4, -.15)), (2.7, (1.2, -1.2, .1)), (4.4, (0, 0, 0))]
        scenario = {
            "world": {"gravity_m_s2": 9.80665},
            "simulation": {"dt": .002, "realtime_speed": 1.0},
            "environment": {"type": "panorama",
                            "texture": (simulator / "assets/environments/nordic_meadow.png").as_posix(),
                            "rotation_deg": 25 if camera_name in ("wide", "near") else 90},
            "scene": [{"name": "ground", "type": "plane", "position_ned_m": [0, 0, .2],
                       "size_m": [200, 200, .1], "color": [.26, .32, .18, 1]}],
            "views": [{"name": "observer-camera", "type": "gimbal", "vehicle": "observer", "gimbal": "camera"}],
            "vehicles": [
                {"name": "observer", "vehicle_spec": (simulator / "vehicles/quad_x.yaml").as_posix(),
                 "initial": {"position_ned_m": [-forward, right, -target_altitude-elevation]},
                 "control": control(camera_commands, 0.), "show_body": False, "show_propellers": False,
                 "gimbal": {"name": "camera", "mount_position_body_m": [0., 0., 0.],
                            "attitude_deg": [roll, pitch, yaw], "image_size": list(image_size), "fov_deg": fov,
                            "limits_deg": {"roll": [0, 0], "pitch": [0, 0], "yaw": [0, 0]}}},
                {"name": "target", "vehicle_spec": target_spec.as_posix(),
                 "initial": {"position_ned_m": [0., 0., -target_altitude], "euler_deg": [0., 0., target_yaw]},
                 "control": control(fast_commands(motion) if fast else MOTIONS[motion],
                                    YAW_SWEEP if motion == "yaw" else target_yaw),
                 "show_propellers": props},
            ],
        }
        path = scenarios / f"{case}.yaml"
        path.write_text(yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")
        params = yaml.safe_load(target_spec.read_text(encoding="utf-8"))["vehicle"]
        paths.append({"case": case, "motion": motion, "camera": camera_name, "moving_camera": moving,
                      "propellers": props, "scenario": path.as_posix(), "vehicle": vehicle,
                      "mass_kg": params["mass_kg"], "drag_n_per_m_s": params["linear_drag_n_per_m_s"],
                      "thrust_coeff": params["prop"]["thrust_coeff_n_per_rad2"],
                      "image_size": list(image_size), "fov_deg": fov,
                      "start_s": .75, "duration_s": 12.8 if fast else 4.45, "source_rate_hz": 5000,
                      "profile": profile})
    (output / "suite.json").write_text(json.dumps(paths, indent=2) + "\n", encoding="utf-8")
    return paths


def generate_transfer(simulator: Path, output: Path, image_size: tuple[int, int]) -> list[dict]:
    """Change the actual airframe, optics, background and flight together per clip."""
    scenarios = output / "scenarios"
    scenarios.mkdir(parents=True, exist_ok=True)
    assets = simulator / "assets"
    specs = []
    for i, (name, vehicle, motion, view, background) in enumerate(TRANSFER_CASES):
        fov, forward, right, elevation, roll = view
        altitude = max(13. if vehicle == "quad_heavy_lift" else 9., 2. - elevation)
        base = simulator / "vehicles" / f"{vehicle}.yaml"
        params = yaml.safe_load(base.read_text(encoding="utf-8"))["vehicle"]
        terrain = "mountain_sunset" if background in ("sunset", "urban") else "nordic_meadow"
        ground = [.34, .33, .29, 1] if background == "urban" else [.25, .31, .19, 1]
        scene = [{"name": "ground", "type": "plane", "position_ned_m": [0, 0, .2],
                  "size_m": [200, 200, .1], "color": ground}]
        if background in ("urban", "trees"):
            kinds = ("apartment", "warehouse", "apartment") if background == "urban" else ("oak", "pine", "oak")
            for j, kind in enumerate(kinds):
                scene.append({"name": f"background-{j}", "type": "model",
                              "model": (assets / "procedural" / kind / f"{kind}.egg").as_posix(),
                              "position_ned_m": [13 + 5*j, (-1+j)*10., 0.],
                              "scale_m": [1.35, 1.35, 1.65 + .22*j], "rotation_deg": [0, 0, i*11+j*25]})
        phase = math.radians(-24 + 9*i)
        scale = .8 + .09 * (i % 5)
        commands = [(t * (1. + .04 * (i % 4)),
                     (scale*(x*math.cos(phase)-y*math.sin(phase)), scale*(x*math.sin(phase)+y*math.cos(phase)), z))
                    for t, (x, y, z) in MOTIONS[motion]]
        yaw = 23. + i*31.
        pitch_deg = math.degrees(math.atan2(-elevation, math.hypot(forward, right)))
        yaw_deg = math.degrees(math.atan2(-right, forward))
        scenario = {"world": {"gravity_m_s2": 9.80665}, "simulation": {"dt": .002, "realtime_speed": 1.},
                    "environment": {"type": "panorama", "texture": (assets / "environments" / f"{terrain}.png").as_posix(),
                                    "rotation_deg": 17 + 27*i}, "scene": scene,
                    "views": [{"name": "observer-camera", "type": "gimbal", "vehicle": "observer", "gimbal": "camera"}],
                    "vehicles": [
                        {"name": "observer", "vehicle_spec": (simulator / "vehicles/quad_x.yaml").as_posix(),
                         "initial": {"position_ned_m": [-forward, right, -altitude-elevation]},
                         "control": control(MOTIONS["hover"], 0.), "show_body": False, "show_propellers": False,
                         "gimbal": {"name": "camera", "mount_position_body_m": [0, 0, 0], "image_size": list(image_size),
                                    "fov_deg": fov, "attitude_deg": [roll, pitch_deg, yaw_deg],
                                    "limits_deg": {"roll": [0, 0], "pitch": [0, 0], "yaw": [0, 0]}}},
                        {"name": "target", "vehicle_spec": base.as_posix(), "show_propellers": True,
                         "initial": {"position_ned_m": [0., 0., -altitude], "euler_deg": [0, 0, yaw]},
                         "control": control(commands, yaw)},
                    ]}
        path = scenarios / f"{name}.yaml"
        path.write_text(yaml.safe_dump(scenario, sort_keys=False), encoding="utf-8")
        specs.append({"case": name, "camera": name, "motion": motion, "moving_camera": False, "propellers": True,
                      "scenario": path.as_posix(), "vehicle": vehicle, "background": background,
                      "mass_kg": params["mass_kg"], "drag_n_per_m_s": params.get("linear_drag_n_per_m_s", .08),
                      "thrust_coeff": params["prop"]["thrust_coeff_n_per_rad2"],
                      "nominal_span_m": 2 * (params["arm_length_m"] + params["prop"]["blade_length_m"]),
                      "fov_deg": fov, "image_size": list(image_size), "start_s": .65, "duration_s": 4.2,
                      "source_rate_hz": 5000, "event_threshold": [.16, .19, .23, .26][i % 4],
                      "threshold_std": [.0, .018, .029][i % 3], "profile": "transfer"})
    (output / "suite.json").write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", nargs=2, type=int, default=(1280, 720))
    parser.add_argument("--profile", choices=("original", "fast-long", "transfer"), default="original")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    width, height = args.image_size
    if min(width, height) < 1 or width * 9 != height * 16:
        parser.error("Use a positive 16:9 capture size for the FRED model")
    simulator, output = args.simulator.resolve(), args.output.resolve()
    specs = (generate_transfer(simulator, output, tuple(args.image_size)) if args.profile == "transfer"
             else generate(simulator, output, tuple(args.image_size), args.profile))
    print(f"Wrote {len(specs)} scenarios", flush=True)
    if args.capture:
        picked = [spec for spec in specs if not args.case or spec["case"] in args.case]
        if args.case and set(args.case) != {spec["case"] for spec in picked}:
            parser.error("Unknown case")
        if args.workers < 1:
            parser.error("workers must be positive")
        (output / "logs").mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(lambda spec: capture(simulator, output, spec), picked))
        if failed := [name for name, status in results if status]:
            parser.exit(1, f"Capture failures: {', '.join(failed)}\n")


def capture(simulator: Path, output: Path, spec: dict) -> tuple[str, int]:
    name = spec["case"]
    destination = output / "captures" / name
    if destination.exists():
        manifest_path = destination / "manifest.json"
        if not manifest_path.is_file():
            print(f"{name} has an incomplete capture directory", flush=True)
            return name, 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["camera"]["image_size_px"] != spec["image_size"]
                or manifest["camera"]["horizontal_fov_deg"] != spec["fov_deg"]
                or manifest["capture"]["source_rate_hz"] != spec["source_rate_hz"]
                or abs(len(manifest["rgb"]["frames"]) - 30 * spec["duration_s"]) > 2):
            print(f"{name} already exists with different capture settings", flush=True)
            return name, 1
        print(f"{name} already captured", flush=True)
        return name, 0
    executable = simulator / ".venv/Scripts/python.exe"
    command = [str(executable), "-u", "examples/capture_synthetic_dataset.py", "--scenario", spec["scenario"],
               "--output-dir", str(destination), "--duration", str(spec["duration_s"]),
               "--start-offset", str(spec["start_s"]), "--source-rate", str(spec["source_rate_hz"]),
               "--rgb-rate", "30", "--source-time-jitter", ".13", "--no-motion-blur", "--occlusion-mode", "none"]
    if "event_threshold" in spec:
        threshold = str(spec["event_threshold"])
        command.extend(("--positive-threshold", threshold, "--negative-threshold", threshold,
                        "--threshold-std", str(spec["threshold_std"])))
    print(f"Capturing {name}", flush=True)
    with (output / "logs" / f"{name}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=simulator, stdout=log, stderr=subprocess.STDOUT, check=False)
    print(f"{name} capture exited {result.returncode}", flush=True)
    return name, result.returncode


if __name__ == "__main__":
    main()

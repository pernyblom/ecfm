"""Procedural visual proxies for the UAV families recorded in FRED."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Airframe:
    span: float
    mass: float
    rotor_x: float
    rotor_y: float
    prop_radius: float
    prop_chord: float
    blades: int
    hover_rpm: int
    shell: tuple[float, float, float]
    color: tuple[float, float, float]
    guards: bool = False


# Propeller diameters and blade counts follow the manufacturers' specifications.
# Internal geometry and hover RPM are estimates for visual replay.
FRED_AIRFRAMES = {
    "air75_proxy": Airframe(.115, .030, .0265, .0265, .020, .0045, 2, 25500,
                            (.051, .029, .025), (.32, .40, .49), True),
    "cineape20_proxy": Airframe(.125, .100, .033, .035, .0261, .0089, 3, 17900,
                                (.067, .034, .032), (.13, .14, .15), True),
    "tello_proxy": Airframe(.155, .087, .040, .040, .0381, .0081, 2, 12500,
                            (.091, .043, .027), (.66, .67, .69)),
    "mini2_proxy": Airframe(.289, .249, .067, .082, .0597, .011, 2, 8100,
                            (.135, .058, .042), (.62, .63, .64)),
    "mini3_proxy": Airframe(.362, .249, .076, .105, .0762, .013, 2, 6600,
                            (.147, .062, .046), (.65, .66, .67)),
}


def guard_parts(center, radius, wall, name):
    """Approximate a thin propeller guard with native simulator tube meshes."""
    x, y, z = center
    angles = [i * math.tau / 12 for i in range(13)]
    rim = [[x + radius * math.cos(a), y + radius * math.sin(a), z] for a in angles]
    return [
        {"name": f"{name}-{i}", "type": "tube", "start_body_m": a, "end_body_m": b,
         "radius_m": wall, "segments": 6, "color": [.20, .22, .25, 1.]}
        for i, (a, b) in enumerate(zip(rim, rim[1:]))
    ]


def vehicle_spec(airframe):
    x, y, r = airframe.rotor_x, airframe.rotor_y, airframe.prop_radius
    motor_r = .24 * r
    # Positive x is the nose in the simulator's forward-right-down convention.
    rotor_z = -.004 if airframe.guards else -.010
    rotors = [[x, y, rotor_z], [-x, -y, rotor_z], [x, -y, rotor_z], [-x, y, rotor_z]]
    hover_rad_s = airframe.hover_rpm * math.tau / 60
    thrust = airframe.mass * 9.80665 / (4 * hover_rad_s**2)
    width = 2 * max(x, y)
    inertia = airframe.mass * width**2 / 10
    length, body_width, height = airframe.shell
    parts = [
        {"name": "frame", "type": "frame", "arm_radius_m": .08 * r,
         "segments": 8, "color": [.11, .12, .13, 1.]},
        {"name": "shell", "type": "body", "size_m": list(airframe.shell),
         "position_body_m": [-.04 * length, 0., -.13 * height], "color": [*airframe.color, 1.]},
        {"name": "camera", "type": "ellipsoid", "size_m": [.16 * length, .49 * body_width, .35 * height],
         "position_body_m": [.44 * length, 0., .14 * height], "color": [.06, .07, .08, 1.]},
    ]
    if airframe.guards:
        for i, center in enumerate(rotors):
            parts.extend(guard_parts(center, r * 1.07, r * .085, f"guard-{i}"))
    return {
        "model": "quad_x", "mass_kg": airframe.mass, "arm_length_m": math.hypot(x, y),
        "inertia_kg_m2": [inertia, inertia, 1.8 * inertia],
        "rotors": [{"position_body_m": pos, "spin": spin}
                   for pos, spin in zip(rotors, ("ccw", "ccw", "cw", "cw"))],
        "prop": {"blade_length_m": r, "blade_chord_m": airframe.prop_chord,
                 "blade_thickness_m": .17 * airframe.prop_chord, "blade_count": airframe.blades,
                 "max_rpm": 1.65 * airframe.hover_rpm, "spinup_time_s": .025,
                 "thrust_coeff_n_per_rad2": thrust, "torque_coeff_nm_per_rad2": thrust * r * .11},
        "appearance": {"motor_radius_m": motor_r, "motor_height_m": motor_r * 1.5,
                       "propeller_color": [.11, .12, .13, 1.], "parts": parts},
        "sound": {"enabled": False},
    }

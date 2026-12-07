"""A first-order, illumination-dependent model of a slow falling response."""

import numpy as np


class FallingResponse:
    def __init__(self, time_constant_us):
        self.time_constant_us = float(time_constant_us)
        self.previous = None
        self.previous_time_us = None

    def step(self, frame, time_us):
        filtered = frame
        if self.previous is not None:
            falling = frame < self.previous
            if falling.any():
                filtered = frame.copy()
                old = self.previous[falling]
                target = frame[falling]
                tau = self.time_constant_us * np.clip(.20 / (target + .025), .25, 4.)
                weight = -np.expm1(-(time_us - self.previous_time_us) / tau)
                filtered[falling] = old + weight * (target - old)
        self.previous = filtered
        self.previous_time_us = time_us
        return filtered

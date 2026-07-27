"""Neon Mode: a glowing light trail -- painting with a laser pointer.

The persistent ink core (a thin bright line, baked into the canvas like
Classic's stroke) provides the "persistent neon glow" baseline. A
MotionBlurAccumulator -- built once per brush instance, decaying every
frame -- doubles as both the "motion trail" (it visibly fades behind the
moving fingertip) and the glow *source* renderer.py's bloom pass consumes
(bloom + outer glow + soft blur all come from effects.apply_bloom acting on
that same buffer); no separate trail-vs-glow buffer is needed. A slow
pulse_factor modulation on top gives the "slight color pulse."
"""

from typing import TYPE_CHECKING

import cv2
import numpy as np

from brushes.base_brush import BaseBrush
from effects import MotionBlurAccumulator
from utils import pulse_factor

if TYPE_CHECKING:
    from canvas import Canvas


class NeonBrush(BaseBrush):
    display_name = "Neon"

    def __init__(self, config):
        super().__init__(config)
        shape = (config.frame_height, config.frame_width)
        self._trail = MotionBlurAccumulator(shape, decay=config.neon_trail_decay)
        self._t = 0.0

    def stamp_point(
        self, canvas: "Canvas", point: tuple[float, float], size: float, color: tuple[int, int, int]
    ) -> None:
        config = self._config
        core_size = max(size * config.neon_core_width_scale, 1.0)
        canvas.stamp_ink(point, core_size, color)
        self._trail.submit(point, size * 1.5, color)

    def update(self, dt: float, t: float, tip_pos: tuple[float, float] | None, is_drawing: bool) -> None:
        self._t = t
        self._trail.decay_step()

    def get_glow_layer(self, shape: tuple[int, int]) -> np.ndarray:
        config = self._config
        pulse = pulse_factor(self._t, config.neon_pulse_frequency_hz, config.neon_pulse_amplitude)
        return self._trail.get() * config.neon_glow_intensity * pulse

    def on_selected(self) -> None:
        self._trail.reset()

    def _render_icon(self, size: int) -> np.ndarray:
        bgr = np.zeros((size, size, 3), dtype=np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)
        center = size // 2
        outer_r = max(int(size * 0.38), 3)
        inner_r = max(int(size * 0.18), 2)
        cv2.circle(bgr, (center, center), outer_r, (255, 80, 255), 2, cv2.LINE_AA)
        cv2.circle(bgr, (center, center), inner_r, (255, 255, 120), -1, cv2.LINE_AA)
        cv2.circle(mask, (center, center), outer_r, 255, 2, cv2.LINE_AA)
        cv2.circle(mask, (center, center), inner_r, 255, -1, cv2.LINE_AA)
        return np.dstack([bgr, mask])

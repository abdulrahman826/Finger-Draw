"""Fire Mode: the fingertip is a flame emitter, not a floating fireball --
flames trail and fade behind it, embers burst outward at random, smoke
rises. Never writes permanent ink into the canvas; everything is transient
particles that keep aging/fading after the stroke stops, which is what
makes the trail feel alive instead of a static orange line.
"""

from typing import TYPE_CHECKING

import cv2
import numpy as np

from brushes.base_brush import BaseBrush
from particles.emitter import EmitterProfile, ParticleEmitter
from particles.particle import ParticleRenderData
from utils import flicker_factor

if TYPE_CHECKING:
    from canvas import Canvas


class FireBrush(BaseBrush):
    display_name = "Fire"

    def __init__(self, config):
        super().__init__(config)
        self._flame = ParticleEmitter(EmitterProfile.flame(config))
        self._embers = ParticleEmitter(EmitterProfile.spark(config))
        self._smoke = ParticleEmitter(EmitterProfile.smoke(config))
        self._rng = np.random.default_rng()
        self._t = 0.0

    def stamp_point(
        self, canvas: "Canvas", point: tuple[float, float], size: float, color: tuple[int, int, int]
    ) -> None:
        pass  # Fire never bakes a static line into the canvas.

    def update(self, dt: float, t: float, tip_pos: tuple[float, float] | None, is_drawing: bool) -> None:
        self._t = t
        config = self._config
        if is_drawing and tip_pos is not None:
            self._flame.spawn(tip_pos, dt, energy=1.0)
            self._smoke.spawn(tip_pos, dt, energy=1.0)
            if self._rng.random() < config.fire_spark_burst_chance:
                self._embers.burst(tip_pos, config.fire_spark_burst_count)

        # Always advance existing particles regardless of is_drawing, so the
        # flame trail fades out behind the finger rather than snapping off
        # the instant drawing stops.
        self._flame.update(dt)
        self._embers.update(dt)
        self._smoke.update(dt)

    def get_particle_render_data(self) -> list[tuple[ParticleRenderData, str]]:
        config = self._config
        flicker = flicker_factor(self._t, config.flicker_frequency_hz, config.flicker_amplitude, seed=0.0)

        flame_data = self._flame.get_render_data()
        flame_data = ParticleRenderData(
            pos=flame_data.pos,
            radius=flame_data.radius,
            color=flame_data.color,
            alpha=np.clip(flame_data.alpha * flicker, 0.0, 1.0),
            rotation=flame_data.rotation,
        )

        return [
            (flame_data, "additive"),
            (self._embers.get_render_data(), "additive"),
            (self._smoke.get_render_data(), "alpha"),
        ]

    def _render_icon(self, size: int) -> np.ndarray:
        bgr = np.zeros((size, size, 3), dtype=np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)

        outer = np.array(
            [
                [size * 0.50, size * 0.08],
                [size * 0.78, size * 0.55],
                [size * 0.65, size * 0.92],
                [size * 0.35, size * 0.92],
                [size * 0.22, size * 0.55],
            ],
            dtype=np.int32,
        )
        inner = np.array(
            [
                [size * 0.50, size * 0.35],
                [size * 0.64, size * 0.65],
                [size * 0.56, size * 0.85],
                [size * 0.44, size * 0.85],
                [size * 0.36, size * 0.65],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(bgr, [outer], (0, 60, 230))
        cv2.fillPoly(mask, [outer], 255)
        cv2.fillPoly(bgr, [inner], (0, 165, 255))
        cv2.fillPoly(mask, [inner], 255)
        return np.dstack([bgr, mask])

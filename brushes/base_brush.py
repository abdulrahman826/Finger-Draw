"""BaseBrush: the interface every brush mode implements.

Two per-frame call sites are kept deliberately separate: `stamp_point` fires
once per interpolated sub-point along the stroke path (possibly many times
per frame during fast movement, driven by Canvas.extend_stroke's
subdivision), while `update` fires exactly once per frame regardless of
interpolation count, advancing owned particle emitters/decay accumulators.
This mirrors particles.emitter.ParticleEmitter's own separation of
`spawn` (per-frame) from the physics in `update`.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from config import AppConfig
from particles.particle import ParticleRenderData

if TYPE_CHECKING:
    from canvas import Canvas


class BaseBrush(ABC):
    """Every brush must set `display_name` and implement `stamp_point`/
    `update`/`_render_icon`. Persistent-ink brushes (Classic, Neon) write
    into the canvas via `stamp_point`; particle-only brushes (Fire) make it
    a no-op and do everything through `get_particle_render_data`/
    `get_glow_layer` instead.
    """

    display_name: str = "Brush"

    def __init__(self, config: AppConfig):
        self._config = config
        self._icon_cache: np.ndarray | None = None
        self._icon_cache_size: int | None = None

    @abstractmethod
    def stamp_point(
        self, canvas: "Canvas", point: tuple[float, float], size: float, color: tuple[int, int, int]
    ) -> None:
        """Called once per interpolated sub-point along the stroke path.
        Writes PERMANENT ink into the canvas (via canvas.stamp_ink) -- a
        no-op for brushes that only ever produce transient particle
        effects."""

    @abstractmethod
    def update(self, dt: float, t: float, tip_pos: tuple[float, float] | None, is_drawing: bool) -> None:
        """Called exactly once per frame. Advances owned particle emitters
        and/or decay accumulators; may spawn new transient effects at
        `tip_pos`, but only while `is_drawing` -- existing effects should
        keep aging/fading even when `is_drawing` is False, so a trail (Fire,
        Neon) fades out after the stroke stops rather than snapping off."""

    def get_particle_render_data(self) -> list[tuple[ParticleRenderData, str]]:
        """List of (render_data, blend_mode) pairs, blend_mode being
        "additive" or "alpha" (alpha for occluding effects like smoke, which
        must not double-brighten the scene the way additive light would).
        Empty for brushes with no transient particles."""
        return []

    def get_glow_layer(self, shape: tuple[int, int]) -> np.ndarray | None:
        """A persistent glow-source buffer to be bloomed by renderer.py, or
        None if this brush doesn't glow."""
        return None

    def icon(self, size: int) -> np.ndarray:
        """Procedurally rendered BGRA icon, cached after first call at each
        requested size -- never regenerated per frame."""
        if self._icon_cache is None or self._icon_cache_size != size:
            self._icon_cache = self._render_icon(size)
            self._icon_cache_size = size
        return self._icon_cache

    @abstractmethod
    def _render_icon(self, size: int) -> np.ndarray:
        """Build a (size, size, 4) uint8 BGRA icon representing this brush,
        using only cv2 primitive shapes -- no external image assets."""

    def on_selected(self) -> None:
        """Reset any per-stroke state when this brush becomes active (e.g.
        after a victory-sign cycle). Default: nothing to reset."""

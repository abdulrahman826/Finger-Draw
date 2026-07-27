"""The persistent drawing surface: stroke smoothing/interpolation and the
ink compositing buffers brushes write into. No cv2 window/camera knowledge --
consumed by renderer.py via CanvasRenderState, the same decoupling pattern
fireball.py used for FireballRenderState.
"""

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from config import AppConfig
from effects import SOFT_SPRITE
from utils import OneEuroFilter

if TYPE_CHECKING:
    from brushes.base_brush import BaseBrush


@dataclass(frozen=True)
class CanvasRenderState:
    """Plain snapshot renderer.py consumes -- both buffers are exposed by
    reference (not copied every frame): a 640x480x3 float32 array is
    expensive to copy purely for read-only consumption, and renderer.py
    never mutates it. Only save_png() makes an explicit copy, at save time."""

    surface: np.ndarray  # (H, W, 3) float32 BGR ink color
    coverage: np.ndarray  # (H, W) float32 alpha, 0..1


class Canvas:
    """Owns the persistent ink buffers and the stroke smoothing/
    interpolation pipeline shared by every brush.

    Ink is stored as two buffers -- `surface` (BGR color) and `coverage`
    (alpha) -- composited with proper "over" alpha math rather than treating
    "wherever the buffer is nonzero" as painted. That distinction matters:
    it's what makes pure black ink visible (a nonzero-channel test would
    hide it) and what keeps anti-aliased stroke edges blending correctly
    against the live camera frame underneath at render time (a color value
    baked in against an implicit black background would otherwise leave a
    dark fringe wherever the frame behind it is bright).
    """

    def __init__(self, config: AppConfig, shape: tuple[int, int]):
        self._config = config
        h, w = shape
        self._surface = np.zeros((h, w, 3), dtype=np.float32)
        self._coverage = np.zeros((h, w), dtype=np.float32)
        self._pos_filter = OneEuroFilter(
            config.canvas_position_min_cutoff, config.canvas_position_beta, config.canvas_position_d_cutoff
        )
        self._last_point: tuple[float, float] | None = None
        self._paused = False

    @property
    def paused(self) -> bool:
        return self._paused

    def set_paused(self, paused: bool) -> None:
        if paused and not self._paused:
            self.end_stroke()
        self._paused = paused

    def extend_stroke(
        self, point: tuple[float, float], brush: "BaseBrush", size: float,
        color: tuple[int, int, int], t: float,
    ) -> None:
        """Smooth `point`, then stamp it (and, if this isn't the stroke's
        first point, interpolate distance-subdivided points between the
        previous smoothed position and this one) via `brush.stamp_point`.

        The subdivision is what keeps fast strokes continuous instead of
        dotted: a fingertip jumping many pixels in one frame gets several
        interpolated stamps along the path rather than a single stamp far
        from the last one.
        """
        if self._paused:
            return

        smoothed = self._pos_filter.filter(point[0], point[1], t)

        if self._last_point is None:
            brush.stamp_point(self, smoothed, size, color)
        else:
            dx = smoothed[0] - self._last_point[0]
            dy = smoothed[1] - self._last_point[1]
            dist = math.hypot(dx, dy)
            step = max(self._config.canvas_stroke_subdivision_px, size * 0.5)
            n = max(1, int(dist / step))
            for i in range(1, n + 1):
                f = i / n
                p = (self._last_point[0] + dx * f, self._last_point[1] + dy * f)
                brush.stamp_point(self, p, size, color)

        self._last_point = smoothed

    def end_stroke(self) -> None:
        """Cleanly terminate the current stroke -- called when drawing
        stops, the brush switches, pause engages, or the canvas clears.
        Resets the position filter too, so stale velocity from the end of
        one stroke doesn't bias the start of the next."""
        self._last_point = None
        self._pos_filter.reset()

    def clear(self) -> None:
        self._surface[:] = 0
        self._coverage[:] = 0
        self.end_stroke()

    def stamp_ink(self, point: tuple[float, float], size: float, color: tuple[int, int, int]) -> None:
        """Composite a soft circular stamp of `color` at `point` onto the
        persistent surface/coverage buffers using proper "over" alpha math
        (not a plain additive blend, and not blended against an implicit
        black background) -- see the class docstring for why that
        distinction matters. This is the one place brushes touch permanent
        ink; Classic and Neon call it from their `stamp_point`, Fire never
        does.
        """
        h, w = self._surface.shape[:2]
        cx, cy = int(round(point[0])), int(round(point[1]))
        stamp_size = max(int(round(size * 2)), 2)

        x0, y0 = cx - stamp_size // 2, cy - stamp_size // 2
        x1, y1 = x0 + stamp_size, y0 + stamp_size
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x1, w), min(y1, h)
        if cx0 >= cx1 or cy0 >= cy1:
            return

        sprite = cv2.resize(SOFT_SPRITE, (stamp_size, stamp_size), interpolation=cv2.INTER_LINEAR)
        sx0, sy0 = cx0 - x0, cy0 - y0
        sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
        a_new = sprite[sy0:sy1, sx0:sx1]

        region_cov = self._coverage[cy0:cy1, cx0:cx1]
        region_surf = self._surface[cy0:cy1, cx0:cx1]

        out_alpha = a_new + region_cov * (1.0 - a_new)
        color_arr = np.array(color, dtype=np.float32)
        behind_weight = (region_cov * (1.0 - a_new))[..., None]
        numer = color_arr * a_new[..., None] + region_surf * behind_weight
        safe_alpha = np.maximum(out_alpha, 1e-6)[..., None]

        self._surface[cy0:cy1, cx0:cx1] = numer / safe_alpha
        self._coverage[cy0:cy1, cx0:cx1] = out_alpha

    def render_state(self) -> CanvasRenderState:
        return CanvasRenderState(surface=self._surface, coverage=self._coverage)

    def save_png(self, directory: str) -> Path:
        """Save just the ink (not the full composited display) as a
        timestamped BGRA PNG -- coverage becomes the alpha channel, so
        unpainted areas are transparent and anti-aliased stroke edges are
        preserved rather than flattened onto an arbitrary background."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"drawing_{timestamp}.png"

        bgr = np.clip(self._surface, 0, 255).astype(np.uint8)
        alpha = np.clip(self._coverage * 255.0, 0, 255).astype(np.uint8)
        bgra = np.dstack([bgr, alpha])
        cv2.imwrite(str(path), bgra)
        return path

"""Classic Draw: a smooth, pressure-independent, anti-aliased ink brush.
Persistent only -- no transient particles or glow."""

from typing import TYPE_CHECKING

import cv2
import numpy as np

from brushes.base_brush import BaseBrush

if TYPE_CHECKING:
    from canvas import Canvas


class ClassicBrush(BaseBrush):
    display_name = "Classic"

    def stamp_point(
        self, canvas: "Canvas", point: tuple[float, float], size: float, color: tuple[int, int, int]
    ) -> None:
        canvas.stamp_ink(point, size, color)

    def update(self, dt: float, t: float, tip_pos: tuple[float, float] | None, is_drawing: bool) -> None:
        pass  # nothing transient to advance

    def _render_icon(self, size: int) -> np.ndarray:
        # cv2 drawing functions need a contiguous array -- img[:, :, :3] is a
        # non-contiguous view into a (size,size,4) buffer, so draw on a
        # separate BGR buffer and mask, then assemble the BGRA result.
        bgr = np.zeros((size, size, 3), dtype=np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)
        center = size // 2
        radius = max(int(size * 0.32), 2)
        cv2.circle(bgr, (center, center), radius, (235, 235, 235), -1, cv2.LINE_AA)
        cv2.circle(bgr, (center, center), radius, (150, 150, 150), 2, cv2.LINE_AA)
        cv2.circle(mask, (center, center), radius, 255, -1, cv2.LINE_AA)
        return np.dstack([bgr, mask])

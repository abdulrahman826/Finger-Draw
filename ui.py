"""Modern translucent UI: the bottom toolbar and the pinch-triggered color
palette overlay. No knowledge of Canvas/brushes internals beyond BaseBrush's
public icon()/display_name -- consumes plain values passed in by main.py,
the same decoupling this project uses everywhere else.
"""

from typing import TYPE_CHECKING

import cv2
import numpy as np

from config import AppConfig
from effects import blend_flat_rect

if TYPE_CHECKING:
    from brushes.base_brush import BaseBrush

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _blit_bgra(frame: np.ndarray, icon: np.ndarray, x: int, y: int) -> None:
    """Alpha-blit a BGRA icon onto frame (BGR) at (x, y), clipped to bounds."""
    ih, iw = icon.shape[:2]
    fh, fw = frame.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + iw, fw), min(y + ih, fh)
    if x0 >= x1 or y0 >= y1:
        return
    ix0, iy0 = x0 - x, y0 - y
    ix1, iy1 = ix0 + (x1 - x0), iy0 + (y1 - y0)
    patch = icon[iy0:iy1, ix0:ix1]

    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    region = frame[y0:y1, x0:x1].astype(np.float32)
    blended = region * (1.0 - alpha) + patch[:, :, :3].astype(np.float32) * alpha
    frame[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


class Toolbar:
    """A translucent strip along the bottom of the frame showing FPS,
    current brush (name + procedural icon), brush size, current color, and
    gesture status -- no native OpenCV trackbars/buttons."""

    def __init__(self, config: AppConfig):
        self._config = config

    def render(
        self,
        frame: np.ndarray,
        fps: float,
        brush: "BaseBrush",
        brush_size: float,
        color_bgr: tuple[int, int, int],
        gesture_status: str,
        paused: bool,
    ) -> None:
        config = self._config
        h, w = frame.shape[:2]
        top = h - config.ui_toolbar_height
        blend_flat_rect(frame, (0, top, w, h), (25, 25, 25), config.ui_panel_alpha)

        icon_y = top + (config.ui_toolbar_height - config.ui_icon_size) // 2
        _blit_bgra(frame, brush.icon(config.ui_icon_size), 12, icon_y)

        text_x = 12 + config.ui_icon_size + 10
        cv2.putText(
            frame, brush.display_name, (text_x, top + config.ui_toolbar_height // 2 + 6),
            _FONT, config.overlay_font_scale, (255, 255, 255), 1, cv2.LINE_AA,
        )

        size_cx = text_x + 110
        size_cy = top + config.ui_toolbar_height // 2
        size_radius = int(np.clip(brush_size, 3, config.ui_toolbar_height / 2 - 6))
        cv2.circle(frame, (size_cx, size_cy), size_radius, (210, 210, 210), -1, cv2.LINE_AA)

        swatch_x0 = size_cx + 30
        swatch_y0 = top + config.ui_toolbar_height // 2 - 14
        cv2.rectangle(frame, (swatch_x0, swatch_y0), (swatch_x0 + 28, swatch_y0 + 28), color_bgr, -1)
        cv2.rectangle(frame, (swatch_x0, swatch_y0), (swatch_x0 + 28, swatch_y0 + 28), (255, 255, 255), 1, cv2.LINE_AA)

        status = "PAUSED" if paused else gesture_status
        text = f"FPS: {fps:.1f}   {status}"
        (text_w, _), _ = cv2.getTextSize(text, _FONT, config.overlay_font_scale, 1)
        cv2.putText(
            frame, text, (w - text_w - 12, top + config.ui_toolbar_height // 2 + 6),
            _FONT, config.overlay_font_scale, (255, 255, 255), 1, cv2.LINE_AA,
        )


class PaletteOverlay:
    """Lays out and draws the swatch row shown while the color palette is
    open (opened by a thumb-index pinch, see gesture_detector.py)."""

    def __init__(self, config: AppConfig):
        self._config = config

    def layout(self, frame_shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
        config = self._config
        h, w = frame_shape[:2]
        colors = config.ui_palette_colors
        swatch_size = 36
        margin = 8
        total_w = len(colors) * (swatch_size + margin) - margin
        start_x = (w - total_w) // 2
        y0 = h - config.ui_toolbar_height - swatch_size - margin
        rects = []
        for i in range(len(colors)):
            x0 = start_x + i * (swatch_size + margin)
            rects.append((x0, y0, x0 + swatch_size, y0 + swatch_size))
        return rects

    def hit_test(self, point: tuple[float, float], rects: list[tuple[int, int, int, int]]) -> int | None:
        x, y = point
        for i, (x0, y0, x1, y1) in enumerate(rects):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return i
        return None

    def render(
        self,
        frame: np.ndarray,
        rects: list[tuple[int, int, int, int]],
        hovered_index: int | None,
        dwell_fraction: float,
    ) -> None:
        config = self._config
        for i, (x0, y0, x1, y1) in enumerate(rects):
            color = config.ui_palette_colors[i]
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, -1)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (255, 255, 255), 1, cv2.LINE_AA)
            if i == hovered_index and dwell_fraction > 0.0:
                center = ((x0 + x1) // 2, (y0 + y1) // 2)
                radius = (x1 - x0) // 2 + 5
                angle = int(360 * min(dwell_fraction, 1.0))
                cv2.ellipse(frame, center, (radius, radius), -90, 0, angle, (255, 255, 255), 2, cv2.LINE_AA)


class PaletteDwellState:
    """Owns the dwell-to-select timer, keyed off the raw fingertip position
    each frame -- resets instantly the moment the hovered swatch changes
    (including to "none"), the same raw-not-smoothed principle
    gesture_detector.py uses for the fist-hold clear gesture."""

    def __init__(self, config: AppConfig):
        self._config = config
        self._hover_index: int | None = None
        self._hover_start: float | None = None

    def update(self, hovered_index: int | None, t: float) -> tuple[int | None, float]:
        """Returns (selected_index_or_None, current_dwell_fraction)."""
        if hovered_index is None or hovered_index != self._hover_index:
            self._hover_index = hovered_index
            self._hover_start = t if hovered_index is not None else None
            return None, 0.0

        elapsed = t - self._hover_start
        if elapsed >= self._config.palette_dwell_seconds:
            selected = self._hover_index
            self._hover_index = None
            self._hover_start = None
            return selected, 1.0

        return None, elapsed / self._config.palette_dwell_seconds

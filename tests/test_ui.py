"""Unit tests for ui.py, against synthetic frames -- no camera/MediaPipe."""

import numpy as np
import pytest

from brushes.classic import ClassicBrush
from config import AppConfig
from ui import PaletteDwellState, PaletteOverlay, Toolbar

SHAPE = (480, 640)  # (h, w)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig()


# --- Toolbar -------------------------------------------------------------------------


def test_toolbar_render_changes_the_bottom_strip(config):
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    before = frame.copy()
    toolbar = Toolbar(config)
    brush = ClassicBrush(config)
    toolbar.render(frame, fps=45.0, brush=brush, brush_size=6.0, color_bgr=(0, 0, 255),
                    gesture_status="DRAW", paused=False)
    top = SHAPE[0] - config.ui_toolbar_height
    assert not np.array_equal(frame[top:], before[top:])
    # Above the toolbar strip, nothing should have changed.
    assert np.array_equal(frame[: top - 1], before[: top - 1])


def test_toolbar_render_does_not_raise_when_paused(config):
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    Toolbar(config).render(
        frame, fps=30.0, brush=ClassicBrush(config), brush_size=6.0, color_bgr=(0, 0, 0),
        gesture_status="NONE", paused=True,
    )


# --- PaletteOverlay --------------------------------------------------------------------


def test_layout_returns_one_rect_per_configured_color(config):
    palette = PaletteOverlay(config)
    rects = palette.layout(SHAPE)
    assert len(rects) == len(config.ui_palette_colors)


def test_layout_rects_stay_within_frame_bounds(config):
    palette = PaletteOverlay(config)
    rects = palette.layout(SHAPE)
    for x0, y0, x1, y1 in rects:
        assert 0 <= x0 < x1 <= SHAPE[1]
        assert 0 <= y0 < y1 <= SHAPE[0]


def test_hit_test_inside_a_rect_returns_its_index(config):
    palette = PaletteOverlay(config)
    rects = palette.layout(SHAPE)
    x0, y0, x1, y1 = rects[2]
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    assert palette.hit_test(center, rects) == 2


def test_hit_test_outside_all_rects_returns_none(config):
    palette = PaletteOverlay(config)
    rects = palette.layout(SHAPE)
    assert palette.hit_test((0.0, 0.0), rects) is None


def test_render_does_not_raise_with_or_without_a_hover(config):
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    palette = PaletteOverlay(config)
    rects = palette.layout(SHAPE)
    palette.render(frame, rects, hovered_index=None, dwell_fraction=0.0)
    palette.render(frame, rects, hovered_index=1, dwell_fraction=0.5)


# --- PaletteDwellState -----------------------------------------------------------------


def test_dwell_no_hover_returns_none_and_zero(config):
    dwell = PaletteDwellState(config)
    selected, frac = dwell.update(None, t=0.0)
    assert selected is None
    assert frac == 0.0


def test_dwell_accumulates_fraction_while_hovering_the_same_swatch(config):
    dwell = PaletteDwellState(config)
    dwell.update(2, t=0.0)
    _, frac = dwell.update(2, t=config.palette_dwell_seconds / 2)
    assert 0.3 < frac < 0.7


def test_dwell_selects_after_the_full_duration(config):
    dwell = PaletteDwellState(config)
    dwell.update(2, t=0.0)
    selected, frac = dwell.update(2, t=config.palette_dwell_seconds + 0.01)
    assert selected == 2
    assert frac == 1.0


def test_dwell_switching_swatches_resets_progress(config):
    dwell = PaletteDwellState(config)
    dwell.update(2, t=0.0)
    dwell.update(2, t=config.palette_dwell_seconds / 2)
    selected, frac = dwell.update(3, t=config.palette_dwell_seconds / 2 + 0.01)
    assert selected is None
    assert frac == 0.0


def test_dwell_losing_hover_resets_progress(config):
    dwell = PaletteDwellState(config)
    dwell.update(2, t=0.0)
    dwell.update(2, t=config.palette_dwell_seconds / 2)
    selected, frac = dwell.update(None, t=config.palette_dwell_seconds / 2 + 0.01)
    assert selected is None
    assert frac == 0.0
    # Re-hovering the same swatch afterward must restart the timer from zero.
    _, frac_after = dwell.update(2, t=config.palette_dwell_seconds / 2 + 0.02)
    assert frac_after == 0.0

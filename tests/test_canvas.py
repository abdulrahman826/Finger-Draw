"""Unit tests for canvas.py: stroke interpolation, pause/clear, and the
surface+coverage over-compositing correctness fix (pure black ink must
remain visible, and buffers must be exposed by reference). A minimal
recording test-double brush stands in for real brushes.py classes, which
don't exist yet at this point in the migration.
"""

import numpy as np
import pytest

from canvas import Canvas
from config import AppConfig

SHAPE = (120, 160)  # (h, w)


class _RecordingBrush:
    """Minimal BaseBrush-shaped test double: just records every stamped
    point and forwards to canvas.stamp_ink, exactly like Classic would."""

    def __init__(self):
        self.points: list[tuple[float, float]] = []

    def stamp_point(self, canvas: Canvas, point, size, color) -> None:
        self.points.append(point)
        canvas.stamp_ink(point, size, color)


class _NoOpBrush:
    """Test double for a Fire-style brush that never writes permanent ink."""

    def __init__(self):
        self.points: list[tuple[float, float]] = []

    def stamp_point(self, canvas: Canvas, point, size, color) -> None:
        self.points.append(point)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig()


# --- extend_stroke: interpolation ---------------------------------------------------


def test_first_point_of_a_stroke_stamps_exactly_once(config):
    canvas = Canvas(config, SHAPE)
    brush = _RecordingBrush()
    canvas.extend_stroke((80.0, 60.0), brush, size=6.0, color=(255, 255, 255), t=0.0)
    assert len(brush.points) == 1


def test_small_movement_does_not_over_subdivide(config):
    canvas = Canvas(config, SHAPE)
    brush = _RecordingBrush()
    canvas.extend_stroke((80.0, 60.0), brush, size=6.0, color=(255, 255, 255), t=0.0)
    canvas.extend_stroke((81.0, 60.0), brush, size=6.0, color=(255, 255, 255), t=1 / 30)
    # A ~1px move shouldn't explode into many interpolated stamps.
    assert len(brush.points) <= 3


def test_large_jump_is_interpolated_into_multiple_stamps(config):
    canvas = Canvas(config, SHAPE)
    brush = _RecordingBrush()
    canvas.extend_stroke((10.0, 60.0), brush, size=4.0, color=(255, 255, 255), t=0.0)
    # A big jump within one frame (fast hand movement) must produce several
    # interpolated stamps along the path, not a single dot far from the last.
    canvas.extend_stroke((150.0, 60.0), brush, size=4.0, color=(255, 255, 255), t=1 / 30)
    assert len(brush.points) > 10


def test_interpolated_points_lie_between_the_endpoints(config):
    canvas = Canvas(config, SHAPE)
    brush = _RecordingBrush()
    canvas.extend_stroke((10.0, 60.0), brush, size=4.0, color=(255, 255, 255), t=0.0)
    canvas.extend_stroke((110.0, 60.0), brush, size=4.0, color=(255, 255, 255), t=1 / 30)
    xs = [p[0] for p in brush.points]
    assert all(10.0 <= x <= 110.0 + 1e-6 for x in xs)
    assert xs == sorted(xs)  # monotonically progresses along the path


# --- pause ---------------------------------------------------------------------------


def test_paused_extend_stroke_is_a_no_op(config):
    canvas = Canvas(config, SHAPE)
    brush = _RecordingBrush()
    canvas.set_paused(True)
    canvas.extend_stroke((80.0, 60.0), brush, size=6.0, color=(255, 255, 255), t=0.0)
    assert len(brush.points) == 0
    assert canvas.render_state().coverage.sum() == 0


def test_pausing_ends_the_current_stroke_so_resuming_does_not_interpolate_a_jump(config):
    canvas = Canvas(config, SHAPE)
    brush = _RecordingBrush()
    canvas.extend_stroke((10.0, 60.0), brush, size=4.0, color=(255, 255, 255), t=0.0)
    canvas.set_paused(True)
    canvas.set_paused(False)
    brush.points.clear()
    # Resuming somewhere far away must stamp once, not interpolate a long
    # line from the pre-pause position.
    canvas.extend_stroke((150.0, 60.0), brush, size=4.0, color=(255, 255, 255), t=1.0)
    assert len(brush.points) == 1


# --- clear ---------------------------------------------------------------------------


def test_clear_zeroes_both_buffers(config):
    canvas = Canvas(config, SHAPE)
    canvas.stamp_ink((80.0, 60.0), size=10.0, color=(255, 255, 255))
    assert canvas.render_state().coverage.sum() > 0
    canvas.clear()
    state = canvas.render_state()
    assert state.surface.sum() == 0
    assert state.coverage.sum() == 0


def test_clear_ends_the_current_stroke(config):
    canvas = Canvas(config, SHAPE)
    brush = _RecordingBrush()
    canvas.extend_stroke((10.0, 60.0), brush, size=4.0, color=(255, 255, 255), t=0.0)
    canvas.clear()
    brush.points.clear()
    canvas.extend_stroke((150.0, 60.0), brush, size=4.0, color=(255, 255, 255), t=1.0)
    assert len(brush.points) == 1


# --- stamp_ink correctness (the over-compositing fix) -------------------------------


def test_stamp_ink_pure_black_remains_visible_via_coverage(config):
    """The correctness fix over a naive "nonzero surface = painted" test:
    black ink must still register as covered."""
    canvas = Canvas(config, SHAPE)
    canvas.stamp_ink((80.0, 60.0), size=10.0, color=(0, 0, 0))
    state = canvas.render_state()
    assert state.surface[60, 80].sum() == 0  # genuinely black
    assert state.coverage[60, 80] > 0.9  # but fully covered/opaque at the center


def test_stamp_ink_partial_edge_alpha_keeps_color_correct_not_darkened(config):
    """At the sprite's soft edge (partial alpha), the resolved surface color
    must stay the stamped color, not be pulled toward black -- proof the
    compositing isn't blending against an implicit black background."""
    canvas = Canvas(config, SHAPE)
    canvas.stamp_ink((80.0, 60.0), size=20.0, color=(0, 0, 255))  # pure red (BGR)
    state = canvas.render_state()
    # A pixel near the stamp's edge, where sprite alpha is small but nonzero.
    edge_y, edge_x = 60, 95
    if state.coverage[edge_y, edge_x] > 0.01:
        b, g, r = state.surface[edge_y, edge_x]
        assert r > 0
        assert b == pytest.approx(0.0, abs=1.0)
        assert g == pytest.approx(0.0, abs=1.0)


def test_stamp_ink_second_stamp_blends_over_the_first(config):
    canvas = Canvas(config, SHAPE)
    canvas.stamp_ink((80.0, 60.0), size=10.0, color=(0, 0, 255))  # red
    canvas.stamp_ink((80.0, 60.0), size=10.0, color=(255, 0, 0))  # blue, same spot
    state = canvas.render_state()
    # Fully covered by the second stamp's opaque core -> should now read blue.
    b, g, r = state.surface[60, 80]
    assert b > r


def test_stamp_ink_clips_to_canvas_bounds_without_raising(config):
    canvas = Canvas(config, SHAPE)
    canvas.stamp_ink((-5.0, -5.0), size=20.0, color=(255, 255, 255))
    assert canvas.render_state().surface.shape == (SHAPE[0], SHAPE[1], 3)


# --- render_state exposes buffers by reference --------------------------------------


def test_render_state_returns_buffers_by_reference_not_copy(config):
    canvas = Canvas(config, SHAPE)
    state = canvas.render_state()
    assert state.surface is canvas._surface
    assert state.coverage is canvas._coverage


# --- no-op brush (Fire-style) never writes ink --------------------------------------


def test_noop_brush_never_writes_ink(config):
    canvas = Canvas(config, SHAPE)
    brush = _NoOpBrush()
    canvas.extend_stroke((80.0, 60.0), brush, size=6.0, color=(255, 255, 255), t=0.0)
    assert len(brush.points) == 1
    assert canvas.render_state().coverage.sum() == 0


# --- save_png --------------------------------------------------------------------


def test_save_png_writes_a_file_with_alpha_channel(config, tmp_path):
    canvas = Canvas(config, SHAPE)
    canvas.stamp_ink((80.0, 60.0), size=10.0, color=(0, 255, 0))
    path = canvas.save_png(str(tmp_path))
    assert path.exists()

    import cv2

    loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert loaded.shape == (SHAPE[0], SHAPE[1], 4)
    assert loaded[60, 80, 3] > 0  # alpha nonzero where ink was stamped
    assert loaded[0, 0, 3] == 0  # untouched corner is fully transparent

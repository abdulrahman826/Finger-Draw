"""Unit tests for brushes/fire.py -- pure numpy/cv2, no camera/MediaPipe."""

import numpy as np
import pytest

from brushes.fire import FireBrush
from canvas import Canvas
from config import AppConfig

SHAPE = (120, 160)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig()


def test_stamp_point_never_writes_ink(config):
    canvas = Canvas(config, SHAPE)
    brush = FireBrush(config)
    brush.stamp_point(canvas, (80.0, 60.0), size=8.0, color=(0, 165, 255))
    assert canvas.render_state().coverage.sum() == 0


def test_drawing_spawns_particles(config):
    brush = FireBrush(config)
    t = 0.0
    for _ in range(5):
        t += 0.1  # large dt so spawn accumulators clear the 1-particle threshold
        brush.update(dt=0.1, t=t, tip_pos=(80.0, 60.0), is_drawing=True)
    layers = brush.get_particle_render_data()
    flame_data, embers_data, smoke_data = (d for d, _ in layers)
    assert flame_data.pos.shape[0] > 0
    assert smoke_data.pos.shape[0] > 0


def test_particle_render_data_has_expected_blend_modes(config):
    brush = FireBrush(config)
    layers = brush.get_particle_render_data()
    modes = [mode for _, mode in layers]
    assert modes == ["additive", "additive", "alpha"]


def test_trail_keeps_fading_after_drawing_stops_rather_than_snapping_off(config):
    brush = FireBrush(config)
    t = 0.0
    for _ in range(5):
        t += 0.1
        brush.update(dt=0.1, t=t, tip_pos=(80.0, 60.0), is_drawing=True)
    flame_data, _, _ = (d for d, _ in brush.get_particle_render_data())
    count_while_drawing = flame_data.pos.shape[0]
    assert count_while_drawing > 0

    # Stop drawing -- particles should still be present and continue aging
    # (not vanish instantly), then eventually cull out.
    t += 0.05
    brush.update(dt=0.05, t=t, tip_pos=None, is_drawing=False)
    flame_data, _, _ = (d for d, _ in brush.get_particle_render_data())
    assert flame_data.pos.shape[0] > 0  # still fading, not gone yet

    for _ in range(20):
        t += 0.1
        brush.update(dt=0.1, t=t, tip_pos=None, is_drawing=False)
    flame_data, _, _ = (d for d, _ in brush.get_particle_render_data())
    assert flame_data.pos.shape[0] == 0  # long enough for every particle to die out


def test_no_new_particles_spawn_while_not_drawing(config):
    brush = FireBrush(config)
    brush.update(dt=0.1, t=0.1, tip_pos=(80.0, 60.0), is_drawing=False)
    flame_data, _, smoke_data = (d for d, _ in brush.get_particle_render_data())
    assert flame_data.pos.shape[0] == 0
    assert smoke_data.pos.shape[0] == 0


def test_flame_alpha_is_flicker_modulated_within_bounds(config):
    brush = FireBrush(config)
    t = 0.0
    for _ in range(5):
        t += 0.1
        brush.update(dt=0.1, t=t, tip_pos=(80.0, 60.0), is_drawing=True)
    flame_data, _, _ = (d for d, _ in brush.get_particle_render_data())
    assert np.all(flame_data.alpha >= 0.0)
    assert np.all(flame_data.alpha <= 1.0)


def test_icon_is_cached_and_has_opaque_pixels(config):
    brush = FireBrush(config)
    first = brush.icon(28)
    second = brush.icon(28)
    assert first is second
    assert first.shape == (28, 28, 4)
    assert np.any(first[:, :, 3] > 0)

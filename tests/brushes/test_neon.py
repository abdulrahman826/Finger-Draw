"""Unit tests for brushes/neon.py -- pure numpy/cv2, no camera/MediaPipe."""

import numpy as np
import pytest

from brushes.neon import NeonBrush
from canvas import Canvas
from config import AppConfig

SHAPE = (120, 160)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig(frame_height=SHAPE[0], frame_width=SHAPE[1])


def test_stamp_point_writes_persistent_core_ink(config):
    canvas = Canvas(config, SHAPE)
    brush = NeonBrush(config)
    brush.stamp_point(canvas, (80.0, 60.0), size=8.0, color=(255, 0, 180))
    state = canvas.render_state()
    assert state.coverage[60, 80] > 0.0


def test_stamp_point_feeds_the_glow_trail(config):
    canvas = Canvas(config, SHAPE)
    brush = NeonBrush(config)
    before = brush.get_glow_layer(SHAPE).sum()
    brush.stamp_point(canvas, (80.0, 60.0), size=8.0, color=(255, 0, 180))
    after = brush.get_glow_layer(SHAPE).sum()
    assert after > before


def test_update_decays_the_trail_even_when_not_drawing(config):
    brush = NeonBrush(config)
    canvas = Canvas(config, SHAPE)
    brush.stamp_point(canvas, (80.0, 60.0), size=8.0, color=(255, 0, 180))
    first = brush.get_glow_layer(SHAPE).sum()
    for _ in range(10):
        brush.update(dt=1 / 30, t=0.0, tip_pos=None, is_drawing=False)
    after = brush.get_glow_layer(SHAPE).sum()
    assert 0 <= after < first


def test_on_selected_resets_the_trail(config):
    brush = NeonBrush(config)
    canvas = Canvas(config, SHAPE)
    brush.stamp_point(canvas, (80.0, 60.0), size=8.0, color=(255, 0, 180))
    assert brush.get_glow_layer(SHAPE).sum() > 0
    brush.on_selected()
    assert brush.get_glow_layer(SHAPE).sum() == 0


def test_no_transient_particles(config):
    brush = NeonBrush(config)
    assert brush.get_particle_render_data() == []


def test_icon_is_cached_and_has_opaque_pixels(config):
    brush = NeonBrush(config)
    first = brush.icon(28)
    second = brush.icon(28)
    assert first is second
    assert first.shape == (28, 28, 4)
    assert np.any(first[:, :, 3] > 0)

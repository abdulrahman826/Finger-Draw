"""Unit tests for brushes/classic.py -- pure numpy/cv2, no camera/MediaPipe."""

import numpy as np
import pytest

from brushes.classic import ClassicBrush
from canvas import Canvas
from config import AppConfig

SHAPE = (120, 160)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig()


def test_stamp_point_writes_persistent_ink(config):
    canvas = Canvas(config, SHAPE)
    brush = ClassicBrush(config)
    brush.stamp_point(canvas, (80.0, 60.0), size=8.0, color=(0, 0, 255))
    state = canvas.render_state()
    assert state.coverage[60, 80] > 0.0
    assert state.surface[60, 80, 2] > 0  # red channel


def test_update_is_a_no_op_and_does_not_raise(config):
    brush = ClassicBrush(config)
    brush.update(dt=1 / 30, t=0.0, tip_pos=(80.0, 60.0), is_drawing=True)
    brush.update(dt=1 / 30, t=1 / 30, tip_pos=None, is_drawing=False)  # must not raise either


def test_no_transient_particles_or_glow(config):
    brush = ClassicBrush(config)
    assert brush.get_particle_render_data() == []
    assert brush.get_glow_layer(SHAPE) is None


def test_icon_is_cached_across_calls_at_the_same_size(config):
    brush = ClassicBrush(config)
    first = brush.icon(28)
    second = brush.icon(28)
    assert first is second


def test_icon_regenerates_at_a_different_size(config):
    brush = ClassicBrush(config)
    small = brush.icon(16)
    large = brush.icon(32)
    assert small.shape == (16, 16, 4)
    assert large.shape == (32, 32, 4)


def test_icon_has_opaque_center_and_transparent_corner(config):
    brush = ClassicBrush(config)
    icon = brush.icon(28)
    center = 14
    assert icon[center, center, 3] > 0
    assert icon[0, 0, 3] == 0


def test_on_selected_default_does_not_raise(config):
    ClassicBrush(config).on_selected()

"""Unit tests for renderer.py's compositing order. Boundary/shape checks
only, consistent with this repo's existing pattern (test_effects.py) of not
unit-testing pixel-perfect rendering -- no camera/MediaPipe involved.
"""

import numpy as np
import pytest

from canvas import CanvasRenderState
from config import AppConfig
from particles.particle import ParticleRenderData
from renderer import Renderer

SHAPE = (120, 160)  # (h, w)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig()


def _blank_canvas_state() -> CanvasRenderState:
    return CanvasRenderState(
        surface=np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32),
        coverage=np.zeros(SHAPE, dtype=np.float32),
    )


def _particle(x=80.0, y=60.0, radius=10.0, color=(255.0, 255.0, 255.0), alpha=1.0) -> ParticleRenderData:
    return ParticleRenderData(
        pos=np.array([[x, y]], dtype=np.float32),
        radius=np.array([radius], dtype=np.float32),
        color=np.array([color], dtype=np.float32),
        alpha=np.array([alpha], dtype=np.float32),
        rotation=np.zeros(1, dtype=np.float32),
    )


def test_render_with_nothing_extra_returns_the_camera_frame_shape(config):
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    renderer = Renderer(config)
    result = renderer.render(frame, _blank_canvas_state(), particle_layers=[], glow_layer=None)
    assert result.shape == frame.shape
    assert result.dtype == np.uint8


def test_blank_canvas_leaves_camera_frame_unchanged(config):
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    renderer = Renderer(config)
    result = renderer.render(frame, _blank_canvas_state(), particle_layers=[], glow_layer=None)
    assert np.array_equal(result, frame)


def test_painted_pixel_shows_canvas_color_instead_of_camera(config):
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    surface = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    coverage = np.zeros(SHAPE, dtype=np.float32)
    surface[60, 80] = (0, 0, 255)  # pure red
    coverage[60, 80] = 1.0
    state = CanvasRenderState(surface=surface, coverage=coverage)

    renderer = Renderer(config)
    result = renderer.render(frame, state, particle_layers=[], glow_layer=None)
    assert tuple(result[60, 80]) == (0, 0, 255)
    assert tuple(result[0, 0]) == (100, 100, 100)  # untouched elsewhere


def test_partial_coverage_blends_canvas_and_camera(config):
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    surface = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    coverage = np.zeros(SHAPE, dtype=np.float32)
    surface[60, 80] = (0, 0, 255)
    coverage[60, 80] = 0.5
    state = CanvasRenderState(surface=surface, coverage=coverage)

    renderer = Renderer(config)
    result = renderer.render(frame, state, particle_layers=[], glow_layer=None)
    # Halfway between camera (100,100,100) and ink (0,0,255).
    assert result[60, 80, 2] == pytest.approx(177, abs=2)
    assert result[60, 80, 0] == pytest.approx(50, abs=2)


def test_additive_particle_layer_brightens_the_region(config):
    frame = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.uint8)
    renderer = Renderer(config)
    result = renderer.render(
        frame, _blank_canvas_state(), particle_layers=[(_particle(), "additive")], glow_layer=None
    )
    assert result[60, 80].sum() > 0


def test_alpha_particle_layer_blends_toward_smoke_color(config):
    frame = np.full((SHAPE[0], SHAPE[1], 3), 200, dtype=np.uint8)
    renderer = Renderer(config)
    result = renderer.render(
        frame, _blank_canvas_state(),
        particle_layers=[(_particle(color=(90, 90, 90)), "alpha")],
        glow_layer=None,
    )
    assert result[60, 80].mean() < 200


def test_glow_layer_none_leaves_particle_composite_untouched(config):
    frame = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.uint8)
    renderer = Renderer(config)
    without_glow = renderer.render(
        frame, _blank_canvas_state(), particle_layers=[(_particle(), "additive")], glow_layer=None
    )
    with_zero_glow = renderer.render(
        frame, _blank_canvas_state(), particle_layers=[(_particle(), "additive")],
        glow_layer=np.zeros(SHAPE, dtype=np.float32),
    )
    assert np.array_equal(without_glow, with_zero_glow)


def test_glow_layer_brightens_output(config):
    frame = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.uint8)
    glow = np.zeros(SHAPE, dtype=np.float32)
    glow[60, 80] = 300.0
    renderer = Renderer(config)
    result = renderer.render(frame, _blank_canvas_state(), particle_layers=[], glow_layer=glow)
    assert result[60, 80].sum() > 0

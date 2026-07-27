"""Unit tests for effects.py's cached-sprite particle stamping and
compositing. Boundary checks only (shape/dtype/no-raise/brighter-than-
background) -- consistent with this repo's existing pattern of not unit-
testing pixel-perfect rendering.
"""

import numpy as np
import pytest

from effects import (
    SOFT_SPRITE,
    MotionBlurAccumulator,
    apply_bloom,
    blend_flat_rect,
    composite_alpha,
    finalize_canvas,
    stamp_particles,
    stamp_particles_into,
)
from particles.particle import ParticleRenderData

SHAPE = (120, 160)  # (h, w)


def _particle(x=80.0, y=60.0, radius=15.0, color=(255.0, 255.0, 255.0), alpha=1.0) -> ParticleRenderData:
    return ParticleRenderData(
        pos=np.array([[x, y]], dtype=np.float32),
        radius=np.array([radius], dtype=np.float32),
        color=np.array([color], dtype=np.float32),
        alpha=np.array([alpha], dtype=np.float32),
        rotation=np.zeros(1, dtype=np.float32),
    )


def _empty_particles() -> ParticleRenderData:
    return ParticleRenderData(
        pos=np.zeros((0, 2), dtype=np.float32),
        radius=np.zeros(0, dtype=np.float32),
        color=np.zeros((0, 3), dtype=np.float32),
        alpha=np.zeros(0, dtype=np.float32),
        rotation=np.zeros(0, dtype=np.float32),
    )


# --- cached sprite -----------------------------------------------------------------


def test_soft_sprite_is_cached_at_module_load_and_normalized():
    assert SOFT_SPRITE.shape == (64, 64)
    assert SOFT_SPRITE.max() <= 1.0 + 1e-6
    assert SOFT_SPRITE.min() >= 0.0
    # Soft, not a hard-edged circle: center brighter than a point partway to the edge.
    center = SOFT_SPRITE.shape[0] // 2
    assert SOFT_SPRITE[center, center] > SOFT_SPRITE[center, center + 10]


# --- stamp_particles_into / stamp_particles ----------------------------------------


def test_stamp_particles_into_brightens_the_particle_region():
    canvas = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    stamp_particles_into(canvas, _particle())
    assert canvas[60, 80].sum() > 0
    assert canvas[0, 0].sum() == 0  # far corner untouched


def test_stamp_particles_into_accumulates_additively_across_calls():
    canvas = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    stamp_particles_into(canvas, _particle())
    once = canvas[60, 80].copy()
    stamp_particles_into(canvas, _particle())
    twice = canvas[60, 80].copy()
    assert twice.sum() > once.sum()


def test_stamp_particles_into_skips_zero_alpha_or_zero_radius():
    canvas = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    stamp_particles_into(canvas, _particle(alpha=0.0))
    stamp_particles_into(canvas, _particle(radius=0.0))
    assert canvas.sum() == 0


def test_stamp_particles_into_handles_empty_input():
    canvas = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    stamp_particles_into(canvas, _empty_particles())
    assert canvas.sum() == 0


def test_stamp_particles_returns_fresh_layer_shape_and_dtype():
    layer = stamp_particles(SHAPE, _particle())
    assert layer.shape == (SHAPE[0], SHAPE[1], 3)
    assert layer.dtype == np.float32
    assert layer[60, 80].sum() > 0


def test_stamp_particles_clips_to_canvas_bounds_without_raising():
    # Particle centered off the top-left corner -- must not raise/index-error.
    layer = stamp_particles(SHAPE, _particle(x=-5.0, y=-5.0, radius=20.0))
    assert layer.shape == (SHAPE[0], SHAPE[1], 3)


# --- composite_alpha / finalize_canvas ----------------------------------------------


def test_composite_alpha_shape_and_dtype():
    base = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    mask = np.full((SHAPE[0], SHAPE[1], 3), 255.0, dtype=np.float32)
    result = composite_alpha(base, (0, 0, 0), alpha=0.5, mask_layer=mask)
    assert result.shape == base.shape
    assert result.dtype == np.uint8


def test_composite_alpha_moves_base_toward_color_where_mask_is_dense():
    base = np.full((SHAPE[0], SHAPE[1], 3), 200, dtype=np.uint8)
    mask = np.full((SHAPE[0], SHAPE[1], 3), 255.0, dtype=np.float32)
    result = composite_alpha(base, (0, 0, 0), alpha=0.5, mask_layer=mask)
    assert result[0, 0].mean() < 200


def test_composite_alpha_leaves_base_untouched_where_mask_is_empty():
    base = np.full((SHAPE[0], SHAPE[1], 3), 200, dtype=np.uint8)
    mask = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    result = composite_alpha(base, (0, 0, 0), alpha=0.5, mask_layer=mask)
    assert np.array_equal(result, base)


def test_finalize_canvas_clips_and_casts():
    canvas = np.array([[[-10.0, 300.0, 128.0]]], dtype=np.float32)
    result = finalize_canvas(canvas)
    assert result.dtype == np.uint8
    assert tuple(result[0, 0]) == (0, 255, 128)


# --- blend_flat_rect ---------------------------------------------------------------


def test_blend_flat_rect_moves_region_toward_color():
    frame = np.full((SHAPE[0], SHAPE[1], 3), 200, dtype=np.uint8)
    blend_flat_rect(frame, (10, 10, 50, 30), (0, 0, 0), alpha=0.5)
    assert frame[20, 30].mean() < 200
    assert tuple(frame[0, 0]) == (200, 200, 200)  # outside the rect, untouched


def test_blend_flat_rect_clips_to_frame_bounds_without_raising():
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    blend_flat_rect(frame, (-20, -20, 20, 20), (255, 255, 255), alpha=1.0)
    assert frame.shape == (SHAPE[0], SHAPE[1], 3)


def test_blend_flat_rect_degenerate_rect_is_a_no_op():
    frame = np.full((SHAPE[0], SHAPE[1], 3), 100, dtype=np.uint8)
    before = frame.copy()
    blend_flat_rect(frame, (50, 50, 50, 80), (0, 0, 0), alpha=1.0)  # zero width
    assert np.array_equal(frame, before)


# --- apply_bloom ---------------------------------------------------------------------


def test_apply_bloom_zero_glow_leaves_base_unchanged():
    base = np.full((SHAPE[0], SHAPE[1], 3), 50, dtype=np.uint8)
    glow = np.zeros(SHAPE, dtype=np.float32)
    result = apply_bloom(base, glow, intensity=1.0)
    assert np.array_equal(result, base)


def test_apply_bloom_bright_spot_spreads_outward():
    base = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.uint8)
    glow = np.zeros(SHAPE, dtype=np.float32)
    glow[60, 80] = 500.0
    result = apply_bloom(base, glow, intensity=1.0)
    # A few pixels away from the exact bright point should still pick up
    # some bloom -- that's the point of blurring/spreading it.
    assert result[65, 85].sum() > 0
    assert result.dtype == np.uint8


def test_apply_bloom_accepts_3channel_glow_source():
    base = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.uint8)
    glow = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    glow[60, 80] = (0.0, 0.0, 500.0)
    result = apply_bloom(base, glow, intensity=1.0)
    assert result.shape == (SHAPE[0], SHAPE[1], 3)
    assert result[60, 80].sum() > 0


# --- MotionBlurAccumulator ----------------------------------------------------------


def test_motion_blur_accumulator_submit_brightens_region():
    acc = MotionBlurAccumulator(SHAPE, decay=0.85)
    acc.submit((80.0, 60.0), size=10.0, color=(255.0, 255.0, 255.0))
    assert acc.get()[60, 80].sum() > 0


def test_motion_blur_accumulator_decay_step_fades_toward_zero():
    acc = MotionBlurAccumulator(SHAPE, decay=0.5)
    acc.submit((80.0, 60.0), size=10.0, color=(255.0, 255.0, 255.0))
    first = acc.get()[60, 80].sum()
    acc.decay_step()
    second = acc.get()[60, 80].sum()
    assert second < first
    assert second == pytest.approx(first * 0.5, rel=1e-4)


def test_motion_blur_accumulator_repeated_submission_does_not_runaway_brighten():
    acc = MotionBlurAccumulator(SHAPE, decay=0.85)
    for _ in range(200):
        acc.submit((80.0, 60.0), size=10.0, color=(255.0, 255.0, 255.0))
        acc.decay_step()
    # Should settle to a steady-state value, not grow unbounded.
    assert acc.get()[60, 80].max() < 255.0 * 20


def test_motion_blur_accumulator_reset_clears_buffer():
    acc = MotionBlurAccumulator(SHAPE, decay=0.85)
    acc.submit((80.0, 60.0), size=10.0, color=(255.0, 255.0, 255.0))
    acc.reset()
    assert acc.get().sum() == 0

"""Unit tests for the pure helpers in utils.py: smoothing filters and the
small math/geometry functions used across particles/, effects.py,
gesture_detector.py, and canvas.py.
"""

import numpy as np
import pytest

from utils import (
    EMAAxis,
    EMAFilter,
    OneEuroAxis,
    OneEuroFilter,
    Turbulence,
    clamp,
    distance_to_energy,
    flicker_factor,
    hand_span,
    inverse_lerp,
    lerp,
    lerp_color,
    midpoint,
    normalized_distance,
    pulse_factor,
    random_directions,
    sample_palette,
)

# --- OneEuroFilter / OneEuroAxis / EMAFilter ------------------------------------


def test_one_euro_first_sample_passes_through():
    f = OneEuroFilter()
    x, y = f.filter(10.0, 20.0, 0.0)
    assert (x, y) == (10.0, 20.0)


def test_one_euro_smooths_a_jittery_stationary_signal():
    """Hand held nearly still but with small per-frame noise: the filtered
    output should vary much less than the raw noisy input."""
    f = OneEuroFilter(min_cutoff=1.0, beta=0.4)
    raw = [100.0, 102.0, 98.0, 101.0, 99.0, 103.0, 97.0, 100.0]
    t = 0.0
    outputs = []
    for x in raw:
        t += 1 / 30
        outputs.append(f.filter(x, 0.0, t)[0])

    raw_range = max(raw) - min(raw)
    out_range = max(outputs) - min(outputs)
    assert out_range < raw_range


def test_one_euro_tracks_a_fast_consistent_move_with_low_lag():
    """A steady fast sweep should end up close to the true final position
    (the adaptive cutoff should open up rather than lag far behind)."""
    f = OneEuroFilter(min_cutoff=1.0, beta=0.4)
    t = 0.0
    final = None
    for i in range(60):
        t += 1 / 30
        final = f.filter(float(i * 20), 0.0, t)[0]
    assert final is not None
    assert final > 1000  # should have mostly caught up to the true value (~1180)


def test_one_euro_reset_clears_state():
    f = OneEuroFilter()
    f.filter(50.0, 50.0, 0.0)
    f.filter(60.0, 60.0, 1 / 30)
    f.reset()
    # After reset, behaves like a fresh filter: first sample passes through.
    x, y = f.filter(5.0, 5.0, 100.0)
    assert (x, y) == (5.0, 5.0)


def test_one_euro_axis_usable_directly_as_a_scalar_filter():
    """OneEuroAxis is public (not just OneEuroFilter's internal building
    block) -- it's a general-purpose scalar smoothing filter in its own
    right, independent of any particular caller."""
    f = OneEuroAxis(min_cutoff=1.0, beta=0.4, d_cutoff=1.0)
    assert f(5.0, 0.0) == 5.0
    second = f(5.5, 1 / 30)
    assert 5.0 < second <= 5.5


def test_ema_first_sample_passes_through():
    f = EMAFilter(alpha=0.4)
    assert f.filter(10.0, 20.0, 0.0) == (10.0, 20.0)


def test_ema_converges_toward_a_held_value():
    f = EMAFilter(alpha=0.4)
    f.filter(0.0, 0.0, 0.0)
    last = None
    for i in range(1, 30):
        last = f.filter(100.0, 100.0, float(i))
    assert last[0] > 99.0
    assert last[1] > 99.0


def test_ema_reset_clears_state():
    f = EMAFilter(alpha=0.4)
    f.filter(50.0, 50.0, 0.0)
    f.reset()
    assert f.filter(5.0, 5.0, 1.0) == (5.0, 5.0)


def test_ema_axis_usable_directly_as_a_scalar_filter():
    """EMAAxis is the scalar counterpart to EMAFilter, the same way
    OneEuroAxis is to OneEuroFilter -- a general-purpose scalar smoothing
    filter in its own right, independent of any particular caller."""
    f = EMAAxis(alpha=0.4)
    assert f(5.0) == 5.0
    second = f(10.0)
    assert 5.0 < second < 10.0


def test_ema_axis_converges_toward_a_held_value():
    f = EMAAxis(alpha=0.4)
    f(0.0)
    last = None
    for _ in range(1, 30):
        last = f(100.0)
    assert last > 99.0


def test_ema_axis_reset_clears_state():
    f = EMAAxis(alpha=0.4)
    f(50.0)
    f.reset()
    assert f(5.0) == 5.0


# --- lerp / clamp / inverse_lerp -------------------------------------------------


def test_lerp_midpoint():
    assert lerp(0.0, 10.0, 0.5) == pytest.approx(5.0)


def test_lerp_extrapolates_outside_0_1():
    assert lerp(0.0, 10.0, 1.5) == pytest.approx(15.0)


def test_clamp_within_range_unchanged():
    assert clamp(5.0, 0.0, 10.0) == 5.0


def test_clamp_outside_range_is_clamped():
    assert clamp(-1.0, 0.0, 10.0) == 0.0
    assert clamp(11.0, 0.0, 10.0) == 10.0


def test_inverse_lerp_is_lerp_inverse():
    assert inverse_lerp(0.0, 10.0, 2.5) == pytest.approx(0.25)


def test_inverse_lerp_clamps_outside_range():
    assert inverse_lerp(0.0, 10.0, -5.0) == 0.0
    assert inverse_lerp(0.0, 10.0, 50.0) == 1.0


def test_inverse_lerp_degenerate_equal_bounds():
    assert inverse_lerp(5.0, 5.0, 5.0) == 0.0


# --- hand_span / normalized_distance / midpoint -----------------------------------


def _landmarks(overrides: dict[int, tuple[float, float]]) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float32)
    for idx, (x, y) in overrides.items():
        lm[idx] = [x, y, 0.0]
    return lm


def test_hand_span_measures_distance_between_two_landmarks():
    lm = _landmarks({5: (0.0, 0.0), 17: (3.0, 4.0)})
    assert hand_span(lm, 5, 17) == pytest.approx(5.0)


def test_hand_span_never_returns_zero():
    lm = _landmarks({5: (1.0, 1.0), 17: (1.0, 1.0)})
    assert hand_span(lm, 5, 17) > 0.0


def test_normalized_distance_scales_by_span():
    lm = _landmarks({4: (0.0, 0.0), 8: (2.0, 0.0)})
    assert normalized_distance(lm, 4, 8, span=2.0) == pytest.approx(1.0)


def test_midpoint_of_two_points():
    a = np.array([0.0, 0.0])
    b = np.array([2.0, 4.0])
    result = midpoint(a, b)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(2.0)


# --- distance_to_energy -------------------------------------------------------------


def test_distance_to_energy_near_gives_full_energy():
    assert distance_to_energy(0.15, near=0.15, far=1.4) == pytest.approx(1.0)


def test_distance_to_energy_far_gives_zero_energy():
    assert distance_to_energy(1.4, near=0.15, far=1.4) == pytest.approx(0.0)


def test_distance_to_energy_midpoint_gives_half_energy():
    assert distance_to_energy(0.775, near=0.15, far=1.4) == pytest.approx(0.5, abs=1e-6)


def test_distance_to_energy_closer_than_near_still_clamped_to_one():
    assert distance_to_energy(0.0, near=0.15, far=1.4) == pytest.approx(1.0)


# --- lerp_color / random_directions ------------------------------------------------


def test_lerp_color_endpoints():
    c0 = (0, 0, 0)
    c1 = (100, 200, 255)
    assert lerp_color(c0, c1, 0.0) == c0
    assert lerp_color(c0, c1, 1.0) == c1


def test_random_directions_returns_unit_vectors_within_spread():
    # base_angle_deg=0 keeps the sampled range (-15..15) within arctan2's
    # principal branch, so no angle-wraparound handling is needed here.
    rng = np.random.default_rng(42)
    dirs = random_directions(rng, n=200, base_angle_deg=0.0, spread_deg=15.0)
    assert dirs.shape == (200, 2)
    norms = np.linalg.norm(dirs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    angles = np.rad2deg(np.arctan2(dirs[:, 1], dirs[:, 0]))
    assert np.all(np.abs(angles) <= 15.0 + 1e-6)


# --- sample_palette ---------------------------------------------------------------


def test_sample_palette_endpoints_match_first_and_last_stop():
    stops = np.array([[0.0, 0.0, 0.0], [100.0, 150.0, 200.0], [255.0, 255.0, 255.0]], dtype=np.float32)
    result = sample_palette(stops, np.array([0.0, 1.0], dtype=np.float32))
    assert np.allclose(result[0], stops[0])
    assert np.allclose(result[1], stops[-1])


def test_sample_palette_midpoint_lands_on_middle_stop():
    stops = np.array([[0.0, 0.0, 0.0], [100.0, 150.0, 200.0], [255.0, 255.0, 255.0]], dtype=np.float32)
    result = sample_palette(stops, np.array([0.5], dtype=np.float32))
    assert np.allclose(result[0], stops[1], atol=1.0)


def test_sample_palette_clamps_out_of_range_t():
    stops = np.array([[0.0, 0.0, 0.0], [255.0, 255.0, 255.0]], dtype=np.float32)
    result = sample_palette(stops, np.array([-1.0, 2.0], dtype=np.float32))
    assert np.allclose(result[0], stops[0])
    assert np.allclose(result[1], stops[-1])


# --- flicker_factor / pulse_factor -------------------------------------------------


def test_flicker_factor_is_deterministic_for_the_same_t():
    a = flicker_factor(1.23, frequency=8.0, amplitude=0.12)
    b = flicker_factor(1.23, frequency=8.0, amplitude=0.12)
    assert a == b


def test_flicker_factor_stays_within_amplitude_bounds():
    for t in np.linspace(0, 5, 200):
        value = flicker_factor(float(t), frequency=8.0, amplitude=0.12)
        assert 1.0 - 0.12 - 1e-6 <= value <= 1.0 + 0.12 + 1e-6


def test_pulse_factor_oscillates_around_base():
    values = [pulse_factor(t, frequency=1.0, amplitude=0.2, base=1.0) for t in np.linspace(0, 1, 100)]
    assert max(values) > 1.0
    assert min(values) < 1.0


def test_pulse_factor_is_periodic():
    a = pulse_factor(0.1, frequency=2.0, amplitude=0.15)
    b = pulse_factor(0.1 + 1 / 2.0, frequency=2.0, amplitude=0.15)  # one full period later
    assert a == pytest.approx(b, abs=1e-9)


# --- Turbulence ----------------------------------------------------------------------


def test_turbulence_is_deterministic_for_the_same_seed_and_t():
    turb = Turbulence(seed=42)
    seed = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    a = turb.sample(seed, t=0.5)
    b = turb.sample(seed, t=0.5)
    assert np.array_equal(a, b)


def test_turbulence_stays_roughly_bounded():
    turb = Turbulence(seed=0)
    seed = np.linspace(0, 1000, 500).astype(np.float32)
    for t in np.linspace(0, 10, 20):
        values = turb.sample(seed, float(t))
        assert np.all(values >= -1.01)
        assert np.all(values <= 1.01)


def test_turbulence_varies_across_particles_at_the_same_t():
    """Different per-particle seeds should not all produce identical noise
    at the same instant -- otherwise every particle would flicker in
    lockstep instead of independently."""
    turb = Turbulence(seed=0)
    seed = np.array([1.0, 500.0, 999.0], dtype=np.float32)
    values = turb.sample(seed, t=1.0)
    assert not np.allclose(values[0], values[1])


def test_turbulence_two_independent_seeds_differ():
    seed = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    a = Turbulence(seed=1).sample(seed, t=0.5)
    b = Turbulence(seed=2).sample(seed, t=0.5)
    assert not np.allclose(a, b)

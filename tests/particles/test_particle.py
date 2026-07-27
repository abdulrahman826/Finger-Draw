"""Unit tests for particles/emitter.py's spawn/update/cull lifecycle. Pure
numpy logic -- no camera, cv2, or mediapipe involved.
"""

import numpy as np
import pytest

from particles.emitter import EmitterProfile, ParticleEmitter
from particles.particle import ParticleArrays


def _profile(**overrides) -> EmitterProfile:
    defaults = dict(
        spawn_rate=10.0,
        count_max=100,
        lifetime_range=(1.0, 1.0),
        speed_range=(0.0, 0.0),
        size_range=(5.0, 5.0),
        size_growth_range=(0.0, 0.0),
        base_angle_deg=0.0,
        spread_angle_deg=0.0,
        color_stops=((255, 255, 255), (0, 0, 0)),
        drag=0.0,
        buoyancy=0.0,
    )
    defaults.update(overrides)
    return EmitterProfile(**defaults)


# --- spawn ---------------------------------------------------------------------


def test_spawn_adds_particles_at_the_configured_rate():
    emitter = ParticleEmitter(_profile(spawn_rate=10.0), rng=np.random.default_rng(0))
    emitter.spawn(origin=(0.0, 0.0), dt=1.0, energy=1.0)
    assert emitter.count == 10


def test_spawn_scales_with_energy():
    emitter = ParticleEmitter(_profile(spawn_rate=10.0), rng=np.random.default_rng(0))
    emitter.spawn(origin=(0.0, 0.0), dt=1.0, energy=0.5)
    assert emitter.count == 5


def test_spawn_does_nothing_at_zero_energy():
    emitter = ParticleEmitter(_profile(spawn_rate=10.0), rng=np.random.default_rng(0))
    emitter.spawn(origin=(0.0, 0.0), dt=1.0, energy=0.0)
    assert emitter.count == 0


def test_spawn_never_exceeds_count_max():
    emitter = ParticleEmitter(_profile(spawn_rate=1000.0, count_max=25), rng=np.random.default_rng(0))
    emitter.spawn(origin=(0.0, 0.0), dt=1.0, energy=1.0)
    assert emitter.count == 25
    # Spawning again while already at the cap must not push past it.
    emitter.spawn(origin=(0.0, 0.0), dt=1.0, energy=1.0)
    assert emitter.count == 25


def test_spawn_accumulates_fractional_particles_across_frames():
    """spawn_rate * dt below 1 shouldn't round to zero forever -- the
    remainder must carry over and eventually produce a particle."""
    emitter = ParticleEmitter(_profile(spawn_rate=10.0), rng=np.random.default_rng(0))
    total_dt = 0.0
    for _ in range(3):
        dt = 0.03  # 10 * 0.03 = 0.3 particles/frame
        emitter.spawn(origin=(0.0, 0.0), dt=dt, energy=1.0)
        total_dt += dt
    # 3 frames * 0.3 = 0.9 -- not yet a whole particle.
    assert emitter.count == 0
    emitter.spawn(origin=(0.0, 0.0), dt=0.03, energy=1.0)
    # Now at 1.2 accumulated -- exactly one particle spawned.
    assert emitter.count == 1


def test_burst_spawns_immediately_bypassing_the_rate_accumulator():
    emitter = ParticleEmitter(_profile(spawn_rate=0.0), rng=np.random.default_rng(0))
    emitter.burst(origin=(0.0, 0.0), n=5)
    assert emitter.count == 5


def test_burst_never_exceeds_count_max():
    emitter = ParticleEmitter(_profile(count_max=3), rng=np.random.default_rng(0))
    emitter.burst(origin=(0.0, 0.0), n=10)
    assert emitter.count == 3


# --- update: physics + culling --------------------------------------------------


def _single_particle_emitter(
    vel=(0.0, 0.0), accel=(0.0, 0.0), lifetime=1.0, age=0.0, size=5.0, size_growth=0.0,
    rotation=0.0, angular_velocity=0.0,
) -> ParticleEmitter:
    emitter = ParticleEmitter(_profile())
    emitter._arrays = ParticleArrays(
        pos=np.array([[0.0, 0.0]], dtype=np.float32),
        vel=np.array([vel], dtype=np.float32),
        accel=np.array([accel], dtype=np.float32),
        age=np.array([age], dtype=np.float32),
        lifetime=np.array([lifetime], dtype=np.float32),
        size=np.array([size], dtype=np.float32),
        size_growth=np.array([size_growth], dtype=np.float32),
        color=np.array([[255.0, 255.0, 255.0]], dtype=np.float32),
        fade_in=np.array([0.1], dtype=np.float32),
        fade_out=np.array([0.3], dtype=np.float32),
        rotation=np.array([rotation], dtype=np.float32),
        angular_velocity=np.array([angular_velocity], dtype=np.float32),
    )
    return emitter


def test_update_integrates_position_by_velocity_times_dt():
    emitter = _single_particle_emitter(vel=(10.0, -5.0), lifetime=10.0)
    emitter.update(dt=0.5)
    pos = emitter._arrays.pos[0]
    assert pos[0] == pytest.approx(5.0)
    assert pos[1] == pytest.approx(-2.5)


def test_update_applies_acceleration_to_velocity():
    emitter = _single_particle_emitter(vel=(0.0, 0.0), accel=(20.0, 0.0), lifetime=10.0)
    emitter.update(dt=0.5)
    # No drag configured in _profile(), so velocity should simply accumulate
    # accel * dt.
    assert emitter._arrays.vel[0, 0] == pytest.approx(10.0)


def test_update_advances_rotation_by_angular_velocity():
    emitter = _single_particle_emitter(rotation=0.0, angular_velocity=2.0, lifetime=10.0)
    emitter.update(dt=0.5)
    assert emitter._arrays.rotation[0] == pytest.approx(1.0)


def test_update_culls_particles_past_their_lifetime():
    emitter = _single_particle_emitter(lifetime=1.0, age=0.9)
    emitter.update(dt=0.2)  # age becomes 1.1, past lifetime 1.0
    assert emitter.count == 0


def test_update_keeps_particles_within_their_lifetime():
    emitter = _single_particle_emitter(lifetime=1.0, age=0.5)
    emitter.update(dt=0.1)
    assert emitter.count == 1


def test_update_culls_particles_that_shrink_to_zero_size():
    emitter = _single_particle_emitter(lifetime=100.0, size=5.0, size_growth=-10.0)
    emitter.update(dt=1.0)  # size becomes -5, culled even though lifetime not reached
    assert emitter.count == 0


# --- render data: alpha envelope -------------------------------------------------


def test_render_data_alpha_ramps_up_near_birth():
    emitter = _single_particle_emitter(lifetime=1.0, age=0.0)
    data = emitter.get_render_data()
    assert data.alpha[0] == pytest.approx(0.0, abs=1e-6)


def test_render_data_alpha_is_high_mid_life():
    emitter = _single_particle_emitter(lifetime=1.0, age=0.5)
    data = emitter.get_render_data()
    assert data.alpha[0] == pytest.approx(1.0, abs=1e-6)


def test_render_data_alpha_tapers_near_death():
    emitter = _single_particle_emitter(lifetime=1.0, age=0.99)
    data = emitter.get_render_data()
    assert 0.0 <= data.alpha[0] < 0.2


def test_render_data_includes_rotation():
    emitter = _single_particle_emitter(lifetime=1.0, age=0.5, rotation=1.23)
    data = emitter.get_render_data()
    assert data.rotation[0] == pytest.approx(1.23)


def test_render_data_empty_when_no_particles():
    emitter = ParticleEmitter(_profile())
    data = emitter.get_render_data()
    assert data.pos.shape == (0, 2)
    assert data.radius.shape == (0,)
    assert data.color.shape == (0, 3)
    assert data.alpha.shape == (0,)
    assert data.rotation.shape == (0,)


# --- factory presets build without error -----------------------------------------


def test_emitter_profile_factories_build_from_config():
    from config import AppConfig

    config = AppConfig()
    for factory in (EmitterProfile.spark, EmitterProfile.smoke, EmitterProfile.flame):
        profile = factory(config)
        assert profile.count_max >= 0
        assert profile.lifetime_range[0] <= profile.lifetime_range[1]


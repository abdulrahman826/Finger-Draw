"""Emitter spawn/update/cull physics, driven by an EmitterProfile. Fully
vectorized numpy (structure-of-arrays via particles.particle.ParticleArrays),
so a few hundred active particles cost microseconds per frame -- only
rendering (in effects.py) needs a per-particle loop, since cv2 has no
vectorized batch-draw primitive.
"""

from dataclasses import dataclass

import numpy as np

from config import AppConfig
from particles.particle import ParticleArrays, ParticleRenderData
from utils import random_directions, sample_palette


@dataclass(frozen=True)
class EmitterProfile:
    """Fully describes one emitter's spawn/physics/color behavior. A single
    generic ParticleEmitter class plus factory presets avoids duplicating
    spawn/update/cull logic across emitter types (spark/smoke/flame all fly
    outward from a spawn point and fade)."""

    spawn_rate: float
    count_max: int
    lifetime_range: tuple[float, float]
    speed_range: tuple[float, float]
    size_range: tuple[float, float]
    size_growth_range: tuple[float, float]  # negative = shrink, positive = grow
    base_angle_deg: float  # 270 = straight up in image coords (+y is down)
    spread_angle_deg: float
    color_stops: tuple[tuple[int, int, int], ...]  # 2+ BGR colors, lerp'd per-particle
    drag: float  # velocity *= max(0, 1 - drag*dt) per update
    buoyancy: float  # px/sec^2 added to vertical velocity (negative = rises)
    accel: tuple[float, float] = (0.0, 0.0)  # generalized 2D acceleration, on top of buoyancy
    angular_velocity_range: tuple[float, float] = (0.0, 0.0)  # rad/sec, per-particle

    @classmethod
    def spark(cls, config: AppConfig) -> "EmitterProfile":
        return cls(
            spawn_rate=config.spark_spawn_rate,
            count_max=config.spark_particle_count_max,
            lifetime_range=(config.spark_particle_lifetime_min, config.spark_particle_lifetime_max),
            speed_range=(config.spark_particle_speed_min, config.spark_particle_speed_max),
            size_range=(config.spark_particle_size_min, config.spark_particle_size_max),
            size_growth_range=(-3.0, -0.5),
            base_angle_deg=270.0,
            spread_angle_deg=config.spark_spread_angle_deg,
            color_stops=(config.palette_spark_bgr, config.palette_mid_bgr),
            drag=0.8,
            buoyancy=40.0,  # gravity pulls sparks down slightly as they fly out
        )

    @classmethod
    def smoke(cls, config: AppConfig) -> "EmitterProfile":
        return cls(
            spawn_rate=config.smoke_spawn_rate,
            count_max=config.smoke_particle_count_max,
            lifetime_range=(config.smoke_particle_lifetime_min, config.smoke_particle_lifetime_max),
            speed_range=(config.smoke_particle_speed_min, config.smoke_particle_speed_max),
            size_range=(config.smoke_particle_size_min, config.smoke_particle_size_max),
            size_growth_range=(8.0, 20.0),  # expands as it dissipates
            base_angle_deg=270.0,
            spread_angle_deg=config.smoke_spread_angle_deg,
            color_stops=(config.palette_smoke_bgr, config.palette_smoke_bgr),
            drag=1.0,
            buoyancy=-25.0,
        )

    @classmethod
    def flame(cls, config: AppConfig) -> "EmitterProfile":
        """Fire brush's trailing flame licks: short-lived, upward-drifting,
        shrinking, pale-yellow to red-orange."""
        return cls(
            spawn_rate=config.fire_flame_spawn_rate,
            count_max=config.fire_flame_particle_count_max,
            lifetime_range=(config.fire_flame_particle_lifetime_min, config.fire_flame_particle_lifetime_max),
            speed_range=(config.fire_flame_particle_speed_min, config.fire_flame_particle_speed_max),
            size_range=(config.fire_flame_particle_size_min, config.fire_flame_particle_size_max),
            size_growth_range=(-8.0, -2.0),
            base_angle_deg=270.0,
            spread_angle_deg=config.fire_flame_spread_angle_deg,
            color_stops=(config.palette_core_bgr, config.palette_mid_bgr, config.palette_outer_bgr),
            drag=1.2,
            buoyancy=-55.0,
        )


class ParticleEmitter:
    """Owns one ParticleArrays pool and the spawn/update/cull lifecycle for
    one EmitterProfile."""

    def __init__(self, profile: EmitterProfile, rng: np.random.Generator | None = None):
        self._profile = profile
        self._rng = rng if rng is not None else np.random.default_rng()
        self._arrays = ParticleArrays.empty()
        # Fractional-particle carry so a low spawn_rate still spawns
        # correctly over several frames instead of always rounding to zero.
        self._spawn_accum = 0.0

    @property
    def count(self) -> int:
        return self._arrays.count()

    def spawn(self, origin: tuple[float, float], dt: float, energy: float) -> None:
        if energy <= 0.0 or self._profile.spawn_rate <= 0.0 or dt <= 0.0:
            return

        self._spawn_accum += self._profile.spawn_rate * energy * dt
        n = int(self._spawn_accum)
        if n <= 0:
            return
        self._spawn_accum -= n
        self._add(origin, n)

    def burst(self, origin: tuple[float, float], n: int) -> None:
        """One-off spawn bypassing the fractional spawn-rate accumulator --
        used for e.g. Fire's randomly-rolled ember bursts, where a handful
        of particles should appear at once rather than trickling in."""
        if n > 0:
            self._add(origin, n)

    def _add(self, origin: tuple[float, float], n: int) -> None:
        room = self._profile.count_max - self._arrays.count()
        n = min(n, max(room, 0))
        if n <= 0:
            return
        self._arrays = self._arrays.append(self._make_particles(origin, n))

    def update(self, dt: float) -> None:
        arr = self._arrays
        if arr.count() == 0:
            return

        arr.age = arr.age + dt
        arr.vel = arr.vel.copy()
        arr.vel[:, 1] += self._profile.buoyancy * dt
        arr.vel += arr.accel * dt
        drag_factor = max(0.0, 1.0 - self._profile.drag * dt)
        arr.vel *= drag_factor
        arr.pos = arr.pos + arr.vel * dt
        arr.size = arr.size + arr.size_growth * dt
        arr.rotation = arr.rotation + arr.angular_velocity * dt

        alive = (arr.age < arr.lifetime) & (arr.size > 0.0)
        self._arrays = arr.masked(alive)

    def get_render_data(self) -> ParticleRenderData:
        arr = self._arrays
        if arr.count() == 0:
            return ParticleRenderData(
                pos=np.zeros((0, 2), dtype=np.float32),
                radius=np.zeros(0, dtype=np.float32),
                color=np.zeros((0, 3), dtype=np.float32),
                alpha=np.zeros(0, dtype=np.float32),
                rotation=np.zeros(0, dtype=np.float32),
            )

        fade_in_frac = np.clip(arr.age / np.maximum(arr.fade_in, 1e-6), 0.0, 1.0)
        remaining = arr.lifetime - arr.age
        fade_out_frac = np.clip(remaining / np.maximum(arr.fade_out, 1e-6), 0.0, 1.0)
        alpha = np.minimum(fade_in_frac, fade_out_frac)

        return ParticleRenderData(
            pos=arr.pos.copy(),
            radius=np.maximum(arr.size, 0.0),
            color=arr.color.copy(),
            alpha=alpha,
            rotation=arr.rotation.copy(),
        )

    def _make_particles(self, origin: tuple[float, float], n: int) -> ParticleArrays:
        profile = self._profile
        rng = self._rng

        directions = random_directions(rng, n, profile.base_angle_deg, profile.spread_angle_deg)
        speeds = rng.uniform(*profile.speed_range, size=n).astype(np.float32)
        vel = (directions * speeds[:, None]).astype(np.float32)

        pos = np.tile(np.asarray(origin, dtype=np.float32), (n, 1))
        lifetime = rng.uniform(*profile.lifetime_range, size=n).astype(np.float32)
        size = rng.uniform(*profile.size_range, size=n).astype(np.float32)
        size_growth = rng.uniform(*profile.size_growth_range, size=n).astype(np.float32)
        color = self._sample_colors(n)
        angular_velocity = rng.uniform(*profile.angular_velocity_range, size=n).astype(np.float32)

        fade_in = np.clip(lifetime * 0.15, 1e-3, None).astype(np.float32)
        fade_out = np.clip(lifetime * 0.35, 1e-3, None).astype(np.float32)

        accel = np.tile(np.asarray(profile.accel, dtype=np.float32), (n, 1))

        return ParticleArrays(
            pos=pos, vel=vel, accel=accel,
            age=np.zeros(n, dtype=np.float32), lifetime=lifetime,
            size=size, size_growth=size_growth, color=color, fade_in=fade_in, fade_out=fade_out,
            rotation=np.zeros(n, dtype=np.float32), angular_velocity=angular_velocity,
        )

    def _sample_colors(self, n: int) -> np.ndarray:
        stops = np.array(self._profile.color_stops, dtype=np.float32)
        t = self._rng.uniform(0.0, 1.0, size=n)
        return sample_palette(stops, t)

"""Particle data structures: structure-of-arrays storage for one emitter's
active particles, and the plain render-facing snapshot consumed by
effects.py/renderer.py. Physics (spawn/update/cull) lives in emitter.py --
this module is pure data plus the array-manipulation plumbing (empty/masked/
append) needed to keep that physics vectorized.
"""

from dataclasses import dataclass

import numpy as np


class ParticleArrays:
    """Structure-of-arrays storage for one emitter's currently-active
    particles. All arrays share the same length (the particle count)."""

    def __init__(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        accel: np.ndarray,
        age: np.ndarray,
        lifetime: np.ndarray,
        size: np.ndarray,
        size_growth: np.ndarray,
        color: np.ndarray,
        fade_in: np.ndarray,
        fade_out: np.ndarray,
        rotation: np.ndarray,
        angular_velocity: np.ndarray,
    ):
        self.pos = pos
        self.vel = vel
        self.accel = accel
        self.age = age
        self.lifetime = lifetime
        self.size = size
        self.size_growth = size_growth
        self.color = color
        self.fade_in = fade_in
        self.fade_out = fade_out
        self.rotation = rotation
        self.angular_velocity = angular_velocity

    def count(self) -> int:
        return self.pos.shape[0]

    @classmethod
    def empty(cls) -> "ParticleArrays":
        return cls(
            pos=np.zeros((0, 2), dtype=np.float32),
            vel=np.zeros((0, 2), dtype=np.float32),
            accel=np.zeros((0, 2), dtype=np.float32),
            age=np.zeros(0, dtype=np.float32),
            lifetime=np.zeros(0, dtype=np.float32),
            size=np.zeros(0, dtype=np.float32),
            size_growth=np.zeros(0, dtype=np.float32),
            color=np.zeros((0, 3), dtype=np.float32),
            fade_in=np.zeros(0, dtype=np.float32),
            fade_out=np.zeros(0, dtype=np.float32),
            rotation=np.zeros(0, dtype=np.float32),
            angular_velocity=np.zeros(0, dtype=np.float32),
        )

    def masked(self, mask: np.ndarray) -> "ParticleArrays":
        return ParticleArrays(
            pos=self.pos[mask], vel=self.vel[mask], accel=self.accel[mask], age=self.age[mask],
            lifetime=self.lifetime[mask], size=self.size[mask], size_growth=self.size_growth[mask],
            color=self.color[mask], fade_in=self.fade_in[mask], fade_out=self.fade_out[mask],
            rotation=self.rotation[mask], angular_velocity=self.angular_velocity[mask],
        )

    def append(self, other: "ParticleArrays") -> "ParticleArrays":
        if other.count() == 0:
            return self
        if self.count() == 0:
            return other
        return ParticleArrays(
            pos=np.concatenate([self.pos, other.pos]),
            vel=np.concatenate([self.vel, other.vel]),
            accel=np.concatenate([self.accel, other.accel]),
            age=np.concatenate([self.age, other.age]),
            lifetime=np.concatenate([self.lifetime, other.lifetime]),
            size=np.concatenate([self.size, other.size]),
            size_growth=np.concatenate([self.size_growth, other.size_growth]),
            color=np.concatenate([self.color, other.color]),
            fade_in=np.concatenate([self.fade_in, other.fade_in]),
            fade_out=np.concatenate([self.fade_out, other.fade_out]),
            rotation=np.concatenate([self.rotation, other.rotation]),
            angular_velocity=np.concatenate([self.angular_velocity, other.angular_velocity]),
        )


@dataclass(frozen=True)
class ParticleRenderData:
    """The only thing effects.py/renderer.py see -- plain arrays, no
    knowledge of particle lifecycle/physics."""

    pos: np.ndarray  # (N, 2) float32 px
    radius: np.ndarray  # (N,) float32 px, always >= 0
    color: np.ndarray  # (N, 3) float32 BGR, 0..255
    alpha: np.ndarray  # (N,) float32, 0..1
    rotation: np.ndarray  # (N,) float32 radians; 0 for radially-symmetric sprites

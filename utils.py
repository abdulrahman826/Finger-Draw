"""Shared pure-math helpers.

No cv2/mediapipe/pyautogui imports here -- everything in this module operates
on plain floats and numpy arrays so it's directly unit-testable and reusable
by any of the app's modules (particles/, effects.py, canvas.py,
gesture_detector.py, brushes/) without pulling in rendering or hand-tracking
dependencies.
"""

import math

import numpy as np


class OneEuroAxis:
    """One Euro Filter for a single scalar signal (Casiez et al., 2012).

    Adaptively lowers its cutoff frequency (more smoothing) when the signal's
    speed is low, and raises it (less smoothing, less lag) when speed is
    high -- steady when the source is nearly still, responsive when it moves
    or changes quickly. Usable directly for a scalar signal, or as the
    per-axis building block of `OneEuroFilter`.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._t_prev is None:
            self._x_prev, self._t_prev = x, t
            return x

        dt = max(t - self._t_prev, 1e-6)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self._x_prev

        self._x_prev, self._dx_prev, self._t_prev = x_hat, dx_hat, t
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class OneEuroFilter:
    """Two independent per-axis One Euro filters (x, y decoupled so diagonal
    motion doesn't cause cross-axis over/under-smoothing)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.4, d_cutoff: float = 1.0):
        self._fx = OneEuroAxis(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroAxis(min_cutoff, beta, d_cutoff)

    def filter(self, x: float, y: float, t: float) -> tuple[float, float]:
        return self._fx(x, t), self._fy(y, t)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()


class EMAFilter:
    """Exponential moving average fallback: simple, cheap, fixed lag/jitter
    tradeoff set by `alpha` (higher = less smoothing, less lag)."""

    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self._prev: tuple[float, float] | None = None

    def filter(self, x: float, y: float, t: float) -> tuple[float, float]:
        if self._prev is None:
            self._prev = (x, y)
            return x, y
        px, py = self._prev
        smoothed = (self.alpha * x + (1 - self.alpha) * px, self.alpha * y + (1 - self.alpha) * py)
        self._prev = smoothed
        return smoothed

    def reset(self) -> None:
        self._prev = None


class EMAAxis:
    """Exponential moving average for a single scalar signal -- the scalar
    counterpart to `EMAFilter` the same way `OneEuroAxis` is to
    `OneEuroFilter`. Fixed lag/jitter tradeoff set by `alpha` (higher = less
    smoothing, less lag), unlike OneEuroAxis's speed-adaptive cutoff."""

    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self._prev: float | None = None

    def __call__(self, x: float) -> float:
        if self._prev is None:
            self._prev = x
            return x
        smoothed = self.alpha * x + (1 - self.alpha) * self._prev
        self._prev = smoothed
        return smoothed

    def reset(self) -> None:
        self._prev = None


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def clamp(value: float, lo: float, hi: float) -> float:
    return min(max(value, lo), hi)


def inverse_lerp(a: float, b: float, value: float) -> float:
    """Inverse of `lerp`: where does `value` fall between a and b, as a
    0..1 fraction (clamped)? Degenerates to 0.0 when a == b."""
    if a == b:
        return 0.0
    return clamp((value - a) / (b - a), 0.0, 1.0)


def hand_span(landmarks: np.ndarray, mcp_a: int, mcp_b: int) -> float:
    """Distance between two knuckle landmarks (by default index/pinky MCP),
    used to normalize other distances so they don't shift when a hand moves
    closer to or farther from the camera. Parameterized rather than hardcoded
    to a specific landmark pair so callers pass whichever MCP indices are
    appropriate (e.g. hand_tracker.INDEX_MCP / hand_tracker.PINKY_MCP)."""
    span = float(np.linalg.norm(landmarks[mcp_a][:2] - landmarks[mcp_b][:2]))
    return max(span, 1e-6)


def normalized_distance(landmarks: np.ndarray, idx_a: int, idx_b: int, span: float) -> float:
    """Span-normalized Euclidean distance between two landmark tips. Takes a
    precomputed span so callers needing multiple distances don't recompute
    it each time."""
    return float(np.linalg.norm(landmarks[idx_a][:2] - landmarks[idx_b][:2]) / span)


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2.0


def landmark_to_pixel(xy: np.ndarray, frame_w: int, frame_h: int) -> tuple[float, float]:
    """Convert a normalized (0..1) landmark x/y pair to pixel coordinates in
    a frame of the given size."""
    return float(xy[0]) * frame_w, float(xy[1]) * frame_h


def distance_to_energy(distance: float, near: float, far: float) -> float:
    """Map a span-normalized distance to a 0..1 energy level: `near` (small
    distance, fingers close together) maps to 1.0, `far` maps to 0.0."""
    return 1.0 - inverse_lerp(near, far, distance)


def lerp_color(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Linear interpolation between two BGR color tuples."""
    return (
        int(lerp(c0[0], c1[0], t)),
        int(lerp(c0[1], c1[1], t)),
        int(lerp(c0[2], c1[2], t)),
    )


def random_directions(rng: np.random.Generator, n: int, base_angle_deg: float, spread_deg: float) -> np.ndarray:
    """`n` random unit vectors with angles uniformly sampled from
    [base_angle_deg - spread_deg, base_angle_deg + spread_deg]. Angle 0 points
    along +x; angles increase clockwise in image coordinates (+y is down)."""
    angles = np.deg2rad(rng.uniform(base_angle_deg - spread_deg, base_angle_deg + spread_deg, size=n))
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def sample_palette(stops: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorized N-stop color gradient lookup. `stops` is (K, 3) (e.g. BGR
    colors), `t` is an array of any shape with fractions in [0, 1] (values
    outside are clamped). Returns an array shaped `t.shape + (3,)`."""
    segments = stops.shape[0] - 1
    tt = np.clip(t, 0.0, 1.0) * segments
    idx = np.clip(tt.astype(int), 0, segments - 1)
    frac = (tt - idx)[..., None]
    return stops[idx] * (1.0 - frac) + stops[idx + 1] * frac


def flicker_factor(t: float, frequency: float, amplitude: float, seed: float = 0.0) -> float:
    """Organic flicker multiplier centered on 1.0: two sines at slightly
    different frequencies/phases, not a single sine's uniform pulse and not
    random noise that would strobe frame-to-frame."""
    phase = seed * 2 * math.pi
    s1 = math.sin(2 * math.pi * frequency * t + phase)
    s2 = math.sin(2 * math.pi * frequency * 2.7 * t + phase * 1.3 + 1.7)
    return 1.0 + amplitude * (0.6 * s1 + 0.4 * s2)


def pulse_factor(t: float, frequency: float, amplitude: float, base: float = 1.0) -> float:
    """Smooth sinusoidal pulse around `base` -- used for the plasma core's
    slow "breathing" radius/alpha modulation."""
    return base + amplitude * math.sin(2 * math.pi * frequency * t)


class Turbulence:
    """Cheap, dependency-free procedural turbulence: three summed sine
    octaves at irrational-ish frequency ratios, evaluated per-particle via a
    stable per-particle seed plus shared animation time `t`. A lightweight
    stand-in for Perlin noise that needs no lattice/hashing and is trivially
    numpy-vectorized -- smooth in both space (across particles, via `seed`)
    and time (via `t`), unlike raw per-frame randomness which would strobe.

    Octave parameters (frequency/speed/phase) are generated once at
    construction and cached; `sample()` only evaluates trig functions, so
    it's cheap to call every frame for hundreds of particles at once.
    """

    _OCTAVES = 3

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self._freq = np.array([rng.uniform(0.8, 1.2) * (2.0**i) for i in range(self._OCTAVES)], dtype=np.float32)
        self._speed = rng.uniform(0.6, 1.4, size=self._OCTAVES).astype(np.float32)
        self._phase = rng.uniform(0, 2 * np.pi, size=self._OCTAVES).astype(np.float32)
        amp = np.array([0.6**i for i in range(self._OCTAVES)], dtype=np.float32)
        self._amp = amp / amp.sum()

    def sample(self, seed: np.ndarray, t: float) -> np.ndarray:
        """Returns values roughly in [-1, 1], one per entry in `seed`
        (typically a stable per-particle value so each particle flickers
        out of sync with its neighbors)."""
        value = np.zeros_like(seed, dtype=np.float32)
        for i in range(self._OCTAVES):
            value += self._amp[i] * np.sin(seed * 0.3 + self._freq[i] * t * self._speed[i] + self._phase[i])
        return value

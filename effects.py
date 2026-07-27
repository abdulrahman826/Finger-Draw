"""Fast particle rendering via a cached soft-circle sprite.

The sprite (a small radial falloff bitmap) is rendered *once* at import
time and reused for every particle every frame -- no per-frame
cv2.GaussianBlur, no hard-edged cv2.circle stamped directly. Each particle
is a resized, tinted copy of the cached sprite additively blitted onto a
shared float32 canvas via numpy slicing, which is what keeps hundreds of
particles cheap enough to hold real-time frame rate.

Smoke is the one exception to additive blending: it occludes/hazes rather
than emits light, so its particles accumulate into a separate mask that's
then alpha-composited once -- additive smoke would incorrectly brighten the
scene.
"""

import cv2
import numpy as np

from particles.particle import ParticleRenderData

_SPRITE_SIZE = 64


def _build_soft_sprite(size: int) -> np.ndarray:
    """One-time cached sprite: a filled circle blurred into a smooth radial
    falloff, normalized to 0..1. Built once at import; every particle reuses
    a resized copy rather than anyone regenerating a gradient per frame."""
    sprite = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    cv2.circle(sprite, (center, center), int(size * 0.32), 1.0, -1, cv2.LINE_AA)
    kernel = size // 2 * 2 + 1  # odd, roughly half the sprite size
    sprite = cv2.GaussianBlur(sprite, (kernel, kernel), 0)
    peak = sprite.max()
    if peak > 0:
        sprite /= peak
    return sprite


SOFT_SPRITE = _build_soft_sprite(_SPRITE_SIZE)


def _blit_additive(canvas: np.ndarray, sprite: np.ndarray, cx: int, cy: int, size: int, tint: np.ndarray) -> None:
    """Additively add a `size`x`size` resize of `sprite`, tinted by `tint`
    (a length-3 BGR array already scaled by alpha), centered at (cx, cy),
    onto `canvas` (float32, H x W x 3) in place. Clips to canvas bounds."""
    x0, y0 = cx - size // 2, cy - size // 2
    x1, y1 = x0 + size, y0 + size
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x1, canvas.shape[1]), min(y1, canvas.shape[0])
    if cx0 >= cx1 or cy0 >= cy1:
        return

    scaled = cv2.resize(sprite, (size, size), interpolation=cv2.INTER_LINEAR)
    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    patch = scaled[sy0:sy1, sx0:sx1]

    canvas[cy0:cy1, cx0:cx1] += patch[..., None] * tint


def stamp_particles_into(canvas_f32: np.ndarray, data: ParticleRenderData, sprite: np.ndarray = SOFT_SPRITE) -> None:
    """Additively blit every particle in `data` onto `canvas_f32` in place,
    using the cached sprite. The one unavoidable per-particle Python loop --
    bounded by each emitter's configured particle cap."""
    for i in range(data.pos.shape[0]):
        alpha = float(data.alpha[i])
        radius = float(data.radius[i])
        if alpha <= 0.0 or radius <= 0.0:
            continue
        size = max(int(round(radius * 2)), 2)
        tint = data.color[i] * alpha
        cx, cy = int(round(data.pos[i, 0])), int(round(data.pos[i, 1]))
        _blit_additive(canvas_f32, sprite, cx, cy, size, tint)


def stamp_particles(shape: tuple[int, int], data: ParticleRenderData, sprite: np.ndarray = SOFT_SPRITE) -> np.ndarray:
    """Same as `stamp_particles_into`, but returns a fresh float32 (H, W, 3)
    buffer rather than mutating an existing canvas -- used to build smoke's
    standalone accumulation mask ahead of an alpha composite."""
    layer = np.zeros((shape[0], shape[1], 3), dtype=np.float32)
    stamp_particles_into(layer, data, sprite)
    return layer


def composite_alpha(
    base_bgr_uint8: np.ndarray, color_bgr: tuple[int, int, int], alpha: float, mask_layer: np.ndarray
) -> np.ndarray:
    """Alpha-blend `color_bgr` onto the base, using `mask_layer`'s own
    brightness as a spatial mask (denser smoke blends in more) scaled by
    `alpha` (the configured max opacity cap).

    Callers should restrict this to a small region via `particle_bounds`
    rather than the full frame where possible: elementwise blending over a
    full 640x480 frame measured ~10-17ms on this hardware regardless of
    numpy vs. cv2 -- far too much of a real-time budget for a sparse, low-
    opacity effect like smoke that only ever touches a small area.
    """
    intensity = np.clip(mask_layer.mean(axis=2, keepdims=True) / 255.0, 0.0, 1.0) * alpha
    color_arr = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)
    base_f = base_bgr_uint8.astype(np.float32)
    blended = base_f * (1.0 - intensity) + color_arr * intensity
    return np.clip(blended, 0, 255).astype(np.uint8)


def particle_bounds(
    shape: tuple[int, int], data: ParticleRenderData, margin: int = 32
) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, y0, x1, y1) enclosing every particle in `data`,
    padded by `margin` (to cover the sprite's blur spread) and clamped to
    `shape`. Returns None if there are no particles. Lets callers restrict
    an expensive full-frame operation to just the region that actually
    changed."""
    if data.pos.shape[0] == 0:
        return None
    h, w = shape
    max_r = float(data.radius.max())
    x0 = int(np.floor(data.pos[:, 0].min() - max_r - margin))
    y0 = int(np.floor(data.pos[:, 1].min() - max_r - margin))
    x1 = int(np.ceil(data.pos[:, 0].max() + max_r + margin))
    y1 = int(np.ceil(data.pos[:, 1].max() + max_r + margin))
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, w), min(y1, h)
    if x0 >= x1 or y0 >= y1:
        return None
    return x0, y0, x1, y1


def offset_particles(data: ParticleRenderData, dx: float, dy: float) -> ParticleRenderData:
    """Shift particle positions by (-dx, -dy) -- used to translate particle
    coordinates into a cropped sub-region's local coordinate frame."""
    return ParticleRenderData(
        pos=data.pos - np.array([dx, dy], dtype=np.float32),
        radius=data.radius, color=data.color, alpha=data.alpha, rotation=data.rotation,
    )


def finalize_canvas(canvas_f32: np.ndarray) -> np.ndarray:
    return np.clip(canvas_f32, 0, 255).astype(np.uint8)


def blend_flat_rect(
    frame_bgr: np.ndarray, rect: tuple[int, int, int, int], color_bgr: tuple[int, int, int], alpha: float
) -> None:
    """In-place translucent-panel blend over a rectangular region: the same
    base*(1-a) + color*a math as composite_alpha, factored out here since
    the UI's panels are a flat color+alpha rather than a particle mask."""
    x0, y0, x1, y1 = rect
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, frame_bgr.shape[1]), min(y1, frame_bgr.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    region = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    color_arr = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)
    blended = region * (1.0 - alpha) + color_arr * alpha
    frame_bgr[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


def apply_bloom(base_bgr_uint8: np.ndarray, glow_source: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    """Cheap blur-pyramid bloom: downsample `glow_source` to half- and
    quarter-resolution, GaussianBlur each downsampled level with a modest
    kernel, upsample back and sum, then additively composite onto
    `base_bgr_uint8`. Blurring at quarter-resolution instead of one large
    full-res kernel is what keeps this cheap: GaussianBlur cost scales with
    pixel count * kernel area, and downsampling shrinks both dimensions
    before the expensive part runs.

    `glow_source` may be single-channel (H,W) float32 or 3-channel (H,W,3)
    float32; either way the result is additively added across all 3 output
    channels (tinting is the caller's responsibility -- bake the desired
    glow color into glow_source before calling this).
    """
    channels = 1 if glow_source.ndim == 2 else glow_source.shape[2]
    h, w = glow_source.shape[:2]

    def _resized(src: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        # cv2.resize/GaussianBlur inconsistently squeeze a (h,w,1) array down
        # to 2D depending on the call -- reshape back to a known channel
        # count after every cv2 op instead of relying on it being preserved.
        return cv2.resize(src, size, interpolation=cv2.INTER_LINEAR).reshape(size[1], size[0], channels)

    half_size = (max(w // 2, 1), max(h // 2, 1))
    quarter_size = (max(w // 4, 1), max(h // 4, 1))
    half = _resized(glow_source, half_size)
    quarter = _resized(glow_source, quarter_size)
    half = cv2.GaussianBlur(half, (9, 9), 0).reshape(half_size[1], half_size[0], channels)
    quarter = cv2.GaussianBlur(quarter, (15, 15), 0).reshape(quarter_size[1], quarter_size[0], channels)

    glow = (glow_source.reshape(h, w, channels) + _resized(half, (w, h)) + _resized(quarter, (w, h))) * intensity

    if channels == 1:
        glow = np.repeat(glow, 3, axis=2)

    base_f = base_bgr_uint8.astype(np.float32)
    return np.clip(base_f + glow, 0, 255).astype(np.uint8)


class MotionBlurAccumulator:
    """Persistent decay-accumulation buffer for a brush's transient motion
    trail (e.g. Neon's glowing trail behind the fingertip). Built once per
    brush instance and reused every frame -- never recreated per frame.

    Uses additive accumulation with a per-frame multiplicative decay rather
    than a running max: a moving light trail should fade smoothly behind
    the tip, and additive-then-decay is what produces that continuous fade
    (a max-hold would freeze at the brightest value forever until fully
    reset). The decay factor itself is what prevents runaway brightening
    from repeated submissions at a slow-moving/stationary point.
    """

    def __init__(self, shape: tuple[int, int], decay: float = 0.85):
        self._buf = np.zeros((shape[0], shape[1], 3), dtype=np.float32)
        self.decay = decay

    def submit(
        self, point: tuple[float, float], size: float, color: tuple[int, int, int], sprite: np.ndarray = SOFT_SPRITE
    ) -> None:
        px_size = max(int(round(size * 2)), 2)
        tint = np.array(color, dtype=np.float32)
        _blit_additive(self._buf, sprite, int(round(point[0])), int(round(point[1])), px_size, tint)

    def decay_step(self) -> None:
        self._buf *= self.decay

    def get(self) -> np.ndarray:
        return self._buf

    def reset(self) -> None:
        self._buf[:] = 0

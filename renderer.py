"""Composes the canvas.py/brushes/particles data onto the camera frame, in
the fixed draw order: camera frame -> canvas (persistent ink) -> particles
-> glow (bloom). No knowledge of Canvas, GestureRecognizer, HandResult, or
MediaPipe internals -- consumes only CanvasRenderState and the plain
particle-layer/glow-layer values brushes expose. The toolbar/palette UI is
rendered separately, last, directly by ui.py from main.py -- never touched
by the glow/bloom pass here, so it stays crisp.
"""

import numpy as np

import effects
from canvas import CanvasRenderState
from config import AppConfig
from particles.particle import ParticleRenderData


class Renderer:
    """Owns the fixed draw order and all cv2 drawing/compositing for the
    camera+canvas+particles+glow scene."""

    def __init__(self, config: AppConfig):
        self._config = config

    def render(
        self,
        frame_bgr: np.ndarray,
        canvas_state: CanvasRenderState,
        particle_layers: list[tuple[ParticleRenderData, str]],
        glow_layer: np.ndarray | None,
    ) -> np.ndarray:
        # 1. Camera + 2. Canvas -- proper alpha-over compositing using the
        # canvas's own coverage buffer (not a "nonzero color" test), so pure
        # black ink and anti-aliased stroke edges both blend correctly
        # against the live frame underneath.
        result = self._composite_canvas(frame_bgr, canvas_state)

        # 3. Particles -- additive particles (flame/embers/plasma-style
        # light) accumulate into one shared float32 buffer; alpha-composited
        # particles (smoke -- it occludes/hazes rather than emits light) are
        # region-restricted via particle_bounds and blended in afterward.
        canvas_f = result.astype(np.float32)
        for data, mode in particle_layers:
            if mode == "additive":
                effects.stamp_particles_into(canvas_f, data)
        result = effects.finalize_canvas(canvas_f)

        for data, mode in particle_layers:
            if mode == "alpha":
                self._composite_alpha_particles(result, data)

        # 4. Glow -- bloom the active brush's glow-source buffer, if any
        # (Neon's motion-blur trail; brushes with no glow return None).
        if glow_layer is not None:
            result = effects.apply_bloom(result, glow_layer, intensity=1.0)

        return result

    def _composite_canvas(self, frame_bgr: np.ndarray, canvas_state: CanvasRenderState) -> np.ndarray:
        coverage = canvas_state.coverage[..., None]
        frame_f = frame_bgr.astype(np.float32)
        blended = canvas_state.surface * coverage + frame_f * (1.0 - coverage)
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _composite_alpha_particles(self, result: np.ndarray, data: ParticleRenderData) -> None:
        config = self._config
        bbox = effects.particle_bounds(result.shape[:2], data)
        if bbox is None:
            return
        x0, y0, x1, y1 = bbox
        local = effects.offset_particles(data, x0, y0)
        mask = effects.stamp_particles((y1 - y0, x1 - x0), local)
        result[y0:y1, x0:x1] = effects.composite_alpha(
            result[y0:y1, x0:x1], config.palette_smoke_bgr, config.smoke_max_opacity, mask
        )

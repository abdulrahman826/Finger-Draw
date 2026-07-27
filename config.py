"""Centralized configuration for GestureOS Gesture Drawing Studio.

Every tunable used anywhere in the application lives here so behavior can be
tuned from a single place without hunting through modules.
"""

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv_if_present() -> None:
    """Populate os.environ from a `.env` file next to this module, if any.

    Minimal by design (no python-dotenv dependency): only plain KEY=VALUE
    lines, optional quotes, '#' comments. Existing environment variables are
    never overwritten.
    """
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _camera_index_from_env() -> int | None:
    """Manual camera override via GESTUREOS_CAMERA_INDEX, if set and valid.

    Returns None (meaning "auto-detect") when unset, empty, or not an int.
    """
    _load_dotenv_if_present()
    raw = os.environ.get("GESTUREOS_CAMERA_INDEX", "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration.

    Hand-geometry-derived thresholds (gesture distances, finger-extension
    ratios) are expressed in hand-span-normalized units (i.e. divided by the
    distance between the index and pinky MCP knuckles) rather than raw
    normalized-frame units, so a hand held closer to or farther from the
    camera doesn't shift where gestures trigger.
    """

    # --- Camera ---
    # None = auto-detect (scan camera_scan_range indices, pick the first one
    # that opens and returns frames, preferring the highest index -- added
    # cameras such as DroidCam/OBS virtual cams typically enumerate after the
    # built-in one). Set to a specific int (here, via GESTUREOS_CAMERA_INDEX
    # in the environment or a .env file, or by editing DEFAULT_CONFIG below)
    # to bypass auto-detection and always use that camera.
    camera_index: int | None = _camera_index_from_env()
    camera_scan_range: int = 10
    frame_width: int = 640
    frame_height: int = 480
    # 0 = don't request an explicit capture FPS; use whatever the device
    # natively provides. Some DirectShow drivers -- notably DroidCam's
    # virtual camera -- don't implement FPS negotiation properly: setting
    # this can throw, permanently break the capture stream, and in the
    # worst case wedge the virtual camera server until it's restarted. Set
    # to a positive value only if your camera is known to support it.
    capture_fps_target: int = 0
    flip_horizontal: bool = True

    # --- MediaPipe Hands ---
    max_num_hands: int = 1
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    model_complexity: int = 0

    # Clamp applied to per-frame dt before it drives any physics/smoothing,
    # so a camera hitch or frame stall doesn't cause particles to jump or a
    # spawn accumulator to dump a burst all at once.
    max_dt: float = 0.05

    # --- Spark particles ---
    spark_particle_count_max: int = 60
    spark_spawn_rate: float = 15.0
    spark_particle_lifetime_min: float = 0.20
    spark_particle_lifetime_max: float = 0.45
    spark_particle_speed_min: float = 90.0
    spark_particle_speed_max: float = 220.0
    spark_particle_size_min: float = 1.0
    spark_particle_size_max: float = 2.5
    spark_spread_angle_deg: float = 180.0  # sparks fly outward in all directions

    # --- Smoke particles ---
    smoke_particle_count_max: int = 40
    smoke_spawn_rate: float = 8.0
    smoke_particle_lifetime_min: float = 0.8
    smoke_particle_lifetime_max: float = 1.6
    smoke_particle_speed_min: float = 15.0
    smoke_particle_speed_max: float = 35.0
    smoke_particle_size_min: float = 6.0
    smoke_particle_size_max: float = 16.0
    smoke_spread_angle_deg: float = 40.0
    smoke_max_opacity: float = 0.35  # smoke is alpha-blended, not additive

    # --- Color palette (BGR, since all drawing is OpenCV) ---
    palette_core_bgr: tuple[int, int, int] = (225, 250, 255)  # pale yellow-white
    palette_mid_bgr: tuple[int, int, int] = (0, 165, 255)  # orange
    palette_outer_bgr: tuple[int, int, int] = (0, 60, 230)  # red-orange
    palette_spark_bgr: tuple[int, int, int] = (170, 255, 255)  # bright yellow-white
    palette_smoke_bgr: tuple[int, int, int] = (90, 90, 90)  # neutral gray

    # --- Flicker (overall brightness flicker -- used by Fire brush flames,
    # layered on top of each particle's own turbulence-driven jitter) ---
    flicker_frequency_hz: float = 8.0
    flicker_amplitude: float = 0.12

    # --- Gesture detection / debounce (hand-span-normalized distances,
    # same invariance-to-camera-distance rationale as the fireball's
    # thumb-index distance above) ---
    # Non-thumb finger extended/folded test compares tip-to-wrist distance to
    # PIP-to-wrist distance; a hysteresis band (extend > fold) between the
    # two ratios stops a finger hovering near straight from flickering the
    # boolean frame to frame.
    finger_extended_ratio_extend: float = 1.15
    finger_extended_ratio_fold: float = 1.00
    thumb_extended_ratio: float = 0.35
    # Pinch (thumb-index) hysteresis: trigger distance engages the latch,
    # release (looser) distance disengages it -- the dead-band between them
    # is what prevents chatter right at the boundary.
    pinch_trigger_distance: float = 0.35
    pinch_release_distance: float = 0.55
    pinch_cooldown_seconds: float = 0.3
    # Victory-sign brush cycling: edge-triggered after N consecutive raw
    # frames, then a cooldown -- fires exactly once per gesture rather than
    # continuously while held.
    victory_debounce_frames: int = 3
    victory_cooldown_seconds: float = 0.4
    # Open-palm pause/resume toggle: same edge-trigger + cooldown mechanism.
    palm_debounce_frames: int = 3
    palm_cooldown_seconds: float = 0.4
    # Fist-hold clear: a HOLD timer keyed directly off the raw per-frame
    # pose (not a debounced/smoothed value) -- any single non-fist frame
    # resets it immediately, since this is a destructive action.
    fist_hold_seconds: float = 0.6
    # Thumbs-up save: N consecutive raw frames to confirm, then a longer
    # cooldown so holding the pose doesn't spam repeated saves.
    thumbsup_debounce_frames: int = 2
    thumbsup_cooldown_seconds: float = 1.5
    # Color palette dwell-to-select: how long the fingertip must hover over
    # a swatch (raw position, not smoothed) before it's selected.
    palette_dwell_seconds: float = 0.4

    # --- Canvas / stroke ---
    # Minimum spacing (px) between interpolated stamps when subdividing a
    # large jump between consecutive smoothed fingertip positions -- this is
    # what keeps fast strokes continuous instead of dotted. Actual spacing
    # is max(this, brush_size * 0.5), so thick brushes don't over-stamp.
    canvas_stroke_subdivision_px: float = 4.0
    canvas_position_min_cutoff: float = 1.0
    canvas_position_beta: float = 0.6
    canvas_position_d_cutoff: float = 1.0
    brush_size_default: float = 6.0
    brush_size_min: float = 2.0
    brush_size_max: float = 24.0

    # --- Brush palette (BGR) -- shared by Classic and Neon; Fire ignores it
    # and always uses the flame color gradient below ---
    ui_palette_colors: tuple[tuple[int, int, int], ...] = (
        (60, 60, 230),    # red
        (0, 165, 255),    # orange
        (0, 255, 255),    # yellow
        (0, 200, 0),      # green
        (255, 180, 0),    # azure/blue
        (255, 0, 180),    # magenta
        (255, 255, 255),  # white
        (0, 0, 0),        # black
    )

    # --- Neon brush ---
    neon_core_width_scale: float = 0.35  # persistent core line width, fraction of brush size
    neon_glow_intensity: float = 1.6
    neon_trail_decay: float = 0.85  # per-frame multiplier on the motion-blur trail buffer
    neon_pulse_frequency_hz: float = 1.2
    neon_pulse_amplitude: float = 0.15

    # --- Fire brush (flame emitter; embers/smoke reuse the spark/smoke
    # profiles above verbatim -- only the flame trail itself needs distinct
    # tuning, since spark/smoke's existing physics don't fit a short-lived,
    # upward-drifting flame lick) ---
    fire_flame_spawn_rate: float = 45.0
    fire_flame_particle_count_max: int = 80
    fire_flame_particle_lifetime_min: float = 0.15
    fire_flame_particle_lifetime_max: float = 0.35
    fire_flame_particle_speed_min: float = 15.0
    fire_flame_particle_speed_max: float = 45.0
    fire_flame_particle_size_min: float = 4.0
    fire_flame_particle_size_max: float = 10.0
    fire_flame_spread_angle_deg: float = 50.0
    # Random ember bursts: rolled once per frame while actively drawing.
    fire_spark_burst_chance: float = 0.15
    fire_spark_burst_count: int = 4

    # --- Save ---
    drawings_dir: str = "drawings"

    # --- UI / overlay ---
    show_preview: bool = True
    draw_landmarks: bool = False
    window_name: str = "Gesture Drawing Studio"
    overlay_font_scale: float = 0.6
    ui_toolbar_height: int = 64
    ui_panel_alpha: float = 0.55
    ui_icon_size: int = 28

    # --- Logging ---
    log_level: str = "INFO"
    log_to_file: bool = False
    log_file_path: str = "gestureos.log"

    def validate(self) -> None:
        """Raise ValueError if any threshold combination is nonsensical.

        Called once at startup so misconfiguration fails fast, before the
        camera even opens, instead of producing confusing visual behavior.
        """
        if self.camera_index is not None and self.camera_index < 0:
            raise ValueError(f"camera_index must be >= 0 or None (auto-detect), got {self.camera_index}")
        if self.camera_scan_range < 0:
            raise ValueError(f"camera_scan_range must be >= 0, got {self.camera_scan_range}")

        if self.max_dt <= 0:
            raise ValueError(f"max_dt must be > 0, got {self.max_dt}")

        for prefix in ("spark", "smoke"):
            lifetime_min = getattr(self, f"{prefix}_particle_lifetime_min")
            lifetime_max = getattr(self, f"{prefix}_particle_lifetime_max")
            speed_min = getattr(self, f"{prefix}_particle_speed_min")
            speed_max = getattr(self, f"{prefix}_particle_speed_max")
            size_min = getattr(self, f"{prefix}_particle_size_min")
            size_max = getattr(self, f"{prefix}_particle_size_max")
            count_max = getattr(self, f"{prefix}_particle_count_max")
            spawn_rate = getattr(self, f"{prefix}_spawn_rate")
            if lifetime_min > lifetime_max:
                raise ValueError(
                    f"{prefix}_particle_lifetime_min must be <= {prefix}_particle_lifetime_max "
                    f"(got min={lifetime_min}, max={lifetime_max})"
                )
            if speed_min > speed_max:
                raise ValueError(
                    f"{prefix}_particle_speed_min must be <= {prefix}_particle_speed_max "
                    f"(got min={speed_min}, max={speed_max})"
                )
            if size_min > size_max:
                raise ValueError(
                    f"{prefix}_particle_size_min must be <= {prefix}_particle_size_max "
                    f"(got min={size_min}, max={size_max})"
                )
            if count_max < 0:
                raise ValueError(f"{prefix}_particle_count_max must be >= 0, got {count_max}")
            if spawn_rate < 0:
                raise ValueError(f"{prefix}_spawn_rate must be >= 0, got {spawn_rate}")

        if self.flicker_frequency_hz <= 0:
            raise ValueError(f"flicker_frequency_hz must be > 0, got {self.flicker_frequency_hz}")

        if self.finger_extended_ratio_fold > self.finger_extended_ratio_extend:
            raise ValueError(
                "finger_extended_ratio_fold must be <= finger_extended_ratio_extend "
                f"(got fold={self.finger_extended_ratio_fold}, extend={self.finger_extended_ratio_extend})"
            )
        if self.thumb_extended_ratio < 0:
            raise ValueError(f"thumb_extended_ratio must be >= 0, got {self.thumb_extended_ratio}")
        if self.pinch_trigger_distance >= self.pinch_release_distance:
            raise ValueError(
                "pinch_release_distance must be greater than pinch_trigger_distance "
                f"(got trigger={self.pinch_trigger_distance}, release={self.pinch_release_distance})"
            )
        for name in (
            "pinch_cooldown_seconds", "victory_cooldown_seconds", "palm_cooldown_seconds",
            "fist_hold_seconds", "thumbsup_cooldown_seconds", "palette_dwell_seconds",
        ):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        for name in ("victory_debounce_frames", "palm_debounce_frames", "thumbsup_debounce_frames"):
            value = getattr(self, name)
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")

        if self.canvas_stroke_subdivision_px <= 0:
            raise ValueError(
                f"canvas_stroke_subdivision_px must be > 0, got {self.canvas_stroke_subdivision_px}"
            )
        if self.brush_size_min <= 0 or self.brush_size_max <= 0:
            raise ValueError(
                f"brush_size_min/max must be > 0 (got min={self.brush_size_min}, max={self.brush_size_max})"
            )
        if self.brush_size_min >= self.brush_size_max:
            raise ValueError(
                "brush_size_max must be greater than brush_size_min "
                f"(got min={self.brush_size_min}, max={self.brush_size_max})"
            )
        if not (self.brush_size_min <= self.brush_size_default <= self.brush_size_max):
            raise ValueError(
                "brush_size_default must be within [brush_size_min, brush_size_max] "
                f"(got default={self.brush_size_default}, min={self.brush_size_min}, max={self.brush_size_max})"
            )
        if not self.ui_palette_colors:
            raise ValueError("ui_palette_colors must contain at least one color")

        if self.neon_glow_intensity < 0:
            raise ValueError(f"neon_glow_intensity must be >= 0, got {self.neon_glow_intensity}")
        if not (0 < self.neon_trail_decay <= 1):
            raise ValueError(f"neon_trail_decay must be in (0, 1], got {self.neon_trail_decay}")
        if self.neon_pulse_frequency_hz <= 0:
            raise ValueError(f"neon_pulse_frequency_hz must be > 0, got {self.neon_pulse_frequency_hz}")

        if self.fire_flame_particle_lifetime_min > self.fire_flame_particle_lifetime_max:
            raise ValueError(
                "fire_flame_particle_lifetime_min must be <= fire_flame_particle_lifetime_max "
                f"(got min={self.fire_flame_particle_lifetime_min}, max={self.fire_flame_particle_lifetime_max})"
            )
        if self.fire_flame_particle_speed_min > self.fire_flame_particle_speed_max:
            raise ValueError(
                "fire_flame_particle_speed_min must be <= fire_flame_particle_speed_max "
                f"(got min={self.fire_flame_particle_speed_min}, max={self.fire_flame_particle_speed_max})"
            )
        if self.fire_flame_particle_size_min > self.fire_flame_particle_size_max:
            raise ValueError(
                "fire_flame_particle_size_min must be <= fire_flame_particle_size_max "
                f"(got min={self.fire_flame_particle_size_min}, max={self.fire_flame_particle_size_max})"
            )
        if self.fire_flame_particle_count_max < 0:
            raise ValueError(
                f"fire_flame_particle_count_max must be >= 0, got {self.fire_flame_particle_count_max}"
            )
        if self.fire_flame_spawn_rate < 0:
            raise ValueError(f"fire_flame_spawn_rate must be >= 0, got {self.fire_flame_spawn_rate}")
        if not (0 <= self.fire_spark_burst_chance <= 1):
            raise ValueError(f"fire_spark_burst_chance must be in [0, 1], got {self.fire_spark_burst_chance}")
        if self.fire_spark_burst_count < 0:
            raise ValueError(f"fire_spark_burst_count must be >= 0, got {self.fire_spark_burst_count}")

        if self.ui_toolbar_height <= 0:
            raise ValueError(f"ui_toolbar_height must be > 0, got {self.ui_toolbar_height}")
        if not (0 <= self.ui_panel_alpha <= 1):
            raise ValueError(f"ui_panel_alpha must be in [0, 1], got {self.ui_panel_alpha}")
        if self.ui_icon_size <= 0:
            raise ValueError(f"ui_icon_size must be > 0, got {self.ui_icon_size}")


DEFAULT_CONFIG = AppConfig()

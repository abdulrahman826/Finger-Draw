"""Gesture classification for the Gesture Drawing Studio.

Everything here operates on plain numpy landmark arrays and plain data
structures -- no OpenCV/MediaPipe/PyAutoGUI calls -- so it's unit-testable
with hand-authored landmark fixtures and no camera hardware, matching this
project's established pattern (see fireball.py's now-removed distance/energy
logic, and hand_tracker.py's HandResult).
"""

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from config import AppConfig
from hand_tracker import (
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    HandResult,
)
from utils import hand_span, normalized_distance


class Gesture(Enum):
    NONE = auto()
    DRAW = auto()
    VICTORY = auto()
    PINCH = auto()
    OPEN_PALM = auto()
    FIST = auto()
    THUMBS_UP = auto()


@dataclass(frozen=True)
class FingerState:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool


@dataclass(frozen=True)
class GestureEvents:
    """The decided, already-debounced state for a single frame -- the only
    thing main.py/canvas.py/brushes need to know about hand gestures."""

    raw_gesture: Gesture
    hand_present: bool
    fingertip_norm: tuple[float, float] | None  # normalized (0..1) index tip position
    drawing_active: bool
    paused: bool
    cleared_this_frame: bool
    brush_switch_requested: bool
    palette_open: bool
    save_requested: bool


_NO_PREVIOUS_FINGERS = FingerState(False, False, False, False, False)


def fingers_extended(
    landmarks: np.ndarray, config: AppConfig, previous: FingerState | None = None
) -> FingerState:
    """Determine which fingers are extended, with a per-finger hysteresis
    band (extend > fold) so a finger hovering near straight can't flicker
    the boolean frame to frame -- between the two thresholds, the previous
    boolean is held rather than recomputed from scratch."""
    prev = previous if previous is not None else _NO_PREVIOUS_FINGERS
    wrist = landmarks[WRIST][:2]

    def ratio(tip_idx: int, pip_idx: int) -> float:
        tip_dist = np.linalg.norm(landmarks[tip_idx][:2] - wrist)
        pip_dist = np.linalg.norm(landmarks[pip_idx][:2] - wrist)
        return float(tip_dist / max(pip_dist, 1e-6))

    def with_hysteresis(r: float, was_extended: bool) -> bool:
        threshold = config.finger_extended_ratio_fold if was_extended else config.finger_extended_ratio_extend
        return r > threshold

    index = with_hysteresis(ratio(INDEX_TIP, INDEX_PIP), prev.index)
    middle = with_hysteresis(ratio(MIDDLE_TIP, MIDDLE_PIP), prev.middle)
    ring = with_hysteresis(ratio(RING_TIP, RING_PIP), prev.ring)
    pinky = with_hysteresis(ratio(PINKY_TIP, PINKY_PIP), prev.pinky)

    # The thumb doesn't flex toward the palm the way other fingers do, so
    # tip-to-wrist distance doesn't distinguish curled vs. extended well --
    # measure lateral displacement from its own MCP joint instead, span-
    # normalized so it scales with hand size/distance from camera.
    span = hand_span(landmarks, INDEX_MCP, PINKY_MCP)
    thumb_tip = landmarks[THUMB_TIP][:2]
    thumb_mcp = landmarks[THUMB_MCP][:2]
    thumb_lateral = abs(float(thumb_tip[0] - thumb_mcp[0])) / span
    thumb = thumb_lateral > config.thumb_extended_ratio

    return FingerState(thumb=thumb, index=index, middle=middle, ring=ring, pinky=pinky)


def pinch_distance(landmarks: np.ndarray, span: float) -> float:
    """Hand-span-normalized thumb-index distance."""
    return normalized_distance(landmarks, THUMB_TIP, INDEX_TIP, span)


def thumb_points_up(landmarks: np.ndarray, span: float) -> bool:
    """True when the thumb tip sits clearly above the wrist and the thumb's
    direction is more vertical than lateral -- distinguishes THUMBS_UP from
    an open thumb pointing sideways with the other 4 fingers folded."""
    wrist = landmarks[WRIST][:2]
    thumb_tip = landmarks[THUMB_TIP][:2]
    dx = float(thumb_tip[0] - wrist[0])
    dy = float(thumb_tip[1] - wrist[1])  # image y increases downward: "up" is negative dy
    return dy < -0.5 * span and abs(dy) > abs(dx)


def classify_raw_gesture(
    finger_state: FingerState,
    pinch_engaged: bool,
    thumb_vertical: bool,
) -> Gesture:
    """Classify a single frame's pose with a fixed priority order -- most-
    distinct/highest-cost-of-miss first, so ambiguous in-between poses can't
    misfire into the wrong gesture.

    PINCH is checked first as a *latched* boolean the caller maintains
    (hysteresis over the raw thumb-index distance), not a raw single-
    threshold test here -- this guarantees every frame from the moment the
    thumb starts approaching the index finger (crossing the trigger
    distance) until it separates back past the looser release distance
    reports PINCH, with no ambiguous single frame producing a stray draw
    stroke mid-approach.
    """
    fs = finger_state

    if pinch_engaged:
        return Gesture.PINCH

    if not any([fs.thumb, fs.index, fs.middle, fs.ring, fs.pinky]):
        return Gesture.FIST

    if fs.thumb and thumb_vertical and not any([fs.index, fs.middle, fs.ring, fs.pinky]):
        return Gesture.THUMBS_UP

    if all([fs.thumb, fs.index, fs.middle, fs.ring, fs.pinky]):
        return Gesture.OPEN_PALM

    if fs.index and fs.middle and not fs.ring and not fs.pinky:
        return Gesture.VICTORY

    if fs.index and not fs.middle and not fs.ring and not fs.pinky:
        return Gesture.DRAW

    return Gesture.NONE


class GestureRecognizer:
    """Stateful recognizer: turns per-frame raw poses into a single,
    debounced GestureEvents per frame. Each gesture gets exactly the
    debounce mechanism its risk profile needs -- see config.py's gesture
    field comments for the reasoning behind each one.
    """

    def __init__(self, config: AppConfig, num_brushes: int = 3):
        self._config = config
        self._num_brushes = num_brushes
        self._last_palette_close_time = float("-inf")
        self._last_victory_time = float("-inf")
        self._last_palm_time = float("-inf")
        self._last_thumbsup_time = float("-inf")
        self.reset()

    def reset(self) -> None:
        self._finger_state = _NO_PREVIOUS_FINGERS
        self._pinch_engaged = False
        self._palette_open = False
        self._paused = False
        self._fist_hold_start: float | None = None
        self._victory_count = 0
        self._palm_count = 0
        self._thumbsup_count = 0
        self._brush_index = 0
        self._last_t = 0.0

    def close_palette(self) -> None:
        """Called by main.py the instant a palette dwell-selection
        completes, so the recognizer's own palette level-state resets
        without needing another pinch."""
        self._palette_open = False
        self._last_palette_close_time = self._last_t

    def advance_brush_cycle(self) -> int:
        """Returns the new brush index after a victory edge; owned here so
        the cooldown state and the cycling index live together."""
        self._brush_index = (self._brush_index + 1) % self._num_brushes
        return self._brush_index

    def update(self, hand_result: HandResult, t: float) -> GestureEvents:
        self._last_t = t

        if not hand_result.present or hand_result.landmarks is None:
            self._on_hand_lost()
            return GestureEvents(
                raw_gesture=Gesture.NONE,
                hand_present=False,
                fingertip_norm=None,
                drawing_active=False,
                paused=self._paused,
                cleared_this_frame=False,
                brush_switch_requested=False,
                palette_open=self._palette_open,
                save_requested=False,
            )

        landmarks = hand_result.landmarks
        config = self._config
        span = hand_span(landmarks, INDEX_MCP, PINKY_MCP)

        finger_state = fingers_extended(landmarks, config, previous=self._finger_state)
        self._finger_state = finger_state

        dist = pinch_distance(landmarks, span)
        self._update_pinch_latch(dist, t)

        vertical = thumb_points_up(landmarks, span)
        raw = classify_raw_gesture(finger_state, self._pinch_engaged, vertical)

        cleared = self._update_fist_hold(raw, t)
        brush_switch = self._update_victory_edge(raw, t)
        self._update_palm_toggle(raw, t)
        save_requested = self._update_thumbsup(raw, t)

        fingertip_norm = (float(landmarks[INDEX_TIP][0]), float(landmarks[INDEX_TIP][1]))
        drawing_active = raw is Gesture.DRAW and not self._paused and not self._palette_open

        return GestureEvents(
            raw_gesture=raw,
            hand_present=True,
            fingertip_norm=fingertip_norm,
            drawing_active=drawing_active,
            paused=self._paused,
            cleared_this_frame=cleared,
            brush_switch_requested=brush_switch,
            palette_open=self._palette_open,
            save_requested=save_requested,
        )

    def _on_hand_lost(self) -> None:
        self._fist_hold_start = None
        self._victory_count = 0
        self._palm_count = 0
        self._thumbsup_count = 0
        self._pinch_engaged = False
        self._finger_state = _NO_PREVIOUS_FINGERS

    def _update_pinch_latch(self, dist: float, t: float) -> None:
        config = self._config
        if not self._pinch_engaged and dist < config.pinch_trigger_distance:
            self._pinch_engaged = True
            if t - self._last_palette_close_time >= config.pinch_cooldown_seconds:
                self._palette_open = True
        elif self._pinch_engaged and dist > config.pinch_release_distance:
            self._pinch_engaged = False

    def _update_fist_hold(self, raw: Gesture, t: float) -> bool:
        """Hold timer keyed directly off the raw per-frame pose, not a
        debounced/smoothed value -- any single non-FIST frame resets it
        immediately, since clearing the canvas is destructive and must
        never fire off stale state."""
        if raw is not Gesture.FIST:
            self._fist_hold_start = None
            return False
        if self._fist_hold_start is None:
            self._fist_hold_start = t
        if t - self._fist_hold_start >= self._config.fist_hold_seconds:
            self._fist_hold_start = None  # consume -- don't refire every frame while still held
            return True
        return False

    def _update_victory_edge(self, raw: Gesture, t: float) -> bool:
        config = self._config
        if raw is not Gesture.VICTORY:
            self._victory_count = 0
            return False
        self._victory_count += 1
        if (
            self._victory_count == config.victory_debounce_frames
            and t - self._last_victory_time >= config.victory_cooldown_seconds
        ):
            self._last_victory_time = t
            return True
        return False

    def _update_palm_toggle(self, raw: Gesture, t: float) -> None:
        config = self._config
        if raw is not Gesture.OPEN_PALM:
            self._palm_count = 0
            return
        self._palm_count += 1
        if (
            self._palm_count == config.palm_debounce_frames
            and t - self._last_palm_time >= config.palm_cooldown_seconds
        ):
            self._last_palm_time = t
            self._paused = not self._paused

    def _update_thumbsup(self, raw: Gesture, t: float) -> bool:
        config = self._config
        if raw is not Gesture.THUMBS_UP:
            self._thumbsup_count = 0
            return False
        self._thumbsup_count += 1
        if (
            self._thumbsup_count == config.thumbsup_debounce_frames
            and t - self._last_thumbsup_time >= config.thumbsup_cooldown_seconds
        ):
            self._last_thumbsup_time = t
            return True
        return False

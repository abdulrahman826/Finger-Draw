"""Unit tests for gesture_detector.py. Hand-authored (21,3) landmark
fixtures -- no camera or MediaPipe runtime needed. GestureRecognizer takes an
explicit `t` per update() call (no wall-clock reads inside the module), so
tests drive time deterministically just by passing whatever values they
want -- no monkeypatching required.
"""

import numpy as np
import pytest

from config import AppConfig
from gesture_detector import (
    FingerState,
    Gesture,
    GestureRecognizer,
    classify_raw_gesture,
    fingers_extended,
    pinch_distance,
    thumb_points_up,
)
from hand_tracker import HandResult

# --- Landmark fixture builder ----------------------------------------------------

WRIST_POS = (0.50, 0.95)

_OPEN_PALM = {
    0: WRIST_POS,
    1: (0.45, 0.85),
    2: (0.40, 0.80),   # thumb mcp
    3: (0.30, 0.72),
    4: (0.20, 0.65),   # thumb tip (extended, lateral)
    5: (0.45, 0.70),   # index mcp
    6: (0.45, 0.55),   # index pip
    7: (0.45, 0.45),
    8: (0.45, 0.35),   # index tip (extended)
    9: (0.50, 0.68),
    10: (0.50, 0.50),  # middle pip
    11: (0.50, 0.40),
    12: (0.50, 0.30),  # middle tip (extended)
    13: (0.55, 0.70),
    14: (0.55, 0.55),  # ring pip
    15: (0.55, 0.45),
    16: (0.55, 0.35),  # ring tip (extended)
    17: (0.65, 0.75),  # pinky mcp
    18: (0.65, 0.65),  # pinky pip
    19: (0.65, 0.58),
    20: (0.65, 0.50),  # pinky tip (extended)
}

_CURLED_TIP = {
    4: (0.40, 0.80),
    8: (0.45, 0.70),
    12: (0.50, 0.68),
    16: (0.55, 0.70),
    20: (0.65, 0.75),
}

_THUMBS_UP_TIP = (0.50, 0.60)  # directly above the wrist


def make_landmarks(curl: set[str] = frozenset(), pinch: bool = False, thumbs_up: bool = False) -> np.ndarray:
    """Build a (21, 3) landmark array. `curl` folds the named fingers
    ("thumb", "index", "middle", "ring", "pinky"); `pinch` brings the thumb
    tip to the index tip; `thumbs_up` points the thumb straight up from the
    wrist (overrides `curl`'s thumb entry, if any)."""
    positions = dict(_OPEN_PALM)
    finger_tip_id = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
    for finger in curl:
        tip_id = finger_tip_id[finger]
        positions[tip_id] = _CURLED_TIP[tip_id]
    if thumbs_up:
        positions[4] = _THUMBS_UP_TIP
    if pinch:
        positions[4] = positions[8]

    lm = np.zeros((21, 3), dtype=np.float32)
    for idx, (x, y) in positions.items():
        lm[idx] = [x, y, 0.0]
    return lm


def make_hand_result(**kwargs) -> HandResult:
    return HandResult(present=True, landmarks=make_landmarks(**kwargs), handedness="Right", score=0.95)


NO_HAND = HandResult(present=False, landmarks=None, handedness=None, score=0.0)


@pytest.fixture
def config() -> AppConfig:
    return AppConfig()


# --- fingers_extended --------------------------------------------------------------


def test_fingers_extended_open_palm(config):
    fs = fingers_extended(make_landmarks(), config)
    assert (fs.thumb, fs.index, fs.middle, fs.ring, fs.pinky) == (True, True, True, True, True)


def test_fingers_extended_fist(config):
    fs = fingers_extended(make_landmarks(curl={"thumb", "index", "middle", "ring", "pinky"}), config)
    assert (fs.thumb, fs.index, fs.middle, fs.ring, fs.pinky) == (False, False, False, False, False)


def test_fingers_extended_victory(config):
    fs = fingers_extended(make_landmarks(curl={"thumb", "ring", "pinky"}), config)
    assert fs.index is True and fs.middle is True
    assert fs.ring is False and fs.pinky is False


def test_fingers_extended_hysteresis_holds_previous_near_the_boundary(config):
    """A ratio strictly between finger_extended_ratio_fold and
    finger_extended_ratio_extend must hold the previous boolean rather than
    flip, in either direction."""
    wrist = np.array(WRIST_POS)
    index_pip = np.array(_OPEN_PALM[6])
    pip_dist = np.linalg.norm(index_pip - wrist)
    mid_ratio = (config.finger_extended_ratio_fold + config.finger_extended_ratio_extend) / 2
    direction = (index_pip - wrist) / np.linalg.norm(index_pip - wrist)
    boundary_tip = wrist + direction * pip_dist * mid_ratio

    lm = make_landmarks()
    lm[8] = [boundary_tip[0], boundary_tip[1], 0.0]

    was_extended = fingers_extended(lm, config, previous=FingerState(True, True, True, True, True))
    was_folded = fingers_extended(lm, config, previous=FingerState(False, False, False, False, False))
    assert was_extended.index is True
    assert was_folded.index is False


# --- pinch_distance / thumb_points_up -----------------------------------------------


def test_pinch_distance_small_when_pinching(config):
    from utils import hand_span

    lm = make_landmarks(curl={"middle", "ring", "pinky"}, pinch=True)
    span = hand_span(lm, 5, 17)
    assert pinch_distance(lm, span) < config.pinch_trigger_distance


def test_pinch_distance_large_when_open(config):
    from utils import hand_span

    lm = make_landmarks()
    span = hand_span(lm, 5, 17)
    assert pinch_distance(lm, span) > config.pinch_release_distance


def test_thumb_points_up_true_for_thumbs_up_pose():
    from utils import hand_span

    lm = make_landmarks(curl={"index", "middle", "ring", "pinky"}, thumbs_up=True)
    span = hand_span(lm, 5, 17)
    assert thumb_points_up(lm, span) is True


def test_thumb_points_up_false_for_open_palm():
    from utils import hand_span

    lm = make_landmarks()
    span = hand_span(lm, 5, 17)
    assert thumb_points_up(lm, span) is False


# --- classify_raw_gesture: one case per supported pose ------------------------------


@pytest.mark.parametrize(
    "curl,pinch,thumbs_up,expected",
    [
        ({"thumb", "index", "middle", "ring", "pinky"}, False, False, Gesture.FIST),
        (set(), False, False, Gesture.OPEN_PALM),
        ({"thumb", "ring", "pinky"}, False, False, Gesture.VICTORY),
        ({"thumb", "middle", "ring", "pinky"}, False, False, Gesture.DRAW),
        ({"index", "middle", "ring", "pinky"}, False, True, Gesture.THUMBS_UP),
    ],
)
def test_classify_raw_gesture_by_pose(config, curl, pinch, thumbs_up, expected):
    from utils import hand_span

    lm = make_landmarks(curl=curl, pinch=pinch, thumbs_up=thumbs_up)
    span = hand_span(lm, 5, 17)
    fs = fingers_extended(lm, config)
    vertical = thumb_points_up(lm, span)
    assert classify_raw_gesture(fs, pinch_engaged=False, thumb_vertical=vertical) is expected


def test_classify_raw_gesture_pinch_engaged_takes_priority_over_everything(config):
    """Even with index independently reading "extended" (as it would mid-
    pinch), an engaged pinch latch must win -- this is what prevents a
    stray draw stroke while the thumb is approaching the index finger."""
    fs = FingerState(thumb=True, index=True, middle=False, ring=False, pinky=False)
    assert classify_raw_gesture(fs, pinch_engaged=True, thumb_vertical=False) is Gesture.PINCH


def test_classify_raw_gesture_draw_and_victory_are_structurally_exclusive(config):
    draw_fs = FingerState(thumb=True, index=True, middle=False, ring=False, pinky=False)
    victory_fs = FingerState(thumb=True, index=True, middle=True, ring=False, pinky=False)
    assert classify_raw_gesture(draw_fs, pinch_engaged=False, thumb_vertical=False) is Gesture.DRAW
    assert classify_raw_gesture(victory_fs, pinch_engaged=False, thumb_vertical=False) is Gesture.VICTORY


# --- GestureRecognizer: pinch -> palette (hysteresis latch + cooldown) -------------


def test_recognizer_pinch_opens_palette(config):
    recognizer = GestureRecognizer(config)
    pinch_hand = make_hand_result(curl={"middle", "ring", "pinky"}, pinch=True)
    events = recognizer.update(pinch_hand, t=0.0)
    assert events.palette_open is True
    assert events.raw_gesture is Gesture.PINCH


def test_recognizer_palette_stays_open_until_explicitly_closed(config):
    recognizer = GestureRecognizer(config)
    pinch_hand = make_hand_result(curl={"middle", "ring", "pinky"}, pinch=True)
    open_hand = make_hand_result()

    recognizer.update(pinch_hand, t=0.0)
    # Releasing the pinch does not, by itself, close the palette -- only
    # close_palette() (called by main.py after a dwell-select) does.
    events = recognizer.update(open_hand, t=0.1)
    assert events.palette_open is True

    recognizer.close_palette()
    events = recognizer.update(open_hand, t=0.2)
    assert events.palette_open is False


def test_recognizer_pinch_cooldown_blocks_immediate_reopen(config):
    recognizer = GestureRecognizer(config)
    pinch_hand = make_hand_result(curl={"middle", "ring", "pinky"}, pinch=True)
    open_hand = make_hand_result()

    recognizer.update(pinch_hand, t=0.0)
    recognizer.close_palette()
    recognizer.update(open_hand, t=0.01)

    # Re-pinch immediately, well within pinch_cooldown_seconds.
    events = recognizer.update(pinch_hand, t=0.02)
    assert events.palette_open is False

    # Re-pinch again after the cooldown has elapsed.
    recognizer.update(open_hand, t=config.pinch_cooldown_seconds + 0.05)
    events = recognizer.update(pinch_hand, t=config.pinch_cooldown_seconds + 0.06)
    assert events.palette_open is True


def test_recognizer_drawing_suppressed_while_palette_open(config):
    recognizer = GestureRecognizer(config)
    pinch_hand = make_hand_result(curl={"middle", "ring", "pinky"}, pinch=True)
    draw_hand = make_hand_result(curl={"thumb", "middle", "ring", "pinky"})

    recognizer.update(pinch_hand, t=0.0)
    events = recognizer.update(draw_hand, t=0.1)
    assert events.palette_open is True
    assert events.drawing_active is False


# --- GestureRecognizer: victory -> brush cycle (edge-trigger + cooldown) -----------


def test_recognizer_victory_fires_once_per_gesture(config):
    recognizer = GestureRecognizer(config)
    victory_hand = make_hand_result(curl={"thumb", "ring", "pinky"})

    fired = [
        recognizer.update(victory_hand, t=i * 0.03).brush_switch_requested
        for i in range(config.victory_debounce_frames + 5)
    ]
    assert fired.count(True) == 1


def test_recognizer_victory_requires_a_fresh_gesture_to_fire_again(config):
    recognizer = GestureRecognizer(config)
    victory_hand = make_hand_result(curl={"thumb", "ring", "pinky"})
    draw_hand = make_hand_result(curl={"thumb", "middle", "ring", "pinky"})

    t = 0.0
    for _ in range(config.victory_debounce_frames):
        t += 0.03
        first_fire = recognizer.update(victory_hand, t=t).brush_switch_requested
    assert first_fire is True

    # Return to a non-victory pose, then victory again after the cooldown.
    t += 0.03
    recognizer.update(draw_hand, t=t)
    t += config.victory_cooldown_seconds + 0.1
    for _ in range(config.victory_debounce_frames):
        t += 0.03
        second_fire = recognizer.update(victory_hand, t=t).brush_switch_requested
    assert second_fire is True


def test_recognizer_advance_brush_cycle_wraps_around():
    recognizer = GestureRecognizer(AppConfig(), num_brushes=3)
    assert [recognizer.advance_brush_cycle() for _ in range(4)] == [1, 2, 0, 1]


# --- GestureRecognizer: open palm -> pause toggle (edge-trigger + cooldown) --------


def test_recognizer_palm_toggles_pause_once_per_flash(config):
    recognizer = GestureRecognizer(config)
    palm_hand = make_hand_result()

    fired = []
    for i in range(config.palm_debounce_frames + 3):
        events = recognizer.update(palm_hand, t=i * 0.03)
        fired.append(events.paused)
    # Paused flips to True exactly once and then stays True (no further
    # toggles while the palm is held, since the count only equals the
    # debounce threshold on a single frame).
    assert fired.count(True) == len(fired) - config.palm_debounce_frames + 1


# --- GestureRecognizer: fist hold -> clear canvas (raw-pose-keyed timer) -----------


def test_recognizer_fist_hold_requires_full_duration(config):
    recognizer = GestureRecognizer(config)
    fist_hand = make_hand_result(curl={"thumb", "index", "middle", "ring", "pinky"})

    events = recognizer.update(fist_hand, t=0.0)
    assert events.cleared_this_frame is False

    events = recognizer.update(fist_hand, t=config.fist_hold_seconds - 0.05)
    assert events.cleared_this_frame is False

    events = recognizer.update(fist_hand, t=config.fist_hold_seconds + 0.05)
    assert events.cleared_this_frame is True


def test_recognizer_fist_hold_resets_on_any_interruption(config):
    """Critical: a single non-FIST frame injected mid-hold must reset the
    timer -- clearing the canvas is destructive and must never fire off a
    debounced/stale gesture value."""
    recognizer = GestureRecognizer(config)
    fist_hand = make_hand_result(curl={"thumb", "index", "middle", "ring", "pinky"})
    palm_hand = make_hand_result()

    recognizer.update(fist_hand, t=0.0)
    recognizer.update(fist_hand, t=config.fist_hold_seconds - 0.05)

    # Interruption: one open-palm frame partway through the hold.
    recognizer.update(palm_hand, t=config.fist_hold_seconds - 0.02)

    # Re-enter fist -- must NOT immediately fire just because enough total
    # wall-clock time has passed since the first fist frame.
    recognizer.update(fist_hand, t=config.fist_hold_seconds + 0.01)
    events = recognizer.update(fist_hand, t=config.fist_hold_seconds + 0.03)
    assert events.cleared_this_frame is False


# --- GestureRecognizer: thumbs up -> save (debounce frames + cooldown) -------------


def test_recognizer_thumbsup_fires_after_debounce_frames(config):
    recognizer = GestureRecognizer(config)
    thumbsup_hand = make_hand_result(curl={"index", "middle", "ring", "pinky"}, thumbs_up=True)

    fired = [
        recognizer.update(thumbsup_hand, t=i * 0.03).save_requested
        for i in range(config.thumbsup_debounce_frames + 3)
    ]
    assert fired.count(True) == 1


def test_recognizer_thumbsup_cooldown_blocks_resave_within_window(config):
    recognizer = GestureRecognizer(config)
    thumbsup_hand = make_hand_result(curl={"index", "middle", "ring", "pinky"}, thumbs_up=True)
    draw_hand = make_hand_result(curl={"thumb", "middle", "ring", "pinky"})

    t = 0.0
    for _ in range(config.thumbsup_debounce_frames):
        events = recognizer.update(thumbsup_hand, t=t)
        t += 0.03
    assert events.save_requested is True

    # Drop the pose and re-climb to the debounce threshold again, still
    # within the cooldown window -- exercising the cooldown itself, not
    # just the debounce-count reset.
    t += 0.03
    recognizer.update(draw_hand, t=t)
    t += 0.03
    for _ in range(config.thumbsup_debounce_frames):
        events = recognizer.update(thumbsup_hand, t=t)
        t += 0.03
    assert events.save_requested is False

    # After the cooldown has elapsed, re-climbing should fire again.
    t += config.thumbsup_cooldown_seconds
    recognizer.update(draw_hand, t=t)
    t += 0.03
    for _ in range(config.thumbsup_debounce_frames):
        events = recognizer.update(thumbsup_hand, t=t)
        t += 0.03
    assert events.save_requested is True


# --- GestureRecognizer: hand loss resets transient state ---------------------------


def test_recognizer_hand_loss_reports_not_present_and_resets_counters(config):
    recognizer = GestureRecognizer(config)
    victory_hand = make_hand_result(curl={"thumb", "ring", "pinky"})

    recognizer.update(victory_hand, t=0.0)
    recognizer.update(victory_hand, t=0.03)
    events = recognizer.update(NO_HAND, t=0.06)
    assert events.hand_present is False
    assert events.drawing_active is False
    assert events.fingertip_norm is None

    # Victory counter must have reset -- re-entering victory now needs the
    # full debounce count again, not just one more frame.
    events = recognizer.update(victory_hand, t=0.09)
    assert events.brush_switch_requested is False

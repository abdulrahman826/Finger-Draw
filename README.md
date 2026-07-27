# GestureOS -- Gesture Drawing Studio

A real-time air-drawing app controlled entirely by hand gestures via webcam,
built with OpenCV, MediaPipe Hands, and NumPy. Point at the air to paint;
switch between three distinct brush styles -- Classic, Neon, and Fire --
without touching a keyboard or mouse.

## Features

- Draw in the air by extending your index finger; strokes are smoothed and
  interpolated so fast movement never breaks into a dotted line.
- Three brush modes, each a fully independent rendering style:
  - **Classic** -- a smooth, anti-aliased ink line.
  - **Neon** -- a glowing, pulsing light trail with bloom and motion blur.
  - **Fire** -- a trailing flame emitter (flame licks, embers, rising smoke)
    that fades out behind the fingertip rather than leaving a static line.
- A reusable vectorized particle engine (`particles/`) powers Fire's flame/
  ember/smoke effects and Neon's motion trail.
- A full gesture vocabulary for hands-free control (see table below).
- A modern translucent toolbar (FPS, brush icon/name/size, current color,
  gesture status) and a pinch-to-open, dwell-to-select color palette --
  no native OpenCV buttons/trackbars.

## Requirements

- Windows 10/11 (primary target; also runs on macOS/Linux, though the setup
  notes below are Windows-specific).
- Python 3.10+
- A webcam (physical or virtual, e.g. DroidCam/OBS).

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```powershell
python main.py
```

A preview window opens showing your camera feed with the active brush's
canvas composited on top, plus a bottom toolbar. Point your index finger
(others folded) and move it to draw. Press `ESC` in the preview window, or
`Ctrl+C` in the terminal, to exit.

## Gesture reference

| Gesture | Action |
|---|---|
| Index finger extended, others folded | Draw with the active brush |
| Victory sign (index + middle extended) | Cycle brush: Classic -> Neon -> Fire -> Classic |
| Thumb + index pinch | Open the color palette |
| Hover the fingertip over a swatch for ~0.4s | Select that color (palette closes automatically) |
| Open palm (all 5 fingers extended) | Toggle pause / resume drawing |
| Fist held for ~0.6s | Clear the canvas |
| Thumbs up | Save the current drawing as a timestamped PNG to `drawings/` |

## Configuration

Every tunable lives in `config.py`'s `AppConfig` dataclass, grouped by
concern. Notable ones to tune:

- `finger_extended_ratio_extend` / `_fold` -- the hysteresis band that
  decides when a finger counts as extended vs. folded; widen the gap if
  gestures flicker between two classifications.
- `pinch_trigger_distance` / `pinch_release_distance` -- how close/far apart
  your thumb and index finger need to be to open the palette and to
  release it.
- `fist_hold_seconds` -- how long a fist must be held before the canvas
  clears (deliberately not instant, so it can't fire by accident).
- `neon_glow_intensity`, `neon_trail_decay`, `neon_pulse_*` -- Neon's bloom
  strength, how quickly its motion trail fades, and its color pulse.
- `fire_flame_spawn_rate`, `fire_spark_burst_chance` -- how dense Fire's
  flame trail is and how often random ember bursts occur.
- `brush_size_default` / `_min` / `_max` -- stroke thickness.
- `show_preview` -- set to `False` to run headless, which reduces per-frame
  overhead.

## Running tests

The gesture classification, canvas/stroke interpolation, particle physics,
brush logic, and compositing math are all pure functions/classes with no
camera or MediaPipe dependency, so they're covered by a fast unit test
suite (only `camera.py`'s and `hand_tracker.py`'s actual I/O is untested by
design -- everything downstream of a `HandResult` is):

```powershell
pytest tests/ -v
```

## Architecture

```
camera.py            Webcam capture (auto-detects real vs. virtual cameras)
hand_tracker.py       MediaPipe Hands wrapper -> HandResult
gesture_detector.py   Finger-pose classification + debounced GestureRecognizer
canvas.py             Persistent ink surface, stroke smoothing/interpolation
brushes/              BaseBrush + Classic/Neon/Fire
particles/            Vectorized particle engine (spawn/update/cull)
effects.py            Cached-sprite stamping, bloom, motion blur, compositing
renderer.py           Camera -> Canvas -> Particles -> Glow compositing
ui.py                 Toolbar + color palette overlay
config.py             Every tunable, grouped by concern, with validation
main.py               Wires everything into the real-time loop
```

## Known limitations

- Only one hand is tracked at a time (`max_num_hands=1` in `config.py`).
- The color palette and brush cycling share the same index-fingertip
  tracking as drawing; the gesture recognizer's pinch/victory/fist priority
  ordering is what keeps them from colliding (see `gesture_detector.py`).

## Notes on the MediaPipe version pin

`requirements.txt` pins `mediapipe==0.10.14` deliberately (not a range).
MediaPipe removed the legacy `mp.solutions.hands` API (which this project
uses for its simplicity and built-in landmark drawing utilities) starting
with later 0.10.x releases in favor of the newer Tasks API
(`mp.tasks.vision.HandLandmarker`). Installing a newer mediapipe version will
break `hand_tracker.py` with `AttributeError: module 'mediapipe' has no
attribute 'solutions'`.

## Troubleshooting

- **Camera doesn't open / wrong camera opens**: `camera.py` auto-detects by
  scanning indices and preferring the highest one that returns real (non-
  blank) frames, which favors an added virtual camera (DroidCam/OBS) over a
  built-in one. Set `camera_index` in `config.py` (or the
  `GESTUREOS_CAMERA_INDEX` environment variable / a `.env` file) to pin a
  specific device.
- **Gestures misfire or don't register**: check the on-screen gesture status
  in the toolbar to see what's currently being classified, then tune the
  relevant hysteresis/threshold in `config.py`'s gesture section.
- **Drawing looks tiny relative to the window**: this was a real bug fixed
  in `camera.py` -- every captured frame is resized to `frame_width`/
  `frame_height` regardless of the camera's native resolution, since brush
  sizes and particle effects are calibrated in absolute pixels against that
  configured resolution.
- **Antivirus/EDR flags the app**: unlikely with this version (no
  programmatic mouse/keyboard control), but some security software
  heuristically flags any webcam-driven automation.
- **Low FPS**: try lowering `frame_width`/`frame_height` in `config.py`, or
  set `show_preview: False` to skip rendering the debug window.

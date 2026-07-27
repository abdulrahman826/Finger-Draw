"""Webcam capture wrapper.

Isolates all cv2.VideoCapture I/O behind a small class so the rest of the
application never touches OpenCV's capture API directly.
"""

import logging
import sys
import time

import cv2
import numpy as np

from config import AppConfig

logger = logging.getLogger(__name__)

_BACKEND_NAMES = {
    cv2.CAP_DSHOW: "DSHOW",
    cv2.CAP_MSMF: "MSMF",
    cv2.CAP_ANY: "ANY",
}


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read from."""


class Camera:
    """Thin wrapper around cv2.VideoCapture with Windows-friendly defaults."""

    _READ_RETRIES = 3
    _READ_RETRY_DELAY = 0.01
    _REOPEN_DELAY = 1.0
    _PROBE_RETRIES = 5
    _PROBE_RETRY_DELAY = 0.1
    # Content probing (backend selection) gets a longer window than a plain
    # liveness probe: a backend that's about to work (e.g. MSMF for a
    # DroidCam-style virtual camera) can take a second or so to start
    # delivering real frames after opening.
    _CONTENT_PROBE_RETRIES = 15
    _CONTENT_PROBE_DELAY = 0.15
    # A frame at or below these is treated as a device's blank/"no signal"
    # placeholder rather than real video (see _probe_content).
    _BLANK_MEAN_THRESHOLD = 3.0
    _BLANK_STD_THRESHOLD = 3.0

    def __init__(self, config: AppConfig):
        self._config = config
        self._cap: cv2.VideoCapture | None = None
        self._index: int | None = None
        self._backend: int | None = None

    def open(self) -> None:
        """Open the configured camera device.

        Tries DirectShow first on Windows (it starts faster and is less
        prone to intermittent black frames than Media Foundation with most
        common webcams), but automatically falls back to Media Foundation
        for a given device if DirectShow only ever returns a blank frame --
        this happens with some virtual-camera drivers (observed with
        DroidCam) whose DirectShow filter reports successful reads but
        never delivers real video, while their Media Foundation path works
        fine. See _open_best_backend / _probe_content.

        Some DirectShow drivers corrupt the whole capture stream the moment
        *any* cv2.VideoCapture.set() call is made -- even setting a property
        to the value it already has -- after which every read() fails. To
        stay robust across that hardware variance: skip a set() when the
        device is already at the desired value, and when a set() is
        necessary, verify frames still flow afterward and transparently
        reopen at native settings if it broke capture.
        """
        self._index, self._backend, cap = self._acquire_capture()

        native_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        native_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if native_w != self._config.frame_width or native_h != self._config.frame_height:
            self._safe_set(cap, cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
            self._safe_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
            if not self._probe_read(cap):
                logger.warning(
                    "Setting resolution to %sx%s broke frame capture on this device; "
                    "reopening at its native resolution instead",
                    self._config.frame_width, self._config.frame_height,
                )
                cap.release()
                time.sleep(self._REOPEN_DELAY)
                cap = self._open_capture(self._backend, self._index)

        if self._config.capture_fps_target:
            self._safe_set(cap, cv2.CAP_PROP_FPS, self._config.capture_fps_target)
            if not self._probe_read(cap):
                logger.warning(
                    "Setting FPS to %s broke frame capture on this device; "
                    "reopening without an explicit FPS request",
                    self._config.capture_fps_target,
                )
                cap.release()
                time.sleep(self._REOPEN_DELAY)
                cap = self._open_capture(self._backend, self._index)

        actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if actual_w != self._config.frame_width or actual_h != self._config.frame_height:
            logger.warning(
                "Camera driver did not honor requested resolution %sx%s; using %sx%s",
                self._config.frame_width, self._config.frame_height, actual_w, actual_h,
            )

        self._cap = cap
        backend_name = _BACKEND_NAMES.get(self._backend, str(self._backend))
        logger.info("Camera %s opened via %s at %sx%s @ %sfps (requested %sfps)",
                     self._index, backend_name, actual_w, actual_h, actual_fps,
                     self._config.capture_fps_target)

    @staticmethod
    def _candidate_backends() -> list[int]:
        """Backends to try, in preference order, for a device index."""
        if sys.platform == "win32":
            return [cv2.CAP_DSHOW, cv2.CAP_MSMF]
        return [cv2.CAP_ANY]

    def _acquire_capture(self) -> tuple[int, int, cv2.VideoCapture]:
        """Pick which camera device to use and return it already opened.

        If the user configured an explicit index (via AppConfig.camera_index,
        GESTUREOS_CAMERA_INDEX, or a .env file), that index is opened
        directly and no scanning happens.

        Otherwise, probe indices 0..camera_scan_range, keeping every index
        that yields at least a frame. Among those, the highest index is
        chosen: added cameras (USB webcams, DroidCam/OBS virtual cams)
        typically enumerate after any built-in one, so this approximates
        "prefer the external/virtual webcam" without needing device-name
        lookups. Losing candidates are released, but the winning capture is
        handed back and reused as-is -- some virtual-camera drivers (notably
        DroidCam) don't reliably survive being closed and immediately
        reopened, which previously showed up as corrupted frames or a
        "camera already in use" error on the next run.
        """
        if self._config.camera_index is not None:
            idx = self._config.camera_index
            logger.info("Using manually configured camera index %d", idx)
            print(f"[Camera] Using manually configured camera index {idx}")
            result = self._open_best_backend(idx)
            if result is None:
                raise CameraError(
                    f"Could not open camera index {idx}. "
                    "Check that it is connected and not in use by another application."
                )
            backend, cap = result
            return idx, backend, cap

        candidates: dict[int, tuple[int, cv2.VideoCapture]] = {}
        for idx in range(self._config.camera_scan_range + 1):
            result = self._open_best_backend(idx)
            if result is not None:
                candidates[idx] = result

        if not candidates:
            raise CameraError(
                f"No camera detected (scanned indices 0-{self._config.camera_scan_range}). "
                "Make sure a webcam is connected or your virtual camera app (e.g. DroidCam) "
                "is running, then try again. You can also set AppConfig.camera_index, the "
                "GESTUREOS_CAMERA_INDEX environment variable, or a .env file to pick a camera "
                "manually."
            )

        selected = max(candidates)
        for idx, (_, cap) in candidates.items():
            if idx != selected:
                cap.release()

        logger.info("Auto-detected camera index %d (candidates: %s)", selected, sorted(candidates))
        print(f"[Camera] Auto-detected cameras at indices {sorted(candidates)}; selected index {selected}")
        backend, cap = candidates[selected]
        return selected, backend, cap

    def _open_best_backend(self, index: int) -> tuple[int, cv2.VideoCapture] | None:
        """Try each candidate backend for `index`, preferring one that
        returns real (non-blank) video. Falls back to any backend that at
        least opens and returns frames if none produce content that passes
        the blank check, so a device is never rejected outright just for
        showing a dark scene."""
        fallback: tuple[int, cv2.VideoCapture] | None = None
        for backend in self._candidate_backends():
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            has_frames, has_real_content = self._probe_content(cap)
            if has_real_content:
                if fallback is not None:
                    fallback[1].release()
                return backend, cap
            if has_frames:
                # Keep the most recently tried backend that at least
                # produces frames, in case none of them clear the
                # real-content bar within the probe window.
                if fallback is not None:
                    fallback[1].release()
                fallback = (backend, cap)
            else:
                cap.release()
        return fallback

    def _open_capture(self, backend: int, index: int) -> cv2.VideoCapture:
        # Escalating backoff: some virtual-camera drivers (notably DroidCam)
        # take well over a second to fully release a device before it can be
        # reopened, so a single short retry isn't enough.
        delays = [0.0, self._REOPEN_DELAY, self._REOPEN_DELAY * 2, self._REOPEN_DELAY * 3]
        for delay in delays:
            if delay:
                time.sleep(delay)
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                return cap
            cap.release()

        raise CameraError(
            f"Could not open camera index {index}. "
            "Check that it is connected and not in use by another application."
        )

    @staticmethod
    def _safe_set(cap: cv2.VideoCapture, prop: int, value: float) -> None:
        """cv2.VideoCapture.set() can raise instead of returning False on
        some DirectShow drivers (observed with DroidCam's virtual camera --
        setting FPS raised a C++ exception outright). Swallow that here so
        the caller's subsequent probe-read decides whether a reopen is
        needed, exactly as it would for an ordinary failed set()."""
        try:
            cap.set(prop, value)
        except cv2.error as exc:
            logger.debug("cv2.VideoCapture.set(%s, %s) raised: %s", prop, value, exc)

    @classmethod
    def _probe_content(cls, cap: cv2.VideoCapture) -> tuple[bool, bool]:
        """Read a few frames, checking both that frames arrive at all and
        that at least one looks like real video rather than a device's
        blank/"no signal" placeholder.

        DroidCam's DirectShow filter is the motivating case: it reports a
        successful read but delivers a near-uniform black frame (aside from
        a small logo) while its device isn't actively streaming, whereas its
        Media Foundation path delivers the real feed. A near-zero mean and
        standard deviation across the whole frame reliably flags that
        placeholder without misfiring on an ordinary dark room, which still
        carries sensor noise.

        Returns (has_frames, has_real_content).
        """
        has_frames = False
        for _ in range(cls._CONTENT_PROBE_RETRIES):
            ok, frame = cap.read()
            if ok and frame is not None:
                has_frames = True
                if frame.mean() > cls._BLANK_MEAN_THRESHOLD or frame.std() > cls._BLANK_STD_THRESHOLD:
                    return True, True
            time.sleep(cls._CONTENT_PROBE_DELAY)
        return has_frames, False

    @classmethod
    def _probe_read(cls, cap: cv2.VideoCapture) -> bool:
        """Verification read used after a property change during open(), to
        confirm it didn't break the capture stream.

        Retries briefly: network/virtual cameras (e.g. DroidCam) can take a
        moment to recover from a property change, and treating one slow
        frame as permanent breakage caused unnecessary close+reopen cycles
        that the driver didn't handle well.
        """
        for _ in range(cls._PROBE_RETRIES):
            ok, frame = cap.read()
            if ok and frame is not None:
                return True
            time.sleep(cls._PROBE_RETRY_DELAY)
        return False

    def read(self) -> np.ndarray:
        """Read a single BGR frame, retrying briefly on transient failures.

        Resized to the configured frame_width/frame_height when the device
        didn't honor the requested resolution (see the warning logged in
        open()) -- every pixel-based size in the app (fireball radius,
        particle sizes, HUD text position) is calibrated against that
        configured resolution, so letting a driver silently substitute a
        much larger native resolution (observed with DroidCam delivering
        2560x1440 instead of the requested 640x480) would shrink those
        fixed-pixel sizes to a barely-visible fraction of the frame.
        """
        if self._cap is None:
            raise CameraError("Camera.read() called before open()")

        target_size = (self._config.frame_width, self._config.frame_height)
        last_error = None
        for attempt in range(self._READ_RETRIES):
            ok, frame = self._cap.read()
            if ok and frame is not None:
                if frame.shape[1::-1] != target_size:
                    frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
                if self._config.flip_horizontal:
                    frame = cv2.flip(frame, 1)
                return frame
            last_error = f"attempt {attempt + 1}/{self._READ_RETRIES} returned ok={ok}"
            time.sleep(self._READ_RETRY_DELAY)

        raise CameraError(f"Failed to read frame from camera after retries ({last_error})")

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera released")

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

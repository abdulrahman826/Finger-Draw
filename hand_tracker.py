"""MediaPipe Hands wrapper.

Converts MediaPipe's protobuf landmark results into a plain HandResult
dataclass (a numpy array of landmarks) so downstream logic (gesture.py) has
zero MediaPipe dependency and is trivially unit-testable with hand-built
landmark arrays.
"""

import logging
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.framework.formats import landmark_pb2

from config import AppConfig

logger = logging.getLogger(__name__)


class HandTrackerError(RuntimeError):
    """Raised when the MediaPipe Hands model fails to initialize."""


@dataclass
class HandResult:
    """Result of running hand detection on a single frame."""

    present: bool
    landmarks: np.ndarray | None  # shape (21, 3): x, y normalized [0,1], z relative depth
    handedness: str | None
    score: float


# MediaPipe's fixed landmark indices, named for readability in gesture.py.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20
THUMB_MCP = 2


class HandTracker:
    """Runs MediaPipe Hands inference on individual frames."""

    def __init__(self, config: AppConfig):
        self._config = config
        self._hands = None
        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

    def init(self) -> None:
        try:
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self._config.max_num_hands,
                model_complexity=self._config.model_complexity,
                min_detection_confidence=self._config.min_detection_confidence,
                min_tracking_confidence=self._config.min_tracking_confidence,
            )
        except Exception as exc:
            raise HandTrackerError(
                "Failed to initialize MediaPipe Hands. Verify the mediapipe package "
                "is installed correctly for this Python version."
            ) from exc
        logger.info("MediaPipe Hands initialized (model_complexity=%s)", self._config.model_complexity)

    def process(self, frame_bgr: np.ndarray) -> HandResult:
        """Run inference on a single BGR frame. Never raises for "no hand"."""
        if self._hands is None:
            raise HandTrackerError("HandTracker.process() called before init()")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            return HandResult(present=False, landmarks=None, handedness=None, score=0.0)

        hand_landmarks = results.multi_hand_landmarks[0]
        landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32,
        )

        handedness = None
        score = 0.0
        if results.multi_handedness:
            classification = results.multi_handedness[0].classification[0]
            handedness = classification.label
            score = classification.score

        return HandResult(present=True, landmarks=landmarks, handedness=handedness, score=score)

    def draw(self, frame_bgr: np.ndarray, result: HandResult) -> np.ndarray:
        """Overlay hand landmarks onto a frame for the preview window only."""
        if not result.present or result.landmarks is None:
            return frame_bgr

        # Rebuild a lightweight landmark-list protobuf MediaPipe's drawing
        # util expects, from our plain numpy array.
        proto_landmarks = landmark_pb2.NormalizedLandmarkList(
            landmark=[
                landmark_pb2.NormalizedLandmark(x=x, y=y, z=z)
                for x, y, z in result.landmarks
            ]
        )
        self._mp_drawing.draw_landmarks(
            frame_bgr,
            proto_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
            self._mp_styles.get_default_hand_landmarks_style(),
            self._mp_styles.get_default_hand_connections_style(),
        )
        return frame_bgr

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None
            logger.info("MediaPipe Hands closed")

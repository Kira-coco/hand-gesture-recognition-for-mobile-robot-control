"""CPU hand localization, geometric features, and the trained stage-one classifier.

Only complete RGB observations are used by inference. Ground-truth annotations
are deliberately absent from GestureRecognizer.predict's interface.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


ROOT = Path(__file__).resolve().parents[1]
GESTURE_TO_COMMAND = {"like": "FORWARD", "peace": "LEFT", "fist": "RIGHT", "palm": "STOP"}
COMMAND_TO_GESTURE = {value: key for key, value in GESTURE_TO_COMMAND.items()}
COMMANDS = ("FORWARD", "LEFT", "RIGHT", "STOP", "NO_COMMAND")
MOVEMENT_COMMANDS = {"FORWARD", "LEFT", "RIGHT"}
FEATURE_VERSION = "pixel_landmarks_distances_angles_v1"
FEATURE_SIZE = 288
_TRIANGLE_INDICES = np.triu_indices(21, 1)


def read_image(path: str | Path) -> np.ndarray:
    """Read image files, including paths containing non-ASCII Windows names."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def hand_features(hand: list, width: int, height: int) -> np.ndarray:
    """Translation/scale normalization retains thumb-up/down image orientation.

    Coordinates use the same pixel scale in x/y/z before wrist centering. Pairwise
    distances provide rotation/mirror-tolerant shape information; the normalized
    image-oriented coordinates preserve direction needed to separate like/dislike.
    """
    points = np.asarray(hand, dtype=np.float32)
    if points.shape != (21, 3):
        raise ValueError(f"Expected 21 xyz hand landmarks, got {points.shape}")
    points = points * np.asarray([width, height, width], dtype=np.float32)
    points -= points[0].copy()
    scale = max(float(np.linalg.norm(points[9])), float(np.linalg.norm(points[5] - points[17])), 1e-5)
    normalized = points / scale
    distances = np.linalg.norm(normalized[:, None] - normalized[None, :], axis=2)[_TRIANGLE_INDICES]
    angles = []
    for joints in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
                   (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)):
        for a, b, c in zip(joints, joints[1:], joints[2:]):
            u, v = normalized[a] - normalized[b], normalized[c] - normalized[b]
            angles.append(float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6)))
    features = np.concatenate((normalized.ravel(), distances, np.asarray(angles, dtype=np.float32)))
    if features.shape != (FEATURE_SIZE,) or not np.all(np.isfinite(features)):
        raise ValueError("Non-finite or unexpected hand features")
    return features.astype(np.float32)


def hand_box(hand: list) -> list[float]:
    points = np.asarray(hand, dtype=np.float32)
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    return [float(low[0]), float(low[1]), float(high[0] - low[0]), float(high[1] - low[1])]


class LandmarkExtractor:
    """The same automatic hand selection is used for training and deployment."""

    def __init__(self, model_asset: str | Path | None = None):
        model_asset = Path(model_asset or ROOT / "models" / "hand_landmarker.task")
        if not model_asset.is_file():
            raise FileNotFoundError(f"MediaPipe hand model is missing: {model_asset}")
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(model_asset), delegate=mp_python.BaseOptions.Delegate.CPU
            ),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(options)

    def extract(self, image: np.ndarray) -> dict:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError("Expected a non-empty HxWx3 BGR image")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        hands = [[[float(point.x), float(point.y), float(point.z)] for point in hand]
                 for hand in result.hand_landmarks]
        boxes = [hand_box(hand) for hand in hands]
        order = sorted(range(len(hands)), key=lambda index: boxes[index][2] * boxes[index][3], reverse=True)
        hands = [hands[index] for index in order]
        boxes = [boxes[index] for index in order]
        ambiguous = len(boxes) > 1 and boxes[1][2] * boxes[1][3] >= 0.8 * boxes[0][2] * boxes[0][3]
        feature = hand_features(hands[0], image.shape[1], image.shape[0]) if hands else None
        return {"hands": hands, "boxes": boxes, "feature": feature, "ambiguous": bool(ambiguous)}

    def close(self) -> None:
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def decide_command(probabilities: np.ndarray, classes: list | np.ndarray, thresholds: dict,
                   *, detected: bool = True, ambiguous: bool = False) -> dict:
    """Apply confidence/margin rejection; no-hand and ambiguous inputs cannot move."""
    if not detected:
        return {"command": "NO_COMMAND", "gesture": "NO_COMMAND", "confidence": 0.0,
                "accepted": False, "reason": "no_hand"}
    order = np.argsort(probabilities)[::-1]
    predicted = str(classes[order[0]])
    confidence = float(probabilities[order[0]])
    margin = confidence - float(probabilities[order[1]]) if len(order) > 1 else confidence
    gesture = COMMAND_TO_GESTURE.get(predicted, "NO_COMMAND")
    reason = "accepted"
    accepted = True
    if ambiguous:
        reason, accepted = "ambiguous_hands", False
    elif predicted == "NO_COMMAND":
        reason, accepted = "non_command_gesture", False
    elif predicted in MOVEMENT_COMMANDS and float(thresholds["movement"]) >= 1.0:
        reason, accepted = "movement_disabled", False
    elif confidence < float(thresholds["stop" if predicted == "STOP" else "movement"]):
        reason, accepted = "low_confidence", False
    elif margin < float(thresholds["margin"]):
        reason, accepted = "small_margin", False
    return {"command": predicted if accepted else "NO_COMMAND", "gesture": gesture,
            "confidence": confidence, "accepted": accepted, "reason": reason}


class GestureRecognizer:
    """Predict one robot command from a complete image using a local trained model."""

    def __init__(self, model_path: str | Path | None = None):
        model_path = Path(model_path or ROOT / "models" / "stage1_svm.joblib")
        if not model_path.is_file():
            raise FileNotFoundError(f"Train the stage-one model first; missing: {model_path}")
        self.bundle = joblib.load(model_path)
        if self.bundle.get("feature_version") != FEATURE_VERSION:
            raise ValueError("Feature version mismatch; retrain the stage-one model")
        self.pipeline = self.bundle["pipeline"]
        self.thresholds = self.bundle["thresholds"]
        self.extractor = LandmarkExtractor(model_path.parent / "hand_landmarker.task")

    def predict(self, image: np.ndarray) -> dict:
        started = perf_counter()
        observation = self.extractor.extract(image)
        if observation["feature"] is None:
            output = decide_command(np.empty(0), [], self.thresholds, detected=False)
        else:
            probabilities = self.pipeline.predict_proba(observation["feature"][None])[0]
            output = decide_command(probabilities, self.pipeline.classes_, self.thresholds,
                                    ambiguous=observation["ambiguous"])
        output["hands"] = observation["hands"]
        output["latency_ms"] = (perf_counter() - started) * 1000.0
        return output

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

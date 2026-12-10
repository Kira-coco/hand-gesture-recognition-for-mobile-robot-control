"""Rotation-tolerant geometric gestures for the optional live demonstration.

This is a separate live method, not a replacement for the SVM experiment.
Its quality value is a geometry margin, not a calibrated class probability.
"""

from __future__ import annotations

import math
from pathlib import Path
from time import monotonic, perf_counter

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


LONG_FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, value))))


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    first, second = a - b, c - b
    denominator = max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1e-12)
    return float(np.degrees(np.arccos(np.clip(np.dot(first, second) / denominator, -1, 1))))


def _finger(points: np.ndarray, ids: tuple[int, int, int, int]) -> dict:
    a, b, c, d = ids
    pip, dip = _angle(points[a], points[b], points[c]), _angle(points[b], points[c], points[d])
    length = sum(float(np.linalg.norm(points[y] - points[x])) for x, y in zip(ids, ids[1:]))
    straightness = float(np.linalg.norm(points[d] - points[a])) / max(length, 1e-12)
    extended = pip >= 150 and dip >= 140 and straightness >= .86
    folded = pip <= 140 and straightness <= .82
    return {
        "state": "E" if extended else "F" if folded else "?",
        "pip_degrees": pip, "dip_degrees": dip, "straightness": straightness,
        "extension_quality": min(_sigmoid((pip - 140) / 9), _sigmoid((dip - 125) / 10),
                                 _sigmoid((straightness - .78) / .035)),
        "fold_quality": min(_sigmoid((150 - pip) / 12), _sigmoid((.90 - straightness) / .06)),
    }


def _stop_fingers(points: np.ndarray, fingers: list[dict]) -> list[dict]:
    """Allow natural fingertip curl for STOP, without relaxing movement rules.

    The tip must still extend beyond the PIP joint away from the wrist. Together
    with chain straightness this rejects folded fingers, even when depth noise
    gives one of their joint angles an apparently straight value.
    """
    evidence = []
    for ids, finger in zip(LONG_FINGERS, fingers):
        reach = float(np.linalg.norm(points[ids[3]] - points[0])) / max(
            float(np.linalg.norm(points[ids[1]] - points[0])), 1e-12)
        is_open = (finger["pip_degrees"] >= 120 and finger["dip_degrees"] >= 110
                   and finger["straightness"] >= .78 and reach >= 1.10)
        quality = min(_sigmoid((finger["pip_degrees"] - 100) / 15),
                      _sigmoid((finger["dip_degrees"] - 90) / 15),
                      _sigmoid((finger["straightness"] - .65) / .08),
                      _sigmoid((reach - 1.0) / .10))
        evidence.append({"open": bool(is_open), "quality": quality, "reach": reach})
    return evidence


def classify_hand_shape(points: np.ndarray, vocabulary: str = "thumb") -> dict:
    """Decide from 21 metric XYZ landmarks; lengths and angles are invariant
    to translation, uniform scale, image roll, and handedness reflection.
    """
    points = np.asarray(points, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite 21x3 hand points")
    if vocabulary not in ("thumb", "index"):
        raise ValueError("Vocabulary must be thumb or index")
    fingers = [_finger(points, ids) for ids in LONG_FINGERS]
    states = "".join(item["state"] for item in fingers)
    palm_width = float(np.linalg.norm(points[5] - points[17]))
    if palm_width < 1e-7:
        return {"command": "NO_COMMAND", "gesture": "unknown", "confidence": 0.0,
                "accepted": False, "reason": "degenerate_hand", "finger_states": states}
    thumb = _finger(points, (1, 2, 3, 4))
    thumb_gap = float(np.linalg.norm(points[4] - points[8])) / palm_width
    thumb_out = thumb["dip_degrees"] >= 155 and thumb["straightness"] >= .90 and thumb_gap >= .70
    thumb_quality = min(_sigmoid((thumb["dip_degrees"] - 140) / 10),
                        _sigmoid((thumb["straightness"] - .82) / .045),
                        _sigmoid((thumb_gap - .55) / .10))
    command, gesture, quality, reason = "NO_COMMAND", "unknown", 0.0, "unselected_or_uncertain_shape"
    stop_fingers = _stop_fingers(points, fingers)
    open_count = sum(item["open"] for item in stop_fingers)
    # In an OK/pinch pose, noisy depth can make the index look straight.
    # Its reach remains noticeably shorter than the other three fingers.
    index_reaches_out = stop_fingers[0]["reach"] >= .88 * float(np.median(
        [item["reach"] for item in stop_fingers[1:]]))
    if states == "EEEE":
        command, gesture = "STOP", "open_hand"
        quality = min(item["extension_quality"] for item in fingers)
        reason = "four_open_fingers_stop"
    elif (open_count == 4 and thumb_gap >= .70 and index_reaches_out
          and states not in ("EEFF", "EFFF", "FFFF")):
        command, gesture = "STOP", "open_hand"
        quality = min(item["quality"] for item in stop_fingers)
        reason = "four_relaxed_open_fingers_stop"
    elif states == "EEFF":
        command, gesture = "LEFT", "v_sign"
        quality = min(fingers[0]["extension_quality"], fingers[1]["extension_quality"],
                      fingers[2]["fold_quality"], fingers[3]["fold_quality"])
        reason = "v_sign_shape"
    elif states == "EFFF" and vocabulary == "index":
        command, gesture = "FORWARD", "index_point"
        quality = min(fingers[0]["extension_quality"], *(item["fold_quality"] for item in fingers[1:]))
        reason = "single_index_shape"
    elif states == "FFFF":
        folded_quality = min(item["fold_quality"] for item in fingers)
        if thumb_out and vocabulary == "thumb":
            command, gesture, quality, reason = "FORWARD", "thumb_out", min(thumb_quality, folded_quality), "extended_thumb_shape"
        elif not thumb_out and thumb_gap <= .50:
            command, gesture, quality, reason = "RIGHT", "closed_fist", min(folded_quality, _sigmoid((.60 - thumb_gap) / .10)), "closed_fist_shape"
        else:
            reason = "thumb_not_clearly_selected_or_tucked"
    if command == "NO_COMMAND" and open_count == 4 and thumb_gap < .70:
        reason = "thumb_index_pinch_not_open_palm"
    accepted = command != "NO_COMMAND" and quality >= .65
    return {
        "command": command if accepted else "NO_COMMAND", "gesture": gesture,
        "confidence": float(quality), "accepted": bool(accepted),
        "reason": reason if accepted or command == "NO_COMMAND" else "uncertain_joint_geometry",
        "finger_states": states, "thumb_gap": thumb_gap,
        "stop_open_fingers": open_count,
        "confidence_type": "geometry_quality",
    }


class HandShapeRecognizer:
    """Track hands across live frames, then classify their joint geometry."""

    def __init__(self, model_asset: Path, vocabulary: str = "thumb"):
        self.set_vocabulary(vocabulary)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_asset), delegate=mp_python.BaseOptions.Delegate.CPU),
            running_mode=mp_vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=.35, min_hand_presence_confidence=.5, min_tracking_confidence=.5,
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(options)
        self.started = monotonic()
        self.timestamp = -1

    def set_vocabulary(self, vocabulary: str) -> None:
        if vocabulary not in ("thumb", "index"):
            raise ValueError("Vocabulary must be thumb or index")
        self.vocabulary = vocabulary

    def predict(self, image: np.ndarray) -> dict:
        started = perf_counter()
        if image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("Expected a complete BGR image")
        self.timestamp = max(self.timestamp + 1, round((monotonic() - self.started) * 1000))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), self.timestamp)
        hands = [[[float(point.x), float(point.y), float(point.z)] for point in hand] for hand in result.hand_landmarks]
        candidates = []
        for index, hand in enumerate(hands):
            screen = np.asarray(hand)
            area = float(np.ptp(screen[:, 0]) * np.ptp(screen[:, 1]))
            world = np.asarray([[point.x, point.y, point.z] for point in result.hand_world_landmarks[index]])
            decision = classify_hand_shape(world, self.vocabulary)
            if area < .003:
                decision.update(command="NO_COMMAND", accepted=False, reason="hand_too_small")
            candidates.append((area, decision))
        if not candidates:
            output = {"command": "NO_COMMAND", "gesture": "unknown", "confidence": 0.0,
                      "accepted": False, "reason": "no_hand", "confidence_type": "geometry_quality"}
        else:
            candidates.sort(key=lambda item: item[0], reverse=True)
            # Open hand can cancel motion even when another hand is present.
            stops = [decision for _, decision in candidates if decision["command"] == "STOP" and decision["accepted"]]
            output = dict(max(stops, key=lambda item: item["confidence"]) if stops else candidates[0][1])
            if not stops and len(candidates) > 1 and candidates[1][0] >= .8 * candidates[0][0]:
                output.update(command="NO_COMMAND", accepted=False, reason="ambiguous_hands")
        output["hands"] = hands
        output["latency_ms"] = (perf_counter() - started) * 1000
        return output

    def close(self) -> None:
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

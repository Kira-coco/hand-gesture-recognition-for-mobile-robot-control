"""Check geometric gestures, rigid-transform invariance, and optional regressions.

User screenshots, when supplied, are decoded in memory only. They are neither
used to fit the experiment models nor copied into the project.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesture_robot.common import configure_runtime
configure_runtime()
import numpy as np
from gesture_robot.hand_shape import classify_hand_shape, HandShapeRecognizer
from gesture_robot.live_control import LiveCommandGate


def canonical_hand(pattern: str, thumb_out: bool = False) -> np.ndarray:
    points = np.zeros((21, 3))
    bases = [(-.03, .05, 0), (-.01, .055, 0), (.01, .05, 0), (.03, .04, 0)]
    for index, (state, base) in enumerate(zip(pattern, bases)):
        first = 5 + 4 * index
        base = np.array(base)
        offsets = ((0, 0, 0), (0, .025, 0), (0, .045, 0), (0, .060, 0)) if state == "E" else (
            (0, 0, 0), (0, .025, 0), (0, .010, -.010), (0, .002, -.018))
        for offset, delta in enumerate(offsets):
            points[first + offset] = base + delta
    points[1:5] = [(-.025, .025, 0), (-.05, .035, 0), (-.07, .045, 0), (-.09, .055, 0)] if thumb_out else [
        (-.025, .025, 0), (-.04, .04, -.005), (-.04, .045, -.009), (-.035, .051, -.009)]
    return points


def geometry_checks() -> dict:
    relaxed = canonical_hand("EEEE")
    # A natural open hand: PIP=145, DIP=125, instead of perfectly straight
    # synthetic fingers. The former all-extended rule rejected this pose.
    for first in (5, 9, 13, 17):
        for joint, length, angle in ((2, .020, 35), (3, .015, 90)):
            radians = np.radians(angle)
            relaxed[first + joint] = relaxed[first + joint - 1] + np.array(
                [0, length * np.cos(radians), length * np.sin(radians)])
    curled_pinky = relaxed.copy()
    curled_pinky[17:21] = canonical_hand("EEEF")[17:21]
    pinched_index = relaxed.copy()
    pinched_index[4] = pinched_index[8] + np.array([.005, 0, 0])
    cases = [("open_hand", canonical_hand("EEEE"), "thumb", "STOP"),
             ("relaxed_open_hand", relaxed, "thumb", "STOP"),
             ("relaxed_open_hand_index", relaxed, "index", "STOP"),
             ("three_relaxed_fingers", curled_pinky, "thumb", "NO_COMMAND"),
             ("thumb_index_pinch", pinched_index, "thumb", "NO_COMMAND"),
             ("thumb", canonical_hand("FFFF", True), "thumb", "FORWARD"),
             ("victory", canonical_hand("EEFF"), "thumb", "LEFT"),
             ("fist", canonical_hand("FFFF"), "thumb", "RIGHT"),
             ("index", canonical_hand("EFFF"), "index", "FORWARD"),
             ("index_not_selected", canonical_hand("EFFF"), "thumb", "NO_COMMAND"),
             ("thumb_not_selected", canonical_hand("FFFF", True), "index", "NO_COMMAND"),
             ("three_fingers", canonical_hand("EEEF"), "thumb", "NO_COMMAND")]
    results = {}
    rng = np.random.default_rng(6216)
    for name, points, vocabulary, expected in cases:
        original = classify_hand_shape(points, vocabulary)
        assert original["command"] == expected, (name, original)
        for _ in range(15):
            matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            transformed = points @ matrix * rng.uniform(.1, 5) + rng.normal(size=3)
            result = classify_hand_shape(transformed, vocabulary)
            assert result["command"] == expected, (name, result)
            assert abs(result["confidence"] - original["confidence"]) < 1e-8
        results[name] = {"command": original["command"], "quality": original["confidence"],
                         "transformed_cases": 15}
    gate = LiveCommandGate(armed=True)
    move = classify_hand_shape(canonical_hand("FFFF", True))
    assert all(gate.observe(move, index * .05) == "NO_COMMAND" for index in range(3))
    assert gate.observe(move, .15) == "FORWARD"
    stop = classify_hand_shape(canonical_hand("EEEE"))
    assert gate.observe(stop, .16) == "STOP"
    gate.set_armed(True)
    for time in (.2, .25, .30, .35):
        gate.observe(move, time)
    assert gate.active == "FORWARD"
    assert gate.observe(classify_hand_shape(relaxed), .36) == "STOP"
    assert gate.active == "STOP"
    return results


def screenshot_checks(palm_path: Path, thumb_path: Path) -> list[dict]:
    import cv2
    from gesture_robot.vision import read_image
    results = []
    with HandShapeRecognizer(ROOT / "models/hand_landmarker.task") as recognizer:
        for path, expected in ((palm_path, "STOP"), (thumb_path, "FORWARD")):
            screenshot = read_image(path)
            if screenshot.shape[:2] != (836, 1280):
                raise ValueError("Screenshot regression ROI is defined for the supplied 1280x836 captures")
            # Reconstruct the mirrored camera pane. UI markers remain present;
            # this is a screenshot regression, not clean camera-frame accuracy.
            frame = cv2.resize(cv2.flip(screenshot[213:629, 52:606], 1), (640, 480))
            for _ in range(6):
                result = recognizer.predict(frame)
            assert result["command"] == expected and result["accepted"], result
            results.append({"expected": expected, "actual": result["command"],
                            "quality": result["confidence"], "reason": result["reason"],
                            "input": "provided screenshot pane, tracked sequence; no source image saved"})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--palm-screenshot", type=Path)
    parser.add_argument("--thumb-screenshot", type=Path)
    args = parser.parse_args()
    report = {"status": "running", "scope": "Geometry regression only, not an accuracy benchmark"}
    try:
        report["geometry"] = geometry_checks()
        if args.palm_screenshot and args.thumb_screenshot:
            report["screenshot_regressions"] = screenshot_checks(args.palm_screenshot, args.thumb_screenshot)
        report["status"] = "passed"
        code = 0
    except Exception as error:
        report.update(status="failed", error=str(error))
        code = 1
    path = ROOT / "reports/webcam/shape_validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

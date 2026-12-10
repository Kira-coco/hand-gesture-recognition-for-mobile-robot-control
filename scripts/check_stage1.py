"""Check stage-one data separation, rejection, robot commands, and demo logging."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COMMANDS = {"FORWARD", "LEFT", "RIGHT", "STOP", "NO_COMMAND"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_splits() -> dict:
    path = ROOT / "data" / "processed" / "stage1" / "splits.csv"
    rows = read_csv(path)
    require(bool(rows), "The stage-one split manifest is empty")
    subsets = {name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")}
    require(sum(map(len, subsets.values())) == len(rows), "Unknown split name in splits.csv")
    require(all(subsets.values()), "Train, validation, and test must each contain images")
    user_sets = {name: {row["user_id"] for row in items} for name, items in subsets.items()}
    image_sets = {name: {row["image_id"] for row in items} for name, items in subsets.items()}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        require(not user_sets[first] & user_sets[second], f"User leakage: {first} and {second}")
        require(not image_sets[first] & image_sets[second], f"Image leakage: {first} and {second}")
    require(all(row.get("user_id") for row in rows), "Missing user_id in the selected sample")
    return {
        "path": str(path),
        "rows": len(rows),
        "images": {name: len(items) for name, items in subsets.items()},
        "users": {name: len(items) for name, items in user_sets.items()},
        "user_overlap": 0,
        "image_overlap": 0,
    }


def check_model_metadata() -> dict:
    import joblib

    model = joblib.load(ROOT / "models" / "stage1_svm.joblib")
    training = model["training"]
    require(training.get("split_protocol") == "subject_independent", "Expected a subject-independent split")
    require(training.get("threshold_selection_split") == "val", "Rejection thresholds must be selected on validation data")
    thresholds = model["thresholds"]
    for name in ("movement", "stop", "margin"):
        value = float(thresholds[name])
        require(math.isfinite(value) and 0 <= value <= 1, f"Invalid {name} threshold")
    expected = {"like": "FORWARD", "peace": "LEFT", "fist": "RIGHT", "palm": "STOP"}
    require(model["gesture_to_command"] == expected, "Unexpected gesture-command mapping")
    classes = set(map(str, model["pipeline"].classes_))
    require(classes == COMMANDS, f"Unexpected classifier output classes: {classes}")
    metrics = json.loads((ROOT / "reports" / "stage1_metrics.json").read_text(encoding="utf-8"))
    require(metrics.get("threshold_selection_split") == "val", "Metrics must identify validation-only threshold selection")
    return {"thresholds": thresholds, "classes": sorted(classes), "training": training}


def check_predictions() -> dict:
    import cv2
    import numpy as np
    from gesture_robot.vision import GestureRecognizer

    required = {"command", "gesture", "confidence", "accepted", "reason", "latency_ms", "hands"}
    recognizer = GestureRecognizer(ROOT / "models" / "stage1_svm.joblib")
    try:
        blank = recognizer.predict(np.zeros((512, 384, 3), dtype=np.uint8))
        require(required <= set(blank), "Predict result is missing documented fields")
        require(blank["command"] == "NO_COMMAND", "A blank image must not move the robot")
        require(not blank["accepted"], "A blank image must be rejected")
        require(not blank["hands"], "A blank image must not produce hand landmarks")
        test_row = next(row for row in read_csv(ROOT / "data" / "processed" / "stage1" / "splits.csv") if row["split"] == "test")
        path = ROOT / test_row["relative_path"]
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        require(image is not None, "Could not decode an actual test photo")
        result = recognizer.predict(image)
        require(required <= set(result), "Actual-image result is missing documented fields")
        require(result["command"] in COMMANDS, "Unknown robot command")
        require(0 <= float(result["confidence"]) <= 1, "Confidence must be in [0,1]")
        require(math.isfinite(float(result["latency_ms"])) and float(result["latency_ms"]) >= 0, "Invalid CPU latency")
        require(result["accepted"] or result["command"] == "NO_COMMAND", "A rejected prediction cannot create a command")
        return {
            "blank": {key: blank[key] for key in ("command", "accepted", "reason")},
            "actual_test_image": str(path),
            "actual_prediction": {key: result[key] for key in ("command", "confidence", "accepted", "reason", "latency_ms")},
        }
    finally:
        recognizer.close()


def check_robot() -> dict:
    from gesture_robot.simulation import DifferentialDriveRobot

    robot = DifferentialDriveRobot(pulse_seconds=0.8)
    robot.apply_command("FORWARD")
    require(abs(robot.v) > 0, "FORWARD must create a forward velocity")
    robot.step(0.1)
    deadline = robot.deadline
    previous = (robot.v, robot.w)
    robot.apply_command("NO_COMMAND")
    require(robot.deadline == deadline and (robot.v, robot.w) == previous, "NO_COMMAND must not add or extend movement")
    robot.step(1.0)
    require(robot.v == 0 and robot.w == 0, "The finite motion pulse must expire")
    robot.apply_command("FORWARD")
    robot.step(0.1)
    robot.apply_command("STOP")
    stopped_pose = (robot.x, robot.y, robot.theta)
    require(robot.v == 0 and robot.w == 0, "STOP must immediately cancel movement")
    robot.step(0.2)
    require((robot.x, robot.y, robot.theta) == stopped_pose, "Robot moved after STOP")
    robot.apply_command("LEFT")
    require(robot.v == 0 and robot.w != 0, "LEFT should rotate in place")
    robot.apply_command("STOP")
    robot.apply_command("RIGHT")
    require(robot.v == 0 and robot.w != 0, "RIGHT should rotate in place")
    robot.apply_command("STOP")
    return {"no_command_does_not_extend_pulse": True, "pulse_expires": True, "stop_immediate": True, "turn_commands": True}


def check_demo_log(required: bool) -> dict:
    log = ROOT / "reports" / "stage1_demo_log.csv"
    summary = ROOT / "reports" / "stage1_demo_summary.json"
    if not log.is_file() or not summary.is_file():
        require(not required, "Run the headless demo before requiring demo-log validation")
        return {"status": "skipped", "reason": "No demo log yet"}
    rows = read_csv(log)
    require(bool(rows), "The demo log is empty")
    test_paths = {row["relative_path"] for row in read_csv(ROOT / "data" / "processed" / "stage1" / "splits.csv") if row["split"] == "test"}
    actual_images = 0
    for row in rows:
        require(row["command"] in COMMANDS, "Invalid command in demo log")
        require(row["applied_command"] == row["command"], "Demo changed the actual prediction before applying it")
        path = row.get("image_path", "")
        if path and path not in ("blank", "<blank>", "synthetic_blank", "<blank RGB image>"):
            candidate = Path(path)
            relative = candidate.relative_to(ROOT).as_posix() if candidate.is_absolute() else candidate.as_posix()
            require(relative in test_paths, "Demo photo does not belong to the held-out test split")
            actual_images += 1
    require(actual_images > 0, "The demo did not use actual test photos")
    content = json.loads(summary.read_text(encoding="utf-8"))
    require(content.get("status") in ("completed", "passed"), "The recorded demo did not finish successfully")
    applied = {row["applied_command"] for row in rows}
    if required:
        require(COMMANDS <= applied, "The complete demo must show four commands plus NO_COMMAND")
        visited = {int(row["sample_index"]) for row in rows}
        require(set(range(int(content["sequence_length"]))) <= visited, "The demo sequence was not fully processed")
    return {
        "status": "passed", "rows": len(rows), "test_photos": actual_images,
        "source": content.get("source"), "applied_commands": sorted(applied),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-demo", action="store_true", help="Fail if no saved demo log is available")
    args = parser.parse_args()
    variables_path = ROOT / "environment_variables.json"
    if variables_path.is_file():
        os.environ.update(json.loads(variables_path.read_text(encoding="utf-8-sig")))
    report = {"status": "running", "checks": {}}
    exit_code = 1
    current = "initialization"
    try:
        for current, operation in (
            ("split_isolation", check_splits),
            ("model_metadata", check_model_metadata),
            ("prediction_and_blank_rejection", check_predictions),
            ("robot_command_semantics", check_robot),
            ("demo_real_prediction_log", lambda: check_demo_log(args.require_demo)),
        ):
            print(f"Checking {current}...", flush=True)
            report["checks"][current] = {"status": "passed", "details": operation()}
        report["status"] = "passed"
        exit_code = 0
    except Exception as error:
        report["status"] = "failed"
        report["checks"][current] = {"status": "failed", "error": str(error), "traceback": traceback.format_exc()}
        print(f"FAILED {current}: {error}", file=sys.stderr)
    destination = ROOT / "reports" / "stage1_validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Stage-one check {report['status']}: {destination}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

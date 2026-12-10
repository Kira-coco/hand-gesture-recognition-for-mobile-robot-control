"""Independently validate the two-method, two-protocol experiment artifacts.

This script reads every test prediction, recomputes metrics, checks split and
fit provenance, and runs each deployed recognizer on blank and actual images.
It does not refit models or select thresholds.
"""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORDER = ["FORWARD", "LEFT", "RIGHT", "STOP", "NO_COMMAND"]
COMMANDS = set(ORDER)
MOVEMENT = {"FORWARD", "LEFT", "RIGHT"}
GESTURES = {"like": "FORWARD", "peace": "LEFT", "fist": "RIGHT", "palm": "STOP"}
PROTOCOLS = ("A_random", "B_subject")
METHODS = ("landmarks", "hog")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def local_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def close_number(actual: object, expected: float, label: str, tolerance: float = 1e-8) -> None:
    value = float(actual)
    require(math.isfinite(value), f"Non-finite {label}")
    require(abs(value - expected) <= tolerance, f"{label}: recorded {value}, recomputed {expected}")


def split_artifacts(summary: dict) -> tuple[dict, dict]:
    details = {}
    rows_by_protocol = {}
    for protocol in PROTOCOLS:
        metadata = summary["protocols"][protocol]
        path = local_path(metadata.get("split_path", f"data/processed/stage2/{protocol}/splits.csv"))
        rows = read_csv(path)
        require(bool(rows), f"Empty split: {protocol}")
        require(len({row["image_id"] for row in rows}) == len(rows), f"Duplicate image IDs in {protocol}")
        grouped = {name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")}
        require(sum(map(len, grouped.values())) == len(rows), f"Unknown split label in {protocol}")
        require(all(grouped.values()), f"Missing split in {protocol}")
        require(all(row.get("user_id") for row in rows), f"Missing user IDs in {protocol}")
        for row in rows:
            require(row["true_command"] == GESTURES.get(row["gesture"], "NO_COMMAND"),
                    f"Wrong gesture-command label for {row['image_id']}")
            require(local_path(row["relative_path"]).is_file(), f"Missing photo: {row['relative_path']}")
        user_sets = {name: {row["user_id"] for row in subset} for name, subset in grouped.items()}
        image_sets = {name: {row["image_id"] for row in subset} for name, subset in grouped.items()}
        overlap = {"users": {}, "images": {}}
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            key = f"{first}_{second}"
            overlap["users"][key] = len(user_sets[first] & user_sets[second])
            overlap["images"][key] = len(image_sets[first] & image_sets[second])
            require(overlap["images"][key] == 0, f"Image leakage in {protocol}: {key}")
            if protocol == "B_subject":
                require(overlap["users"][key] == 0, f"User leakage in B: {key}")
            if "user_overlap" in metadata:
                require(int(metadata["user_overlap"][key]) == overlap["users"][key],
                        f"Incorrect user-overlap statistic in {protocol}/{key}")
            if "image_overlap" in metadata:
                require(int(metadata["image_overlap"][key]) == overlap["images"][key],
                        f"Incorrect image-overlap statistic in {protocol}/{key}")
        for split, subset in grouped.items():
            recorded = metadata["counts"][split]
            require(int(recorded["images"]) == len(subset), f"Image count mismatch in {protocol}/{split}")
            require(int(recorded["users"]) == len(user_sets[split]), f"User count mismatch in {protocol}/{split}")
        rows_by_protocol[protocol] = rows
        details[protocol] = {
            "images": {key: len(value) for key, value in grouped.items()},
            "users": {key: len(value) for key, value in user_sets.items()},
            "overlap": overlap,
            "split_path": str(path),
        }
    first = {row["image_id"]: (row["relative_path"], row["user_id"], row["true_command"])
             for row in rows_by_protocol[PROTOCOLS[0]]}
    second = {row["image_id"]: (row["relative_path"], row["user_id"], row["true_command"])
              for row in rows_by_protocol[PROTOCOLS[1]]}
    require(first == second, "The two protocols do not use the same labeled image pool")
    require(int(summary["selection"]["images"]) == len(first), "Selection image count mismatch")
    for split in ("train", "val", "test"):
        first_counts = Counter(row["gesture"] for row in rows_by_protocol[PROTOCOLS[0]] if row["split"] == split)
        second_counts = Counter(row["gesture"] for row in rows_by_protocol[PROTOCOLS[1]] if row["split"] == split)
        require(first_counts == second_counts, f"Protocol class balance/sample counts differ in {split}")
    details["same_image_pool"] = {"images": len(first), "verified": True}
    return rows_by_protocol, details


def calculate_metrics(rows: list[dict[str, str]], column: str) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    truth = [row["true_command"] for row in rows]
    prediction = [row[column] for row in rows]
    negative = [index for index, label in enumerate(truth) if label == "NO_COMMAND"]
    positive = [index for index, label in enumerate(truth) if label != "NO_COMMAND"]
    stop = [index for index, label in enumerate(truth) if label == "STOP"]
    false_movement = sum(prediction[index] in MOVEMENT for index in negative)
    false_command = sum(prediction[index] != "NO_COMMAND" for index in negative)
    missed = sum(prediction[index] == "NO_COMMAND" for index in positive)
    command_correct = sum(prediction[index] == truth[index] for index in positive)
    return {
        "images": len(rows),
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, labels=ORDER, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=ORDER).tolist(),
        "command_order": ORDER,
        "no_command_images": len(negative),
        "false_movement_count": false_movement,
        "false_movement_rate": false_movement / max(1, len(negative)),
        "false_command_count": false_command,
        "false_command_rate": false_command / max(1, len(negative)),
        "missed_command_rate": missed / max(1, len(positive)),
        "command_recall": command_correct / max(1, len(positive)),
        "coverage": sum(label != "NO_COMMAND" for label in prediction) / max(1, len(rows)),
        "stop_to_movement_count": sum(prediction[index] in MOVEMENT for index in stop),
    }


def compare_metrics(recorded: dict, actual: dict, label: str) -> None:
    for key, value in actual.items():
        require(key in recorded, f"{label} missing metric: {key}")
        if isinstance(value, float):
            close_number(recorded[key], value, f"{label}/{key}")
        else:
            require(recorded[key] == value, f"Metric mismatch: {label}/{key}")


def check_experiment(record: dict, split_rows: list[dict]) -> dict:
    import joblib
    import numpy as np

    protocol, method = record["protocol"], record["method"]
    key = f"{protocol}/{method}"
    model_path = local_path(record["model_path"])
    bundle = joblib.load(model_path)
    require(bundle["method"] == method, f"Method mismatch: {key}")
    require(bundle["gesture_to_command"] == GESTURES, f"Mapping mismatch: {key}")
    require(set(map(str, bundle["pipeline"].classes_)) == COMMANDS, f"Classifier classes mismatch: {key}")
    training = bundle["training"]
    require(training.get("threshold_selection_split") == "val", f"Threshold provenance is not validation: {key}")
    require(training.get("split_protocol") in {
        protocol, "random_image" if protocol == "A_random" else "subject_independent"
    }, f"Split protocol metadata mismatch: {key}")
    for name in ("movement", "stop", "margin"):
        value = float(bundle["thresholds"][name])
        require(math.isfinite(value) and 0 <= value <= 1, f"Invalid threshold: {key}/{name}")
        close_number(record["thresholds"][name], value, f"Recorded threshold {key}/{name}")
    train_ids = {row["image_id"] for row in split_rows if row["split"] == "train"}
    fit_ids = training.get("fit_image_ids")
    require(isinstance(fit_ids, list) and fit_ids, f"Missing auditable fit IDs: {key}")
    require(len(set(fit_ids)) == len(fit_ids), f"Duplicate fit IDs: {key}")
    require(set(fit_ids) <= train_ids, f"Non-training samples used for fitting: {key}")
    if "fit_images" in training:
        require(int(training["fit_images"]) == len(fit_ids), f"Fit count mismatch: {key}")
    estimator = bundle["pipeline"]
    if hasattr(estimator, "calibrated_classifiers_"):
        require(len(estimator.calibrated_classifiers_) == 1,
                f"Expected ensemble=False calibration with one full-train estimator: {key}")
        estimator = estimator.calibrated_classifiers_[0].estimator
    scaler = estimator.steps[0][1]
    require(np.all(np.asarray(scaler.n_samples_seen_) == len(fit_ids)), f"Scaler fitted outside fit samples: {key}")
    calibration_overlap = training.get("calibration_fold_user_overlap")
    require(isinstance(calibration_overlap, list) and calibration_overlap,
            f"Missing calibration split provenance: {key}")
    if protocol == "B_subject":
        require(all(int(value) == 0 for value in calibration_overlap),
                f"B probability-calibration folds leak users: {key}")

    test = {row["image_id"]: row for row in split_rows if row["split"] == "test"}
    prediction_path = local_path(record["predictions_path"])
    predictions = read_csv(prediction_path)
    require(len(predictions) == len(test), f"Failed/no-hand test rows were removed: {key}")
    require({row["image_id"] for row in predictions} == set(test), f"Wrong test images: {key}")
    require(len({row["image_id"] for row in predictions}) == len(predictions), f"Duplicate predictions: {key}")
    for row in predictions:
        expected = test[row["image_id"]]
        for name in ("relative_path", "user_id", "gesture", "true_command"):
            require(row[name] == expected[name], f"Changed test truth/path: {key}/{row['image_id']}/{name}")
        require(row["command"] in COMMANDS and row["raw_command"] in COMMANDS, f"Invalid command: {key}")
        require(0 <= float(row["confidence"]) <= 1, f"Invalid confidence: {key}")
        require(truthy(row["accepted"]) or row["command"] == "NO_COMMAND", f"Rejected prediction moves robot: {key}")
        if not truthy(row["detected"]) or truthy(row["ambiguous"]):
            require(row["command"] == row["raw_command"] == "NO_COMMAND", f"Missing/ambiguous hand creates a command: {key}")
        latency = float(row["cpu_latency_ms"])
        require(math.isfinite(latency) and latency > 0, f"Invalid full-pipeline CPU time: {key}")
    enabled = calculate_metrics(predictions, "command")
    baseline = calculate_metrics(predictions, "raw_command")
    compare_metrics(record["test"], enabled, f"{key}/rejection")
    compare_metrics(record["baseline_test"], baseline, f"{key}/baseline")
    times = np.asarray([float(row["cpu_latency_ms"]) for row in predictions])
    for name, value in (("mean_ms", float(times.mean())), ("median_ms", float(np.median(times))),
                        ("p95_ms", float(np.percentile(times, 95)))):
        # Allow sub-microsecond CSV serialization rounding, never cached timing.
        close_number(record["cpu_latency"][name], value, f"CPU latency {key}/{name}", tolerance=1e-3)
    require(int(record["cpu_latency"]["images"]) == len(predictions), f"Latency test count mismatch: {key}")
    search = record.get("validation_threshold_search", [])
    require(bool(search), f"Missing validation threshold-search log: {key}")
    require(any(item.get("thresholds") == record["thresholds"] for item in search),
            f"Selected threshold is absent from validation search: {key}")
    return {"model_path": str(model_path), "fit_images": len(fit_ids), "test_images": len(test),
            "metrics_recomputed": enabled, "cpu_latency_recomputed_ms": {
                "mean": float(times.mean()), "median": float(np.median(times)), "p95": float(np.percentile(times, 95))}}


def check_deployment(record: dict, split_rows: list[dict]) -> dict:
    import numpy as np
    from gesture_robot.comparison_features import ComparisonRecognizer
    from gesture_robot.vision import read_image

    key = f"{record['protocol']}/{record['method']}"
    require_fields = {"command", "gesture", "confidence", "accepted", "reason", "latency_ms", "hands"}
    with ComparisonRecognizer(local_path(record["model_path"])) as recognizer:
        blank = recognizer.predict(np.zeros((512, 384, 3), dtype=np.uint8))
        require(require_fields <= set(blank), f"Deployment schema missing fields: {key}")
        require(blank["command"] == "NO_COMMAND" and not blank["accepted"], f"Blank image creates command: {key}")
        require(not blank["hands"], f"Blank image creates hand landmarks: {key}")
        actual = next(row for row in split_rows if row["split"] == "test")
        result = recognizer.predict(read_image(local_path(actual["relative_path"])))
        require(require_fields <= set(result), f"Actual prediction schema missing fields: {key}")
        require(result["command"] in COMMANDS, f"Unknown deployed command: {key}")
        require(result["accepted"] or result["command"] == "NO_COMMAND", f"Rejected deployed prediction creates movement: {key}")
        require(0 <= result["confidence"] <= 1 and result["latency_ms"] > 0, f"Invalid deployed confidence/time: {key}")
        recorded = next(row for row in read_csv(local_path(record["predictions_path"])) if row["image_id"] == actual["image_id"])
        require(result["command"] == recorded["command"], f"Saved metrics and deployed predictor disagree: {key}")
        return {"blank_command": blank["command"], "actual_test_image": actual["image_id"],
                "actual_command": result["command"], "latency_ms": result["latency_ms"]}


def check_optional_demo(record: dict, split_rows: list[dict]) -> dict:
    protocol, method = record["protocol"], record["method"]
    prefix = ROOT / "reports" / "stage2" / f"{protocol}_{method}_demo"
    log_path = prefix.with_name(prefix.name + "_log.csv")
    summary_path = prefix.with_name(prefix.name + "_summary.json")
    if not log_path.exists() and not summary_path.exists():
        return {"status": "skipped", "reason": "No saved demo for this model"}
    require(log_path.is_file() and summary_path.is_file(), f"Incomplete demo artifacts: {protocol}/{method}")
    content = json.loads(summary_path.read_text(encoding="utf-8"))
    require(content.get("status") == "completed", f"Demo did not finish: {protocol}/{method}")
    require(content.get("protocol") == protocol and content.get("method") == method,
            f"Demo model/protocol metadata mismatch: {protocol}/{method}")
    test_paths = {row["relative_path"] for row in split_rows if row["split"] == "test"}
    rows = read_csv(log_path)
    require(bool(rows), f"Empty demo log: {protocol}/{method}")
    actual_photos = 0
    for row in rows:
        require(row["command"] in COMMANDS, f"Unknown demo command: {protocol}/{method}")
        require(row["command"] == row["applied_command"], f"Demo replaced model output: {protocol}/{method}")
        require(truthy(row["accepted"]) or row["command"] == "NO_COMMAND",
                f"Rejected demo input created movement: {protocol}/{method}")
        source = row["image_path"]
        if source != "<blank RGB image>":
            source_path = Path(source)
            relative = source_path.relative_to(ROOT).as_posix() if source_path.is_absolute() else source_path.as_posix()
            require(relative in test_paths, f"Demo read another protocol's train/val photo: {protocol}/{method}")
            actual_photos += 1
        else:
            require(row["command"] == "NO_COMMAND", f"Blank demo input caused command: {protocol}/{method}")
    require(actual_photos > 0, f"Demo did not read real held-out photos: {protocol}/{method}")
    return {"status": "passed", "rows": len(rows), "actual_test_photos": actual_photos,
            "commands_observed": sorted({row["command"] for row in rows}),
            "note": "Coverage is recorded honestly; a conservative HOG model is allowed to reject command photos."}


def main() -> int:
    from gesture_robot.common import configure_runtime
    configure_runtime()
    variables = ROOT / "environment_variables.json"
    if variables.is_file():
        os.environ.update(json.loads(variables.read_text(encoding="utf-8-sig")))
    if os.environ.get("PYTHONPYCACHEPREFIX"):
        sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    report = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "checks": {}}
    current = "summary"
    exit_code = 1
    try:
        summary = json.loads((ROOT / "reports/stage2/comparison.json").read_text(encoding="utf-8"))
        records = summary["experiments"]
        require(len(records) == 4, "Expected exactly four experiments")
        require({(row["protocol"], row["method"]) for row in records} == {
            (protocol, method) for protocol in PROTOCOLS for method in METHODS
        }, "The two-method/two-protocol matrix is incomplete")
        current = "split_isolation_and_shared_pool"
        print(f"Checking {current}...", flush=True)
        rows_by_protocol, details = split_artifacts(summary)
        report["checks"][current] = {"status": "passed", "details": details}
        for record in records:
            key = f"{record['protocol']}/{record['method']}"
            current = f"experiment/{key}"
            print(f"Checking {current}...", flush=True)
            details = check_experiment(record, rows_by_protocol[record["protocol"]])
            report["checks"][current] = {"status": "passed", "details": details}
            current = f"deployment/{key}"
            print(f"Checking {current}...", flush=True)
            details = check_deployment(record, rows_by_protocol[record["protocol"]])
            report["checks"][current] = {"status": "passed", "details": details}
            current = f"demo/{key}"
            print(f"Checking {current}...", flush=True)
            details = check_optional_demo(record, rows_by_protocol[record["protocol"]])
            report["checks"][current] = {"status": "passed", "details": details}
        report["status"] = "passed"
        exit_code = 0
    except Exception as error:
        report["status"] = "failed"
        report["checks"][current] = {"status": "failed", "error": str(error), "traceback": traceback.format_exc()}
        print(f"FAILED {current}: {error}", file=sys.stderr, flush=True)
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    destination = ROOT / "reports/stage2/validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Comparison validation {report['status']}: {destination}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

"""Reproducible stage-one SVM baseline; all decisions use training/validation only."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .vision import (COMMANDS, FEATURE_SIZE, FEATURE_VERSION, GESTURE_TO_COMMAND,
                     MOVEMENT_COMMANDS, LandmarkExtractor, decide_command, read_image)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_and_split(root: Path, per_command: int, per_other: int, seed: int) -> list[dict]:
    if min(per_command, per_other) < 20:
        raise ValueError("Use at least 20 examples per gesture for a meaningful three-way split")
    with (root / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    users = sorted({row["user_id"] for row in all_rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    train_end, val_end = int(0.70 * len(users)), int(0.85 * len(users))
    assignment = {user: ("train" if index < train_end else "val" if index < val_end else "test")
                  for index, user in enumerate(users)}
    gestures = sorted({row["gesture"] for row in all_rows})
    selected = []
    for gesture in gestures:
        limit = per_command if gesture in GESTURE_TO_COMMAND else per_other
        targets = {"train": int(limit * 0.70), "val": int(limit * 0.15)}
        targets["test"] = limit - targets["train"] - targets["val"]
        for split in ("train", "val", "test"):
            pool = [row for row in all_rows if row["gesture"] == gesture and assignment[row["user_id"]] == split]
            indexes = rng.permutation(len(pool))[:targets[split]]
            if len(indexes) < targets[split]:
                raise ValueError(f"Not enough {gesture}/{split} images for requested sample budget")
            for index in indexes:
                row = dict(pool[int(index)])
                row.update(split=split, true_command=GESTURE_TO_COMMAND.get(gesture, "NO_COMMAND"))
                selected.append(row)
    selected.sort(key=lambda row: (row["split"], row["gesture"], row["image_id"]))
    user_sets = {split: {row["user_id"] for row in selected if row["split"] == split}
                 for split in ("train", "val", "test")}
    if any(user_sets[a] & user_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise AssertionError("User leakage across splits")
    return selected


def _matched_training_label(box: list, row: dict) -> str:
    """Use annotations to label the selected detected hand during training only."""
    labels, boxes = json.loads(row["labels_json"]), json.loads(row["bboxes_json"])
    x, y, w, h = box
    scores = []
    for annotated in boxes:
        gx, gy, gw, gh = annotated
        overlap = max(0.0, min(x + w, gx + gw) - max(x, gx)) * max(0.0, min(y + h, gy + gh) - max(y, gy))
        union = w * h + gw * gh - overlap
        scores.append(overlap / max(union, 1e-8))
    if not scores or max(scores) < 0.05:
        return "UNMATCHED"
    return GESTURE_TO_COMMAND.get(labels[int(np.argmax(scores))], "NO_COMMAND")


def _extract_features(root: Path, rows: list[dict], cache_dir: Path) -> dict[str, np.ndarray]:
    fingerprint = hashlib.sha256(
        (FEATURE_VERSION + "\n" + "\n".join(row["image_id"] + ":" + row["split"] for row in rows)
         + "\n" + hashlib.sha256((root / "models" / "hand_landmarker.task").read_bytes()).hexdigest()).encode()
    ).hexdigest()
    metadata_path = cache_dir / "feature_cache_meta.json"
    cache_path = cache_dir / "features.npz"
    if cache_path.is_file() and metadata_path.is_file():
        if json.loads(metadata_path.read_text(encoding="utf-8")).get("fingerprint") == fingerprint:
            print(f"Reusing cached features for {len(rows):,} complete images.", flush=True)
            with np.load(cache_path, allow_pickle=False) as saved:
                return {key: saved[key].copy() for key in saved.files}
    count = len(rows)
    output = {
        "features": np.zeros((count, FEATURE_SIZE), dtype=np.float32),
        "detected": np.zeros(count, dtype=bool),
        "ambiguous": np.zeros(count, dtype=bool),
        "training_labels": np.full(count, "UNMATCHED", dtype="<U16"),
        "latency_ms": np.zeros(count, dtype=np.float32),
        "hand_count": np.zeros(count, dtype=np.uint8),
    }
    started = perf_counter()
    with LandmarkExtractor(root / "models" / "hand_landmarker.task") as extractor:
        for index, row in enumerate(rows):
            image_started = perf_counter()
            image = read_image(root / row["relative_path"])
            observation = extractor.extract(image)
            output["latency_ms"][index] = (perf_counter() - image_started) * 1000.0
            output["hand_count"][index] = len(observation["hands"])
            output["ambiguous"][index] = observation["ambiguous"]
            if observation["feature"] is not None:
                output["features"][index] = observation["feature"]
                output["detected"][index] = True
                # Validation/test boxes are never consulted, even for caching.
                if row["split"] == "train":
                    output["training_labels"][index] = _matched_training_label(observation["boxes"][0], row)
            if (index + 1) % 100 == 0 or index + 1 == count:
                print(f"Features {index + 1:,}/{count:,}; hands found {int(output['detected'][:index + 1].sum()):,}; "
                      f"elapsed {perf_counter() - started:.0f}s", flush=True)
    np.savez_compressed(cache_path, **output)
    _write_json(metadata_path, {"fingerprint": fingerprint, "feature_version": FEATURE_VERSION,
                               "images": count, "input": "complete RGB photos; automatic localization",
                               "hand_policy": "largest detected hand; similarly sized hands rejected"})
    return output


def _predictions(pipeline, features: dict, indices: np.ndarray, thresholds: dict) -> tuple[list[str], list[dict]]:
    probabilities = pipeline.predict_proba(features["features"][indices])
    details = [decide_command(probabilities[position], pipeline.classes_, thresholds,
                              detected=bool(features["detected"][index]),
                              ambiguous=bool(features["ambiguous"][index]))
               for position, index in enumerate(indices)]
    return [item["command"] for item in details], details


def _evaluate(pipeline, features: dict, rows: list[dict], indices: np.ndarray, thresholds: dict) -> dict:
    truth = [rows[int(index)]["true_command"] for index in indices]
    predicted, details = _predictions(pipeline, features, indices, thresholds)
    negative_positions = [index for index, value in enumerate(truth) if value == "NO_COMMAND"]
    stop_positions = [index for index, value in enumerate(truth) if value == "STOP"]
    false_movement = sum(predicted[index] in MOVEMENT_COMMANDS for index in negative_positions)
    hazardous_stop = sum(predicted[index] in MOVEMENT_COMMANDS for index in stop_positions)
    return {
        "images": len(indices), "accuracy": float(accuracy_score(truth, predicted)),
        "command_order": list(COMMANDS), "confusion_matrix": confusion_matrix(truth, predicted, labels=COMMANDS).tolist(),
        "accepted_commands": sum(item["accepted"] for item in details),
        "command_coverage": sum(item["accepted"] for item in details) / max(len(indices), 1),
        "no_command_images": len(negative_positions), "false_movement_count": false_movement,
        "false_movement_rate": false_movement / max(len(negative_positions), 1),
        "stop_images": len(stop_positions), "stop_to_movement_count": hazardous_stop,
        "stop_to_movement_rate": hazardous_stop / max(len(stop_positions), 1),
        "no_hand_count": int((~features["detected"][indices]).sum()),
        "ambiguous_hand_count": int(features["ambiguous"][indices].sum()),
        "rejection_reasons": dict(Counter(item["reason"] for item in details)),
        "photo_decode_and_hand_feature_ms_mean": float(np.mean(features["latency_ms"][indices])),
        "photo_decode_and_hand_feature_ms_p95": float(np.percentile(features["latency_ms"][indices], 95)),
        "latency_note": "CPU feature-stage timings measured during extraction; includes photo decoding, excludes model loading and classifier timing.",
    }


def train_stage1(root: Path, per_command: int = 350, per_other: int = 70, seed: int = 6216) -> dict:
    root = Path(root).resolve()
    cache_dir = root / "data" / "processed" / "stage1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "reports").mkdir(parents=True, exist_ok=True)
    print(f"Preparing subject-independent subset (seed={seed})...", flush=True)
    rows = _load_and_split(root, per_command, per_other, seed)
    split_path = cache_dir / "splits.csv"
    fields = ["relative_path", "image_id", "gesture", "user_id", "split", "true_command", "labels_json", "bboxes_json"]
    with split_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)
    features = _extract_features(root, rows, cache_dir)
    indices = {split: np.asarray([index for index, row in enumerate(rows) if row["split"] == split], dtype=int)
               for split in ("train", "val", "test")}
    fit_indices = np.asarray([index for index in indices["train"] if features["detected"][index]
                              and not features["ambiguous"][index]
                              and features["training_labels"][index] != "UNMATCHED"], dtype=int)
    y_train = features["training_labels"][fit_indices]
    if set(y_train) != set(COMMANDS):
        raise RuntimeError(f"Training must cover all five outputs; found {sorted(set(y_train))}")
    print(f"Training RBF SVM using {len(fit_indices):,} automatically localized, annotation-aligned hands...", flush=True)
    pipeline = make_pipeline(StandardScaler(), SVC(C=8.0, kernel="rbf", gamma="scale", probability=True,
                                                   class_weight="balanced", random_state=seed))
    pipeline.fit(features["features"][fit_indices], y_train)

    # Thresholds are selected using validation alone. Test is not inspected here.
    candidates = []
    # A threshold of 1.0 explicitly disables movement, providing a safe fallback.
    for movement_threshold in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.96, 0.98, 1.0]:
        thresholds = {"movement": movement_threshold, "stop": 0.55, "margin": 0.10}
        evaluation = _evaluate(pipeline, features, rows, indices["val"], thresholds)
        feasible = evaluation["false_movement_rate"] <= 0.03 and evaluation["stop_to_movement_count"] == 0
        candidates.append((feasible, thresholds, evaluation))
    feasible = [candidate for candidate in candidates if candidate[0]]
    chosen = max(feasible, key=lambda candidate: (candidate[2]["accuracy"], -candidate[1]["movement"]))
    _, thresholds, validation = chosen

    training_metadata = {
        "seed": seed, "split_protocol": "subject_independent", "threshold_selection_split": "val",
        "per_command_gesture": per_command, "per_other_gesture": per_other,
        "fit_images": len(fit_indices), "fit_class_counts": dict(Counter(map(str, y_train))),
        "training_hand_alignment": "largest automatically detected hand matched to provided boxes for training labels only",
        "evaluation_target": "image-directory gesture mapped to command; no annotation-assisted inference or test filtering",
        "hand_selection": "largest detected hand; two similarly sized hands are rejected",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    bundle = {"schema_version": 1, "pipeline": pipeline, "gesture_to_command": GESTURE_TO_COMMAND,
              "feature_version": FEATURE_VERSION, "thresholds": thresholds, "training": training_metadata,
              "model_asset": "hand_landmarker.task"}
    model_path = root / "models" / "stage1_svm.joblib"
    joblib.dump(bundle, model_path, compress=3)
    test = _evaluate(pipeline, features, rows, indices["test"], thresholds)
    predictions, details = _predictions(pipeline, features, indices["test"], thresholds)
    with (root / "reports" / "stage1_test_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["relative_path", "image_id", "gesture", "user_id", "true_command",
                                                    "command", "confidence", "accepted", "reason"])
        writer.writeheader()
        for index, result in zip(indices["test"], details):
            row = rows[int(index)]
            writer.writerow({**{key: row[key] for key in ("relative_path", "image_id", "gesture", "user_id", "true_command")},
                             **{key: result[key] for key in ("command", "confidence", "accepted", "reason")}})
    counts = {}
    for split, subset in indices.items():
        subset_rows = [rows[int(index)] for index in subset]
        counts[split] = {"images": len(subset), "users": len({row["user_id"] for row in subset_rows}),
                         "per_gesture": dict(Counter(row["gesture"] for row in subset_rows)),
                         "per_command": dict(Counter(row["true_command"] for row in subset_rows))}
    metrics = {
        "scope": "stage-one small-subset demonstration baseline; not the complete Project 2 comparative evaluation",
        "model": "MediaPipe image landmarks + normalized geometry + RBF SVM",
        "model_path": str(model_path), "feature_version": FEATURE_VERSION,
        "gesture_to_command": GESTURE_TO_COMMAND, "split_protocol": "subject_independent",
        "threshold_selection_split": "val", "thresholds": thresholds, "counts": counts,
        "training": training_metadata, "validation": validation, "test": test,
        "validation_threshold_search": [{"thresholds": item[1], "accuracy": item[2]["accuracy"],
                                          "false_movement_rate": item[2]["false_movement_rate"],
                                          "stop_to_movement_count": item[2]["stop_to_movement_count"], "feasible": item[0]}
                                         for item in candidates],
        "failure_samples_retained": True,
        "limitations": ["One method and one split protocol only; the full assignment requires comparative experiments.",
                        "Small balanced-per-gesture subset, not training on all 31,833 photos.",
                        "Rejection trades missed commands for fewer false movement commands.",
                        "Multiple hands are selected geometrically and may hide an intended smaller command hand."],
    }
    _write_json(root / "reports" / "stage1_metrics.json", metrics)
    print(f"Saved {model_path}", flush=True)
    print(f"Test accuracy {test['accuracy']:.3f}; false movement {test['false_movement_rate']:.3f}; "
          f"selected movement threshold {thresholds['movement']:.2f}", flush=True)
    return metrics

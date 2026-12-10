"""Auditable comparison of two representations under two evaluation protocols.

All preprocessing/model/calibration fits use training data. Command rejection
thresholds are chosen on validation data. Test inference receives full pixels,
never boxes or labels, and its complete CPU path is timed without feature cache.
"""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
import psutil
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .comparison_features import (
    HOG_FEATURE_SIZE, HOG_FEATURE_VERSION, METHODS, extract_observation_features, hog_features,
)
from .training import _matched_training_label
from .vision import (
    COMMANDS, FEATURE_SIZE, FEATURE_VERSION, GESTURE_TO_COMMAND,
    MOVEMENT_COMMANDS, LandmarkExtractor, decide_command, read_image,
)


PROTOCOLS = ("A_random", "B_subject")
SPLITS = ("train", "val", "test")
BASELINE_THRESHOLDS = {"movement": 0.0, "stop": 0.0, "margin": 0.0}
SPLIT_FIELDS = ["relative_path", "image_id", "gesture", "user_id", "split", "true_command", "labels_json", "bboxes_json"]
PREDICTION_FIELDS = [
    "image_id", "relative_path", "user_id", "gesture", "true_command", "command", "raw_command",
    "classifier_command", "confidence", "accepted", "reason", "detected", "ambiguous", "cpu_latency_ms",
]


def processor_description() -> str:
    if platform.system() == "Windows":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "Unavailable")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _protocol_stats(rows: list[dict], path: Path) -> dict:
    counts = {}
    for split in SPLITS:
        subset = [row for row in rows if row["split"] == split]
        counts[split] = {
            "images": len(subset), "users": len({row["user_id"] for row in subset}),
            "per_gesture": dict(sorted(Counter(row["gesture"] for row in subset).items())),
            "per_command": dict(sorted(Counter(row["true_command"] for row in subset).items())),
        }
    overlap = {}
    for field, label in (("user_id", "user_overlap"), ("image_id", "image_overlap")):
        sets = {split: {row[field] for row in rows if row["split"] == split} for split in SPLITS}
        overlap[label] = {f"{a}_{b}": len(sets[a] & sets[b]) for a, b in
                          (("train", "val"), ("train", "test"), ("val", "test"))}
    return {"counts": counts, "split_path": str(path), **overlap}


def prepare_protocols(root: Path, full: bool, seed: int) -> tuple[list[dict], dict[str, list[dict]], dict]:
    """Fix the image pool once, then compare protocols on exactly those images."""
    source = root / "data" / "manifest.csv" if full else root / "data" / "processed" / "stage1" / "splits.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Required image pool is missing: {source}")
    source_rows = read_csv(source)
    if len({row["image_id"] for row in source_rows}) != len(source_rows):
        raise ValueError("The source pool contains duplicate image identifiers")
    pool = []
    for row in source_rows:
        item = dict(row)
        item["true_command"] = GESTURE_TO_COMMAND.get(item["gesture"], "NO_COMMAND")
        pool.append(item)
    pool.sort(key=lambda row: row["image_id"])
    b_rows = [dict(row) for row in pool]
    if full:
        users = sorted({row["user_id"] for row in pool})
        rng = np.random.default_rng(seed)
        rng.shuffle(users)
        first, second = int(len(users) * .70), int(len(users) * .85)
        assignment = {user: "train" if index < first else "val" if index < second else "test"
                      for index, user in enumerate(users)}
        for row in b_rows:
            row["split"] = assignment[row["user_id"]]
    if any(row.get("split") not in SPLITS for row in b_rows):
        raise ValueError("Subject-independent source rows must have train/val/test assignments")
    b_user_sets = {split: {row["user_id"] for row in b_rows if row["split"] == split} for split in SPLITS}
    if any(b_user_sets[a] & b_user_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Protocol B has overlapping users")

    # Match B's per-gesture image counts so protocol A differs in membership,
    # rather than sample count or class balance. Person overlap is allowed in A.
    a_rows = []
    rng = np.random.default_rng(seed)
    for gesture in sorted({row["gesture"] for row in pool}):
        candidates = [row for row in pool if row["gesture"] == gesture]
        rng.shuffle(candidates)
        counts = Counter(row["split"] for row in b_rows if row["gesture"] == gesture)
        offset = 0
        for split in SPLITS:
            for row in candidates[offset:offset + counts[split]]:
                a_rows.append({**row, "split": split})
            offset += counts[split]
    protocol_rows = {"A_random": a_rows, "B_subject": b_rows}
    for protocol, rows in protocol_rows.items():
        rows.sort(key=lambda row: row["image_id"])
        if {row["image_id"] for row in rows} != {row["image_id"] for row in pool}:
            raise AssertionError("Protocols must use an identical image pool")
        for split in SPLITS:
            classes = {row["true_command"] for row in rows if row["split"] == split}
            if classes != set(COMMANDS):
                raise ValueError(f"Missing output class in {protocol}/{split}: {classes}")
        write_csv(root / "data" / "processed" / "stage2" / protocol / "splits.csv", rows, SPLIT_FIELDS)
    selection = {
        "images": len(pool), "users": len({row["user_id"] for row in pool}), "seed": seed,
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "full_dataset": full,
        "note": "Same image IDs and per-gesture split counts for both protocols. B reuses stage-one user splits for the subset run.",
    }
    return pool, protocol_rows, selection


def cache_features(root: Path, pool: list[dict]) -> dict[str, np.ndarray]:
    """Cache label-free features, predicted boxes, and localization outcomes only."""
    cache_dir = root / "data" / "processed" / "stage2"
    version = FEATURE_VERSION + "/" + HOG_FEATURE_VERSION + "/comparison_cache_v1"
    fingerprint = hashlib.sha256((version + "\n" + "\n".join(row["image_id"] for row in pool)
        + hashlib.sha256((root / "models" / "hand_landmarker.task").read_bytes()).hexdigest()).encode()).hexdigest()
    path, meta_path = cache_dir / "features.npz", cache_dir / "feature_cache_meta.json"
    if path.is_file() and meta_path.is_file() and json.loads(meta_path.read_text(encoding="utf-8")).get("fingerprint") == fingerprint:
        print(f"Reusing label-free features for {len(pool):,} images.", flush=True)
        with np.load(path, allow_pickle=False) as cached:
            return {key: cached[key].copy() for key in cached.files}
    size = len(pool)
    features = {
        "landmarks": np.zeros((size, FEATURE_SIZE), dtype=np.float32),
        "hog": np.zeros((size, HOG_FEATURE_SIZE), dtype=np.float32),
        "detected": np.zeros(size, dtype=bool), "hog_valid": np.zeros(size, dtype=bool),
        "ambiguous": np.zeros(size, dtype=bool), "boxes": np.full((size, 4), np.nan, dtype=np.float32),
    }
    started = perf_counter()
    with LandmarkExtractor(root / "models" / "hand_landmarker.task") as extractor:
        for index, row in enumerate(pool):
            image = read_image(root / row["relative_path"])
            observation = extractor.extract(image)
            representations = extract_observation_features(image, observation)
            features["ambiguous"][index] = observation["ambiguous"]
            if representations["landmarks"] is not None:
                features["landmarks"][index] = representations["landmarks"]
                features["detected"][index] = True
                features["boxes"][index] = observation["boxes"][0]
            if representations["hog"] is not None:
                features["hog"][index] = representations["hog"]
                features["hog_valid"][index] = True
            if (index + 1) % 100 == 0 or index + 1 == size:
                print(f"Comparison features {index + 1:,}/{size:,}; elapsed {perf_counter() - started:.0f}s", flush=True)
    np.savez_compressed(path, **features)
    write_json(meta_path, {"fingerprint": fingerprint, "feature_version": version, "images": size,
                          "annotations_read": False, "ground_truth_boxes_used": False,
                          "timing_use": "Never used as the end-to-end CPU benchmark"})
    return features


def command_metrics(truth: list[str], predicted: list[str], *, detected: list[bool] | None = None,
                    ambiguous: list[bool] | None = None, reasons: list[str] | None = None) -> dict:
    y, p = np.asarray(truth), np.asarray(predicted)
    negative, positive = y == "NO_COMMAND", y != "NO_COMMAND"
    movement = np.isin(p, list(MOVEMENT_COMMANDS))
    n_negative, n_positive = int(negative.sum()), int(positive.sum())
    false_movement = int((negative & movement).sum())
    false_commands = int((negative & (p != "NO_COMMAND")).sum())
    missed = int((positive & (p == "NO_COMMAND")).sum())
    correct_commands = int((positive & (p == y)).sum())
    stop = y == "STOP"
    return {
        "images": len(y), "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=list(COMMANDS), average="macro", zero_division=0)),
        "command_order": list(COMMANDS), "confusion_matrix": confusion_matrix(y, p, labels=list(COMMANDS)).tolist(),
        "no_command_images": n_negative, "command_images": n_positive,
        "false_movement_count": false_movement, "false_movement_rate": false_movement / max(n_negative, 1),
        "false_command_count": false_commands, "false_command_rate": false_commands / max(n_negative, 1),
        "missed_command_count": missed, "missed_command_rate": missed / max(n_positive, 1),
        "correct_command_count": correct_commands, "command_recall": correct_commands / max(n_positive, 1),
        "coverage": float((p != "NO_COMMAND").mean()),
        "stop_images": int(stop.sum()), "stop_to_movement_count": int((stop & movement).sum()),
        "no_hand_count": int((~np.asarray(detected, dtype=bool)).sum()) if detected is not None else None,
        "ambiguous_hand_count": int(np.asarray(ambiguous, dtype=bool).sum()) if ambiguous is not None else None,
        "rejection_reasons": dict(Counter(reasons)) if reasons is not None else {},
    }


def _cached_decisions(pipeline, features: dict, method: str, indices: np.ndarray, thresholds: dict) -> list[dict]:
    probabilities = pipeline.predict_proba(features[method][indices])
    valid = features["detected"] if method == "landmarks" else features["hog_valid"]
    return [decide_command(probabilities[position], pipeline.classes_, thresholds,
                           detected=bool(valid[index]), ambiguous=bool(features["ambiguous"][index]))
            for position, index in enumerate(indices)]


def _validation_search(pipeline, features: dict, method: str, rows: list[dict], indices: np.ndarray) -> tuple[dict, dict, list[dict]]:
    candidates = []
    truth = [rows[index]["true_command"] for index in indices]
    probabilities = pipeline.predict_proba(features[method][indices])
    valid = features["detected"] if method == "landmarks" else features["hog_valid"]
    for movement in (.50, .55, .60, .65, .70, .75, .80, .85, .90, .93, .96, .98, 1.0):
        thresholds = {"movement": movement, "stop": .55, "margin": .10}
        decisions = [decide_command(probabilities[position], pipeline.classes_, thresholds,
                                     detected=bool(valid[index]), ambiguous=bool(features["ambiguous"][index]))
                     for position, index in enumerate(indices)]
        scores = command_metrics(truth, [item["command"] for item in decisions])
        feasible = scores["false_movement_rate"] <= .03 and scores["stop_to_movement_count"] == 0
        candidates.append({"thresholds": thresholds, "metrics": scores, "feasible": feasible})
    feasible = [candidate for candidate in candidates if candidate["feasible"]]
    chosen = max(feasible, key=lambda item: (item["metrics"]["accuracy"], -item["thresholds"]["movement"]))
    return chosen["thresholds"], chosen["metrics"], candidates


def benchmark_test(root: Path, pipeline, method: str, thresholds: dict, test_rows: list[dict],
                   warmup_rows: list[dict]) -> tuple[list[dict], dict, dict, dict]:
    """Fresh full-image CPU passes; one-time load and warm-up are excluded."""
    records = []
    with LandmarkExtractor(root / "models" / "hand_landmarker.task") as extractor:
        for row in warmup_rows[:3]:
            image = read_image(root / row["relative_path"])
            observation = extractor.extract(image)
            feature = observation["feature"] if method == "landmarks" else (
                hog_features(image, observation["boxes"][0]) if observation["boxes"] else None)
            if feature is not None:
                pipeline.predict_proba(feature[None])
        for index, row in enumerate(test_rows):
            started = perf_counter()
            image = read_image(root / row["relative_path"])
            observation = extractor.extract(image)
            feature = observation["feature"] if method == "landmarks" else (
                hog_features(image, observation["boxes"][0]) if observation["boxes"] else None)
            detected = feature is not None
            if detected:
                probabilities = pipeline.predict_proba(feature[None])[0]
                result = decide_command(probabilities, pipeline.classes_, thresholds, ambiguous=observation["ambiguous"])
                classifier_command = str(pipeline.classes_[int(np.argmax(probabilities))])
            else:
                probabilities = np.empty(0)
                result = decide_command(probabilities, [], thresholds, detected=False)
                classifier_command = "NO_COMMAND"
            # Finish the deployment path's timer before computing the extra
            # baseline result or writing report fields.
            elapsed_ms = (perf_counter() - started) * 1000.0
            baseline = decide_command(probabilities, pipeline.classes_ if detected else [], BASELINE_THRESHOLDS,
                                      detected=detected, ambiguous=observation["ambiguous"])
            records.append({
                **{name: row[name] for name in ("image_id", "relative_path", "user_id", "gesture", "true_command")},
                **{name: result[name] for name in ("command", "confidence", "accepted", "reason")},
                "raw_command": baseline["command"], "classifier_command": classifier_command,
                "detected": bool(detected), "ambiguous": bool(observation["ambiguous"]),
                "cpu_latency_ms": float(elapsed_ms),
            })
            if (index + 1) % 100 == 0 or index + 1 == len(test_rows):
                print(f"  CPU test {method}: {index + 1}/{len(test_rows)} complete images", flush=True)
    truth = [row["true_command"] for row in records]
    guards = {"detected": [row["detected"] for row in records], "ambiguous": [row["ambiguous"] for row in records]}
    scores = command_metrics(truth, [row["command"] for row in records],
                             reasons=[row["reason"] for row in records], **guards)
    baseline_scores = command_metrics(truth, [row["raw_command"] for row in records], **guards)
    latencies = np.asarray([row["cpu_latency_ms"] for row in records])
    latency = {
        "mean_ms": float(latencies.mean()), "median_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)), "images": len(records),
        "note": "CPU, sequential fresh full-image inference including file decode, automatic hand localization, representation, classification, rejection; no feature cache. Initialization and 3 training-image warm-ups excluded. Disk cache may be warm.",
    }
    return records, scores, baseline_scores, latency


def run_comparison(root: Path, full: bool = False, seed: int = 6216) -> dict:
    root = Path(root).resolve()
    report_root = root / "reports" / "stage2"
    report_root.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    pool, protocols, selection = prepare_protocols(root, full, seed)
    print(f"Comparing 2 methods x 2 protocols on the same {len(pool):,} images.", flush=True)
    features = cache_features(root, pool)
    lookup = {row["image_id"]: index for index, row in enumerate(pool)}
    experiments = []
    stats = {}
    for protocol, rows in protocols.items():
        split_path = root / "data" / "processed" / "stage2" / protocol / "splits.csv"
        stats[protocol] = _protocol_stats(rows, split_path)
        ordered_rows = sorted(rows, key=lambda row: lookup[row["image_id"]])
        indices = {split: np.asarray([lookup[row["image_id"]] for row in rows if row["split"] == split], dtype=int) for split in SPLITS}
        # Annotations label the automatically selected training hand only. They
        # are not accessed while computing validation or test predictions.
        aligned_labels = {index: _matched_training_label(features["boxes"][index], pool[index])
                          for index in indices["train"] if features["detected"][index]
                          and not features["ambiguous"][index]}
        for method in METHODS:
            print(f"Training {protocol} / {method}...", flush=True)
            valid = features["detected"] if method == "landmarks" else features["hog_valid"]
            fit_indices = np.asarray([index for index in indices["train"] if valid[index]
                                      and not features["ambiguous"][index]
                                      and aligned_labels.get(index, "UNMATCHED") != "UNMATCHED"], dtype=int)
            y_train = np.asarray([aligned_labels[index] for index in fit_indices])
            groups = np.asarray([pool[index]["user_id"] for index in fit_indices])
            if set(y_train) != set(COMMANDS):
                raise ValueError(f"Training does not cover five classes for {protocol}/{method}")
            calibration = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
                           if protocol == "B_subject" else StratifiedKFold(n_splits=3, shuffle=True, random_state=seed))
            folds = list(calibration.split(features[method][fit_indices], y_train,
                                            groups if protocol == "B_subject" else None))
            fold_overlap = [len(set(groups[a]) & set(groups[b])) for a, b in folds]
            estimator = make_pipeline(StandardScaler(), SVC(C=8.0, kernel="rbf", gamma="scale",
                class_weight="balanced", random_state=seed, cache_size=256))
            pipeline = CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=folds,
                                             ensemble=False, n_jobs=1)
            fit_started = perf_counter()
            pipeline.fit(features[method][fit_indices], y_train)
            fit_seconds = perf_counter() - fit_started
            thresholds, validation, threshold_search = _validation_search(pipeline, features, method, ordered_rows,
                                                                          indices["val"])
            model_path = root / "models" / "stage2" / protocol / f"{method}.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            training = {
                "split_protocol": protocol, "threshold_selection_split": "val", "split_path": str(split_path),
                "seed": seed, "fit_images": len(fit_indices),
                "fit_image_ids": [pool[index]["image_id"] for index in fit_indices],
                "fit_users": len(set(groups)), "fit_class_counts": dict(Counter(map(str, y_train))),
                "calibration": "3-fold sigmoid CalibratedClassifierCV, ensemble=False; scaler and SVC inside fold estimator",
                "calibration_fold_user_overlap": fold_overlap,
                "fit_seconds": fit_seconds,
                "training_hand_alignment": "Training annotations label the largest automatically detected hand; unmatched and ambiguous training hands are excluded.",
                "evaluation_target": "Image-directory command; all validation/test photos retained, including detection failures.",
                "hyperparameters": {"C": 8.0, "kernel": "rbf", "gamma": "scale", "class_weight": "balanced"},
            }
            bundle = {"schema_version": 2, "method": method, "pipeline": pipeline,
                      "feature_version": FEATURE_VERSION if method == "landmarks" else HOG_FEATURE_VERSION,
                      "model_asset": "hand_landmarker.task", "gesture_to_command": GESTURE_TO_COMMAND,
                      "thresholds": thresholds, "training": training}
            joblib.dump(bundle, model_path, compress=3)
            test_rows = [pool[index] for index in indices["test"]]
            warmup_rows = [pool[index] for index in indices["train"][:3]]
            records, test, baseline_test, latency = benchmark_test(root, pipeline, method, thresholds, test_rows, warmup_rows)
            predictions_path = report_root / f"{protocol}_{method}_test_predictions.csv"
            write_csv(predictions_path, records, PREDICTION_FIELDS)
            record = {"protocol": protocol, "method": method, "model_path": str(model_path),
                      "thresholds": thresholds, "train": training, "validation": validation,
                      "test": test, "baseline_test": baseline_test, "cpu_latency": latency,
                      "predictions_path": str(predictions_path), "validation_threshold_search": threshold_search}
            experiments.append(record)
            write_json(report_root / f"{protocol}_{method}_metrics.json", record)
            print(f"  {protocol}/{method}: accuracy {test['accuracy']:.3f}, macro F1 {test['macro_f1']:.3f}, "
                  f"false movement {test['false_movement_rate']:.3f}, CPU {latency['mean_ms']:.1f} ms/photo", flush=True)
    summary = {
        "schema_version": 1,
        "scope": "Two recognition representations under random-image and subject-independent protocols; one fixed seed and one common image pool.",
        "selection": selection, "protocols": stats, "experiments": experiments,
        "cpu": {"processor": processor_description(), "logical_cpus": psutil.cpu_count(),
                "platform": platform.platform(), "python": platform.python_version(),
                "package_versions": {name: metadata.version(name) for name in ("numpy", "scikit-learn", "scikit-image", "mediapipe", "opencv-contrib-python")},
                "benchmark": "Every test photo timed from disk decoding through rejection, sequential CPU execution; 3 train-photo warm-ups per model; initialization excluded; no feature cache."},
        "run_metadata": {"started_at_utc": started_at, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                         "elapsed_seconds": perf_counter() - started, "failed_test_photos_retained": True,
                         "shared_hand_detector": "MediaPipe CPU HandLandmarker, largest hand; similarly sized hands rejected",
                         "subset_limitation": "Use --full for all 31,833 downloaded photos. A single-seed subset difference does not establish statistical significance."},
    }
    write_json(report_root / "comparison.json", summary)
    from .comparison_reports import generate_reports
    summary["artifacts"] = generate_reports(root, summary)
    write_json(report_root / "comparison.json", summary)
    return summary


def refresh_comparison_reports(root: Path) -> dict:
    """Rebuild presentation artifacts without training or changing measurements."""
    root = Path(root).resolve()
    path = root / "reports" / "stage2" / "comparison.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    from .comparison_reports import generate_reports
    summary["artifacts"] = generate_reports(root, summary)
    write_json(path, summary)
    return summary["artifacts"]

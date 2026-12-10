"""Two recognition representations behind the same automatic hand detector.

HOG is computed from a padded, predicted hand box in the complete input image.
This module has no access to annotations or ground-truth boxes. Both methods
share the same hand selection and command rejection policy from ``vision``.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
from skimage.feature import hog

from .vision import (
    COMMANDS,
    FEATURE_SIZE,
    FEATURE_VERSION,
    LandmarkExtractor,
    ROOT,
    decide_command,
)


METHODS = ("landmarks", "hog")
HOG_FEATURE_VERSION = "hog_gray64_o9_p8_b2_pad025_v1"
HOG_FEATURE_SIZE = 1764
HOG_IMAGE_SIZE = (64, 64)
HOG_PADDING = 0.25


def hog_features(image: np.ndarray, boxxywh_normalized: list | np.ndarray) -> np.ndarray | None:
    """Return fixed HOG features of an automatically predicted normalized box.

    Each side is padded by 25% of the detected width/height, clipped to the
    source image, converted to grayscale, and resized to 64 x 64. Invalid or
    empty boxes produce no feature, which the recognizer treats as rejection.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected a non-empty HxWx3 BGR image")
    box = np.asarray(boxxywh_normalized, dtype=np.float64)
    if box.shape != (4,) or not np.all(np.isfinite(box)):
        return None
    x, y, box_width, box_height = map(float, box)
    if box_width <= 0 or box_height <= 0:
        return None
    height, width = image.shape[:2]
    left = max(0, min(width, int(np.floor((x - HOG_PADDING * box_width) * width))))
    top = max(0, min(height, int(np.floor((y - HOG_PADDING * box_height) * height))))
    right = max(0, min(width, int(np.ceil((x + (1 + HOG_PADDING) * box_width) * width))))
    bottom = max(0, min(height, int(np.ceil((y + (1 + HOG_PADDING) * box_height) * height))))
    if right - left < 2 or bottom - top < 2:
        return None
    crop = image[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, HOG_IMAGE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    ).astype(np.float32, copy=False)
    if features.shape != (HOG_FEATURE_SIZE,) or not np.all(np.isfinite(features)):
        raise RuntimeError("HOG returned an unexpected or non-finite feature vector")
    return features


def extract_observation_features(image: np.ndarray, observation: dict) -> dict[str, np.ndarray | None]:
    """Extract both representations without reading labels or annotations."""
    landmark_feature = observation.get("feature")
    boxes = observation.get("boxes", [])
    return {
        "landmarks": landmark_feature,
        "hog": hog_features(image, boxes[0]) if boxes else None,
    }


class ComparisonRecognizer:
    """Run a saved comparison model on full BGR pixels, using CPU inference.

    ``latency_ms`` includes RGB conversion, hand detection, selected feature
    extraction, SVM probabilities, and command rejection. Disk image decoding
    and one-time model initialization are outside this method's timer.
    """

    def __init__(self, model_path: str | Path):
        model_path = Path(model_path).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Comparison model not found: {model_path}")
        bundle = joblib.load(model_path)
        method = bundle.get("method")
        if method not in METHODS:
            raise ValueError(f"Unknown comparison method: {method!r}")
        expected_version = FEATURE_VERSION if method == "landmarks" else HOG_FEATURE_VERSION
        if bundle.get("feature_version") != expected_version:
            raise ValueError(f"Feature version mismatch for {method}; retrain the comparison model")
        pipeline = bundle["pipeline"]
        expected_size = FEATURE_SIZE if method == "landmarks" else HOG_FEATURE_SIZE
        if hasattr(pipeline, "n_features_in_") and pipeline.n_features_in_ != expected_size:
            raise ValueError(f"Model feature dimension does not match {method}")
        if set(map(str, pipeline.classes_)) != set(COMMANDS):
            raise ValueError("The comparison classifier must cover the five robot outputs")
        thresholds = bundle["thresholds"]
        for name in ("movement", "stop", "margin"):
            value = float(thresholds[name])
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {name} rejection threshold: {value}")
        model_asset = Path(bundle.get("model_asset", "hand_landmarker.task"))
        if not model_asset.is_absolute():
            model_asset = ROOT / "models" / model_asset
        self.bundle = bundle
        self.method = method
        self.pipeline = pipeline
        self.thresholds = thresholds
        self.extractor = LandmarkExtractor(model_asset)

    def predict(self, image: np.ndarray) -> dict:
        started = perf_counter()
        observation = self.extractor.extract(image)
        if self.method == "landmarks":
            feature = observation["feature"]
        else:
            boxes = observation["boxes"]
            feature = hog_features(image, boxes[0]) if boxes else None
        if feature is None:
            output = decide_command(np.empty(0), [], self.thresholds, detected=False)
            if observation["hands"]:
                output["reason"] = "invalid_hand_crop"
        else:
            probabilities = self.pipeline.predict_proba(feature[None])[0]
            output = decide_command(
                probabilities,
                self.pipeline.classes_,
                self.thresholds,
                ambiguous=observation["ambiguous"],
            )
        output["hands"] = observation["hands"]
        output["latency_ms"] = (perf_counter() - started) * 1000.0
        return output

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

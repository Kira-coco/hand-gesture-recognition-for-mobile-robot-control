"""Public-photo STOP spot check; not a formal accuracy or live-camera benchmark.

Independent IMAGE observations avoid tracking between unrelated photographs.
Only single-labelled examples are used; the largest detected hand is selected.
No photograph or landmark coordinates are written by this check.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesture_robot.common import configure_runtime
configure_runtime()
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from gesture_robot.hand_shape import LONG_FINGERS, _finger, classify_hand_shape
from gesture_robot.vision import read_image


def main() -> None:
    groups = defaultdict(list)
    with (ROOT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if json.loads(row["labels_json"]) == [row["gesture"]]:
                groups[row["gesture"]].append(row)
    rng = random.Random(621627)
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ROOT / "models/hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=.35, min_hand_presence_confidence=.5)
    counts, changed = {}, []
    with vision.HandLandmarker.create_from_options(options) as detector:
        for gesture, rows in sorted(groups.items()):
            tally = Counter()
            for row in rng.sample(rows, min(30, len(rows))):
                tally["images"] += 1
                image = read_image(ROOT / row["relative_path"])
                rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not result.hand_landmarks:
                    tally["no_hand"] += 1
                    continue
                index = max(range(len(result.hand_landmarks)), key=lambda i:
                            np.ptp([p.x for p in result.hand_landmarks[i]]) *
                            np.ptp([p.y for p in result.hand_landmarks[i]]))
                points = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[index]])
                fingers = [_finger(points, ids) for ids in LONG_FINGERS]
                states = "".join(f["state"] for f in fingers)
                old_stop = states == "EEEE" and min(f["extension_quality"] for f in fingers) >= .65
                decision = classify_hand_shape(points)
                new_stop = decision["command"] == "STOP"
                # Existing moving shapes must never be intercepted by the new STOP rule.
                if states in ("EEFF", "EFFF", "FFFF"):
                    assert not new_stop, (row["image_id"], states)
                tally["detected"] += 1
                tally["old_stop"] += int(old_stop)
                tally["new_stop"] += int(new_stop)
                if old_stop != new_stop:
                    changed.append({"image_id": row["image_id"], "label": gesture,
                                    "old_stop": old_stop, "new_stop": new_stop})
            counts[gesture] = dict(tally)
            print(gesture, dict(tally), flush=True)
    report = {"status": "passed", "scope": "Public-photo spot check, not a formal accuracy benchmark; largest detected hand",
              "seed": 621627, "per_class": 30, "by_class": counts,
              "changed": changed, "movement_shape_rules_preserved": True,
              "images_saved": 0}
    (ROOT / "reports/webcam/stop_spot_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

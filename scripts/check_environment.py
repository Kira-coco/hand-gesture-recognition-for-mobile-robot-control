"""Check the group package without using a camera or machine-specific paths."""
from pathlib import Path
import csv
from importlib.metadata import version
import json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gesture_robot.common import configure_runtime
configure_runtime()
required={"numpy":"numpy","pandas":"pandas","scikit-learn":"sklearn","scikit-image":"skimage",
          "opencv-contrib-python":"cv2","mediapipe":"mediapipe","pygame":"pygame","matplotlib":"matplotlib"}
versions={}
for package,module in required.items():
    __import__(module);versions[package]=version(package)
for rel in ["models/hand_landmarker.task","models/stage1_svm.joblib",
    "models/stage2/A_random/hog.joblib","models/stage2/A_random/landmarks.joblib",
    "models/stage2/B_subject/hog.joblib","models/stage2/B_subject/landmarks.joblib"]:
    if not (ROOT/rel).is_file():raise FileNotFoundError(ROOT/rel)
with (ROOT/"data/processed/stage1/splits.csv").open(encoding="utf-8-sig",newline="") as stream:
    rows=list(csv.DictReader(stream))
missing=[r["relative_path"] for r in rows if not (ROOT/r["relative_path"]).is_file()]
if missing:raise FileNotFoundError(f"Missing {len(missing)} experiment photos, e.g. {missing[0]}")
result={"status":"passed","experiment_photos":len(rows),"versions":versions,
        "camera_accessed":False,"project_root":str(ROOT)}
print(json.dumps(result,indent=2))
(ROOT/"reports/group_environment_check.json").write_text(json.dumps(result,indent=2),encoding="utf-8")

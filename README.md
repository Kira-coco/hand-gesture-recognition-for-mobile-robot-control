# Hand Gesture Recognition for Mobile Robot Control

A course project that maps hand gestures to safe, discrete commands for a simulated differential-drive mobile robot. The system compares MediaPipe hand-landmark features with HOG features and SVM classifiers, and includes an optional webcam interface.

> MA6216 Project 2 · Group 3

## Project overview

The pipeline detects a hand, extracts visual features, classifies a gesture, and passes accepted commands through a temporal control gate before the robot simulator acts. The control gate avoids issuing motion for missing or rejected input, and an accepted STOP cancels an active motion pulse.

| Gesture | Robot command |
| --- | --- |
| Thumbs up | FORWARD |
| V sign | LEFT |
| Closed fist | RIGHT |
| Open palm | STOP |
| Not selected, undetected, or rejected | NO_COMMAND |

The simulator runs on CPU. Webcam operation is optional; frames are processed locally by the application.

## Implementation

- `gesture_robot/vision.py` — MediaPipe hand localization and landmark feature inference
- `gesture_robot/comparison_features.py` — landmark and HOG feature pipelines with SVM prediction and rejection
- `gesture_robot/comparison.py`, `comparison_reports.py` — train/evaluate both methods and produce reports
- `gesture_robot/live_control.py`, `hand_shape.py`, `webcam.py` — temporal command gating and optional live interface
- `gesture_robot/simulation.py`, `demo.py` — differential-drive simulator and photo-based demo
- `models/` — trained project classifiers and the MediaPipe Hand Landmarker task model
- `reports/stage2/` — aggregate comparison results and figures

## Recorded results

The recorded evaluation uses a fixed 2,380-photo HaGRID sample pool. Each protocol has a 370-photo test set. Protocol A randomly splits images; Protocol B holds out users so that training, validation, and test users are disjoint. CPU timings are from the original benchmark machine and will vary elsewhere.

| Protocol | Method | Accuracy | Macro F1 | False movement | Mean CPU time |
| --- | --- | ---: | ---: | ---: | ---: |
| A — random images | Landmarks + SVM | 86.49% | 0.8668 | 4 / 154 | 21.70 ms |
| A — random images | HOG + SVM | 78.38% | 0.7799 | 5 / 154 | 23.78 ms |
| B — unseen users | Landmarks + SVM | 90.81% | 0.9119 | 3 / 154 | 21.73 ms |
| B — unseen users | HOG + SVM | 67.30% | 0.5845 | 0 / 154 | 24.15 ms |

The HOG model's rejection threshold produced zero observed false movements in Protocol B, while missing 119 of 216 valid commands (55.09%). The zero false-movement result should therefore be read together with its high rejection rate. These are results on the project's fixed sample, not a claim of general performance across all users or environments.

![Aggregate benchmark comparison](reports/stage2/overview.png)

## Run the project on Windows

1. Install 64-bit Python 3.11.
2. Run `Setup-Windows.cmd` to create a virtual environment and install the pinned dependencies.
3. Run `Run-Landmarks-Demo.cmd` for the subject-independent landmark model, or `Run-HOG-Demo.cmd` for the HOG comparison.
4. To try the optional camera interface, run `Run-Webcam-Demo.cmd`. Press **Space** to arm/pause, **X** for emergency stop, **R** to reset, and **Esc** to exit.

The packaged demo models can run without downloading the original photo set. Re-training the comparisons requires preparing the HaGRID sample separately; the original image collection is not included in this repository.

## Data and third-party components

The source coursework package included 2,380 unmodified images from the HaGRID sample. They are excluded here to keep this portfolio repository compact and to avoid republishing the image collection. HaGRID attribution and licensing information were in the original package; consult the dataset publisher's terms before obtaining or using the data.

The MediaPipe Hand Landmarker task file is included for reproducibility. Its source URL and SHA-256 are recorded in `docs/THIRD_PARTY_NOTICES.txt`. MediaPipe license and notice files are in `docs/`. Other dependency notices are provided by their respective packages.

## Repository scope

This is a curated portfolio copy of a group coursework submission. Detailed per-image prediction records, source photos, raw data manifests, and intermediate analysis files are omitted. The group-authored code and trained coursework models do not have a separate open-source license assigned in this repository.

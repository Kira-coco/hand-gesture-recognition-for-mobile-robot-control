# Gesture recognition benchmark

Both methods and protocols use the same 2,380-image HaGRID pool with random seed 6216.

## Methods and splits

MediaPipe locates the hand in each complete image. The two methods represent the detected hand using either normalized landmark geometry or image gradients (HOG). Both use RBF SVMs with C = 8 and three-fold sigmoid calibration fitted within training. B groups calibration folds by user. Each rejection policy is selected on its own validation set. Test metrics retain every image, including localization failures and rejected predictions.

| Protocol | Train images / users | Validation images / users | Test images / users | Shared users: train-val / train-test / val-test |
| --- | ---: | ---: | ---: | ---: |
| A / random images | 1,662 / 1,193 | 348 / 323 | 370 / 328 | 130 / 159 / 55 |
| B / unseen users | 1,662 / 1,083 | 348 / 226 | 370 / 235 | 0 / 0 / 0 |

A splits by image. B keeps each user's images in a single partition.

## Held-out results with the final rejection policy

| Protocol | Method | Accuracy | Macro F1 | False movement | False command incl. STOP | Missed command | CPU mean / P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / random images | Landmarks + SVM | 86.49% | 0.8668 | 2.60% | 2.60% | 20.83% | 21.70 / 28.61 ms |
| A / random images | HOG + SVM | 78.38% | 0.7799 | 3.25% | 3.90% | 34.26% | 23.78 / 30.74 ms |
| B / unseen users | Landmarks + SVM | 90.81% | 0.9119 | 1.95% | 3.25% | 13.43% | 21.73 / 28.23 ms |
| B / unseen users | HOG + SVM | 67.30% | 0.5845 | 0.00% | 0.65% | 55.09% | 24.15 / 30.79 ms |

- False movement is a FORWARD, LEFT or RIGHT output on a true NO_COMMAND input. This is the false-command rate requested in the course brief.
- The broader false-command metric also counts an unintended STOP.
- A missed command is a valid command input whose final output is NO_COMMAND.
- Command recall counts exactly correct outputs among inputs with one of the four valid commands.

## CPU benchmark

- Processor: 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz
- Logical CPUs: 12
- Platform: Windows-10-10.0.26100-SP0
- Python: 3.11.18
- Benchmark dependencies: numpy 2.4.6, scikit-learn 1.9.1, scikit-image 0.26.0, mediapipe 1.1.1, opencv-contrib-python 5.0.0.93

Each model was warmed up with three training photos. Timing covers disk reads, decoding, localization, feature extraction, classification and rejection. Initialization and warm-up are excluded. The benchmark does not reuse extracted features. OS file caching may affect latency.

## Generalization across users

- **Landmarks + SVM**. Baseline accuracy was 86.49% in A and 90.81% in B. Final accuracy was 86.49% in A and 90.81% in B. The validation-selected movement thresholds were 0.50 and 0.50, respectively.
- **HOG + SVM**. Baseline accuracy was 78.38% in A and 82.16% in B. Final accuracy was 78.38% in A and 67.30% in B. The validation-selected movement thresholds were 0.50 and 0.93, respectively.
  The ordering changes after rejection, so the final difference reflects the rejection policies as well as the different data splits.

A single seed and two different sets of test images limit what can be inferred about the effect of splitting by user.

## Rejection ablation

The baseline removes the probability and margin thresholds. It retains hand detection, ambiguity handling and the learned NO_COMMAND class. Both policies are evaluated using the same fitted model and test images.

| Protocol / method | Accuracy | False movement | False command incl. STOP | Missed command |
| --- | ---: | ---: | ---: | ---: |
| A / random images / Landmarks + SVM | 86.49% to 86.49% | 2.60% to 2.60% | 2.60% to 2.60% | 20.83% to 20.83% |
| A / random images / HOG + SVM | 78.38% to 78.38% | 3.25% to 3.25% | 3.90% to 3.90% | 34.26% to 34.26% |
| B / unseen users / Landmarks + SVM | 90.81% to 90.81% | 1.95% to 1.95% | 3.25% to 3.25% | 13.43% to 13.43% |
| B / unseen users / HOG + SVM | 82.16% to 67.30% | 7.14% to 0.00% | 7.79% to 0.65% | 24.07% to 55.09% |

The `stop_to_movement_count` field in each test record tracks unsafe conversions of STOP. Observed error rates describe the evaluated images.

## Error causes

Counts include rows where the final output differs from the true command.

| Protocol / method | Errors | No hand | Ambiguous hands | Predicted NO_COMMAND | Low confidence | Wrong accepted command | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A / random images / Landmarks + SVM | 50 | 26 | 4 | 15 | 0 | 5 | 0 |
| A / random images / HOG + SVM | 80 | 26 | 4 | 44 | 0 | 6 | 0 |
| B / unseen users / Landmarks + SVM | 34 | 13 | 6 | 10 | 0 | 5 | 0 |
| B / unseen users / HOG + SVM | 121 | 13 | 6 | 33 | 67 | 2 | 0 |


## Evidence

- `comparison.csv` and `comparison.json` contain the benchmark records.
- `*_test_predictions.csv` contains every test decision, baseline output and rejection reason.
- `overview.png`, `confusion_matrices.png` and `rejection_comparison.png` summarize the results.
- `failure_cases.png` shows examples selected by image ID from the logged errors.

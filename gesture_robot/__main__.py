"""Command-line entry points for the stage-one demonstration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .common import ROOT, configure_runtime


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="MA6216: gesture images control a simulated robot")
    commands = result.add_subparsers(dest="operation", required=True)
    train = commands.add_parser("train", help="Train the reproducible stage-one SVM baseline")
    train.add_argument("--per-command", type=int, default=350)
    train.add_argument("--per-other", type=int, default=70)
    train.add_argument("--seed", type=int, default=6216)
    compare = commands.add_parser("compare", help="Run both methods under random-image and subject-independent protocols")
    compare.add_argument("--full", action="store_true", help="Use all HaGRID photos instead of the same stage-one subset")
    compare.add_argument("--seed", type=int, default=6216)
    commands.add_parser("report", help="Rebuild comparison charts and report from saved measurements")
    demo = commands.add_parser("demo", help="Run the photo-driven two-dimensional robot demo")
    demo.add_argument("--model", type=Path)
    demo.add_argument("--method", choices=("landmarks", "hog"), help="Choose a stage-two comparison model")
    demo.add_argument("--protocol", choices=("A_random", "B_subject"), help="Use that model's matching test split")
    demo.add_argument("--headless", action="store_true", help="Run offscreen for integration checking")
    demo.add_argument("--frames", type=int, help="Exit after this many frames")
    demo.add_argument("--screenshot", type=Path, help="Save a screenshot of the final frame")
    webcam = commands.add_parser("webcam", help="Use a live local camera to control the simulated robot")
    webcam.add_argument("--camera", type=int, default=0, help="Camera device index, usually 0")
    webcam.add_argument("--model", type=Path, help="An SVM model; using this option selects svm unless --recognizer is explicit")
    webcam.add_argument("--recognizer", choices=("shape", "svm"), help="Default: rotation-tolerant hand shape with video tracking")
    webcam.add_argument("--vocabulary", choices=("thumb", "index"), default="thumb", help="Choose the forward gesture in shape mode")
    webcam.add_argument("--confidence", type=float, default=.75, help="Minimum movement score: geometry quality or SVM probability")
    webcam.add_argument("--confirm-frames", type=int, default=4)
    webcam.add_argument("--timeout", type=float, default=.35, help="Seconds before unrenewed movement stops")
    webcam.add_argument("--probe", action="store_true", help="Read a few camera frames and release it, without saving pictures")
    webcam.add_argument("--headless", action="store_true", help="Offscreen device check, exits after --frames")
    webcam.add_argument("--frames", type=int)
    predict = commands.add_parser("predict", help="Recognize a single RGB photograph")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--model", type=Path, default=ROOT / "models/stage1_svm.joblib")
    commands.add_parser("status", help="Show model/data readiness and the latest metrics")
    return result


def main() -> int:
    configure_runtime()
    args = parser().parse_args()
    try:
        if args.operation == "train":
            if args.per_command < 30 or args.per_other < 10:
                raise ValueError("Use at least 30 photos per command and 10 per other gesture")
            from .training import train_stage1

            metrics = train_stage1(ROOT, args.per_command, args.per_other, args.seed)
            print(json.dumps(metrics, indent=2, ensure_ascii=False))
        elif args.operation == "compare":
            from .comparison import run_comparison

            summary = run_comparison(ROOT, args.full, args.seed)
            print("\nComparison complete: reports/stage2/comparison_report.md")
            for experiment in summary["experiments"]:
                print(f"{experiment['protocol']:10s} {experiment['method']:9s} "
                      f"accuracy={experiment['test']['accuracy']:.3%} "
                      f"false_movement={experiment['test']['false_movement_rate']:.3%} "
                      f"CPU={experiment['cpu_latency']['mean_ms']:.1f}ms")
        elif args.operation == "report":
            from .comparison import refresh_comparison_reports
            print(json.dumps(refresh_comparison_reports(ROOT), indent=2, ensure_ascii=False))
        elif args.operation == "demo":
            if args.model is not None and (args.method or args.protocol):
                raise ValueError("Choose --model, or --method/--protocol, rather than both")
            if args.model is None:
                args.model = (ROOT / "models" / "stage2" / (args.protocol or "B_subject") /
                              f"{args.method or 'landmarks'}.joblib") if (args.method or args.protocol) else ROOT / "models/stage1_svm.joblib"
            if not args.model.is_file():
                raise FileNotFoundError(f"Model missing: {args.model}. Run train for stage one or compare for stage two.")
            if args.frames is not None and args.frames < 1:
                raise ValueError("--frames must be positive")
            from .demo import run_demo

            result = run_demo(ROOT, args.model, args.headless, args.frames, args.screenshot)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        elif args.operation == "webcam":
            if args.probe:
                from .camera import probe_camera
                result = probe_camera(args.camera)
                path = ROOT / "reports/webcam/camera_probe.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(json.dumps(result, indent=2, ensure_ascii=False))
                return 0 if result["status"] == "passed" else 1
            from .webcam import run_webcam
            mode = args.recognizer or ("svm" if args.model is not None else "shape")
            if mode == "shape" and args.model is not None:
                raise ValueError("--model selects an SVM bundle; omit it when using --recognizer shape")
            result = run_webcam(ROOT, args.camera, args.model, args.confidence, args.confirm_frames,
                                args.timeout, args.headless, args.frames, recognizer_mode=mode, vocabulary=args.vocabulary)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        elif args.operation == "predict":
            import cv2
            import joblib
            import numpy as np
            from .vision import GestureRecognizer
            from .comparison_features import ComparisonRecognizer

            if not args.image.is_file():
                raise FileNotFoundError(args.image)
            image = cv2.imdecode(np.fromfile(str(args.image), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode image: {args.image}")
            bundle = joblib.load(args.model)
            recognizer = ComparisonRecognizer(args.model) if bundle.get("method") in ("landmarks", "hog") else GestureRecognizer(args.model)
            try:
                prediction = recognizer.predict(image)
                prediction["detected_hands"] = len(prediction.pop("hands", []))
                print(json.dumps(prediction, indent=2, ensure_ascii=False))
            finally:
                recognizer.close()
        else:
            payload = {"project_root": str(ROOT)}
            for label, path in (
                ("model", ROOT / "models/stage1_svm.joblib"),
                ("dataset", ROOT / "data/manifest.csv"),
                ("metrics", ROOT / "reports/stage1_metrics.json"),
            ):
                payload[label] = {"path": str(path), "exists": path.is_file()}
            comparison_path = ROOT / "reports/stage2/comparison.json"
            payload["comparison"] = {"path": str(comparison_path), "exists": comparison_path.is_file()}
            if comparison_path.is_file():
                comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
                payload["comparison"].update(experiments=len(comparison["experiments"]),
                                             images=comparison["selection"]["images"])
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

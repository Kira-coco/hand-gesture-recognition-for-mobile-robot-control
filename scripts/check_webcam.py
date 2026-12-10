"""Check live control without recording camera images or changing trained models."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from time import monotonic
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gesture_robot.common import configure_runtime
configure_runtime()
from gesture_robot.camera import FramePacket
from gesture_robot.live_control import LiveCommandGate
from gesture_robot.simulation import DifferentialDriveRobot


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def prediction(command: str, confidence: float = .95, accepted: bool = True) -> dict:
    return {"command": command, "confidence": confidence, "accepted": accepted, "reason": "accepted"}


def check_confirmation_and_expiry() -> dict:
    gate = LiveCommandGate()
    require(gate.observe(prediction("FORWARD"), 0) == "NO_COMMAND", "Paused control emitted movement")
    gate.set_armed(True)
    outputs = [gate.observe(prediction("FORWARD"), time) for time in (0, .05, .10, .15)]
    require(outputs == ["NO_COMMAND"] * 3 + ["FORWARD"], "A transient gesture moved before confirmation")
    verified = gate.last_verified
    require(gate.observe(prediction("NO_COMMAND", accepted=False), .20) == "NO_COMMAND", "Rejected input moved")
    require(gate.last_verified == verified, "NO_COMMAND renewed the motion lifetime")
    require(gate.heartbeat(.49) is None and gate.heartbeat(.501) == "STOP", "Missing predictions did not expire movement")
    gate.set_armed(True)
    for time in (1, 1.05, 1.10):
        require(gate.observe(prediction("LEFT"), time) == "NO_COMMAND", "Movement confirmed too early")
    require(gate.observe(prediction("LEFT"), 2) == "NO_COMMAND" and gate.count == 1,
            "Separated frames were mistaken for a stable gesture")
    return {"consecutive_confirmation": "passed", "no_command_does_not_renew": "passed",
            "prediction_timeout": "passed", "gap_resets_confirmation": "passed"}


def check_stop_and_robot() -> dict:
    gate = LiveCommandGate(armed=True)
    robot = DifferentialDriveRobot(pulse_seconds=.30)
    for time in (0, .05, .10, .15):
        robot.apply_command(gate.observe(prediction("FORWARD"), time))
    robot.step(.1)
    require(robot.x > 1.1, "Confirmed model command did not move the robot")
    emitted = gate.observe(prediction("STOP", .60), .16)
    require(emitted == "STOP", "Accepted STOP waited for frame confirmation")
    robot.apply_command(emitted)
    before = robot.pose()
    robot.step(.1)
    require(robot.x == before["x"] and robot.y == before["y"] and robot.v == robot.w == 0,
            "STOP failed to cancel movement immediately")
    gate.set_armed(True)
    for index in range(8):
        require(gate.observe(prediction("RIGHT", .50), 3 + index * .05) == "NO_COMMAND",
                "Low-confidence movement passed the live gate")
    require(gate.set_armed(False) == "STOP", "Pause did not emit a stop")
    return {"accepted_stop_immediate": "passed", "model_drives_motion": "passed",
            "low_confidence_rejected": "passed", "pause_stops": "passed"}


class ReplayFrameSource:
    """Explicit public-data fixture, not a simulated successful camera probe."""
    source_name = "TEST PHOTO REPLAY"

    def __init__(self, image):
        self.image, self.sequence, self.closed = image, 0, False

    def start(self):
        pass

    def latest(self):
        self.sequence += 1
        return FramePacket(self.image, monotonic(), self.sequence)

    def status(self):
        return {"source": self.source_name, "opened": not self.closed, "frames": self.sequence,
                "width": self.image.shape[1], "height": self.image.shape[0], "error": ""}

    def close(self):
        self.closed = True
        return True


def check_real_model_and_ui() -> dict:
    from gesture_robot.webcam import run_webcam
    from gesture_robot.vision import read_image

    with (ROOT / "data/processed/stage2/B_subject/splits.csv").open(encoding="utf-8-sig", newline="") as stream:
        candidates = sorted((row for row in csv.DictReader(stream) if row["split"] == "test" and row["gesture"] == "like"),
                            key=lambda row: row["relative_path"])
    require(bool(candidates), "Public test-image fixture is missing")
    image = read_image(ROOT / candidates[0]["relative_path"])
    source = ReplayFrameSource(image)
    result = run_webcam(ROOT, headless=True, max_frames=70, frame_source=source, initially_armed=True,
                        screenshot=ROOT / "reports/webcam/replay_preview.png",
                        summary_path=ROOT / "reports/webcam/replay_session.json")
    require(result["status"] == "completed" and result["predictions"] >= 4, "Live UI did not run inference")
    require(result["source"] == "TEST PHOTO REPLAY", "Replay was misreported as live camera")
    require(result["emitted_commands"].get("FORWARD", 0) > 0, "Actual classifier output did not reach control")
    require(result["final_robot_pose"]["x"] > 1.1, "Held real-image predictions did not move the robot")
    require(source.closed and result["camera_released"], "Frame source was not released")
    return {"source": result["source"], "image_id": candidates[0]["image_id"],
            "predictions": result["predictions"], "emitted_commands": result["emitted_commands"],
            "final_pose": result["final_robot_pose"], "preview": "reports/webcam/replay_preview.png"}


def main() -> int:
    report = {"status": "running", "checks": {}, "scope": "Temporal control and real-model public-photo replay; no webcam recording"}
    exit_code = 1
    current = "initialization"
    try:
        for current, operation in (("confirmation_and_expiry", check_confirmation_and_expiry),
                                   ("stop_and_motion", check_stop_and_robot),
                                   ("real_model_live_ui", check_real_model_and_ui)):
            print(f"Checking {current}...", flush=True)
            report["checks"][current] = {"status": "passed", "details": operation()}
        report["status"], exit_code = "passed", 0
    except Exception as error:
        report["status"] = "failed"
        report["checks"][current] = {"status": "failed", "error": str(error), "traceback": traceback.format_exc()}
        print(f"FAILED {current}: {error}", file=sys.stderr)
    destination = ROOT / "reports/webcam/validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Webcam control check {report['status']}: {destination}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

"""Local live-camera hand gestures controlling the existing simulated robot."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import monotonic

from .camera import LatestFrameCamera
from .demo import HAND_EDGES
from .live_control import LiveCommandGate
from .simulation import DifferentialDriveRobot


def run_webcam(root: Path, camera_index: int = 0, model_path: Path | None = None,
               confidence: float = .75, confirmation_frames: int = 4,
               timeout: float = .35, headless: bool = False, max_frames: int | None = None,
               *, recognizer_mode: str = "shape", vocabulary: str = "thumb",
               frame_source=None, initially_armed: bool = False,
               screenshot: Path | None = None, summary_path: Path | None = None) -> dict:
    """Show a live preview. By default save only aggregate metadata, not frames.

    frame_source is a test seam: test providers are explicitly labelled in the
    window and reports. The normal command uses the real camera exclusively.
    """
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
        if max_frames is None:
            max_frames = 120
    if max_frames is not None and max_frames < 1:
        raise ValueError("--frames must be positive")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import cv2
    import joblib
    import numpy as np
    import pygame
    from .comparison_features import ComparisonRecognizer
    from .hand_shape import HandShapeRecognizer
    from .vision import GestureRecognizer

    root = Path(root).resolve()
    if recognizer_mode not in ("shape", "svm"):
        raise ValueError("Live recognizer must be shape or svm")
    if recognizer_mode == "svm" and vocabulary != "thumb":
        raise ValueError("The index vocabulary uses --recognizer shape")
    model_path = Path((root / "models/hand_landmarker.task") if recognizer_mode == "shape" else
                      (model_path or root / "models/stage2/B_subject/landmarks.joblib"))
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}; run compare first, or use --model models/stage1_svm.joblib")
    bundle = {"method": "hand_shape"} if recognizer_mode == "shape" else joblib.load(model_path)
    gate = LiveCommandGate(confirmation_frames, confidence, timeout)
    robot = DifferentialDriveRobot(width=8.4, height=4.4, pulse_seconds=min(timeout, .30),
                                   forward_speed=.65, turn_speed=1.30)
    source = frame_source if frame_source is not None else LatestFrameCamera(camera_index)
    source_name = str(getattr(source, "source_name", "TEST FRAME PROVIDER"))
    summary_path = Path(summary_path or root / "reports/webcam/latest_session.json")
    started_at = datetime.now(timezone.utc).isoformat()
    source.start()
    recognizer = None
    session_status = "completed"
    frame_count = predictions = stale_predictions = 0
    commands, emitted_commands = Counter(), Counter()
    latency_sum = 0.0
    last_result = {"command": "NO_COMMAND", "gesture": "NO_COMMAND", "confidence": 0.0,
                   "accepted": False, "reason": "waiting_for_camera", "latency_ms": 0.0, "hands": []}
    last_sequence = -1
    last_prediction_started = -math.inf
    preview_frame = preview_hands = None
    preview_surface = None
    preview_dirty = False
    mirror = True
    ui_started = last_tick = monotonic()
    last_capture_status = {}
    released = False
    screenshot_saved = False
    try:
        recognizer = (HandShapeRecognizer(model_path, vocabulary) if recognizer_mode == "shape" else
                      ComparisonRecognizer(model_path) if bundle.get("method") in ("landmarks", "hog") else GestureRecognizer(model_path))
        pygame.init()
        info = pygame.display.Info()
        initial_size = (1280, 800) if headless else (
            max(640, min(1280, info.current_w - 80)), max(400, min(800, info.current_h - 110)))
        window = pygame.display.set_mode(initial_size, pygame.RESIZABLE)
        pygame.display.set_caption("MA6216 | LIVE CAMERA gesture-controlled robot")
        canvas = pygame.Surface((1280, 800))
        font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        font_path = next((path for path in (font_dir / "segoeui.ttf", font_dir / "arial.ttf") if path.is_file()), None)
        fonts = {size: pygame.font.Font(str(font_path) if font_path else None, size)
                 for size in (14, 16, 18, 20, 24, 28, 32)}
        clock = pygame.time.Clock()
        bg, panel, white, muted = (10, 18, 27), (18, 30, 43), (234, 241, 248), (145, 164, 184)
        green, amber, red = (51, 211, 180), (255, 190, 94), (245, 110, 110)
        buttons = {
            "arm": pygame.Rect(24, 741, 184, 38),
            "stop": pygame.Rect(222, 741, 184, 38),
            "reset": pygame.Rect(420, 741, 150, 38),
            "vocabulary": pygame.Rect(584, 741, 190, 38),
        }

        def text(value: object, x: int, y: int, size: int = 18, color=white) -> None:
            canvas.blit(fonts[size].render(str(value), True, color), (x, y))

        def apply(command: str) -> None:
            robot.apply_command(command)
            if command != "NO_COMMAND":
                emitted_commands[command] += 1

        def handle(action: str) -> None:
            nonlocal mirror, preview_dirty, vocabulary, last_result
            if action == "arm":
                apply(gate.set_armed(not gate.armed))
            elif action == "stop":
                apply(gate.set_armed(False))
                gate.reason = "Emergency stop: press SPACE to enable again"
            elif action == "reset":
                apply(gate.set_armed(False))
                robot.reset()
                gate.reason = "Robot reset: press SPACE to start"
            elif action == "mirror":
                mirror = not mirror
                preview_dirty = True
            elif action == "vocabulary":
                apply(gate.set_armed(False))
                if recognizer_mode == "shape":
                    vocabulary = "index" if vocabulary == "thumb" else "thumb"
                    recognizer.set_vocabulary(vocabulary)
                    last_result = {"command": "NO_COMMAND", "gesture": "unknown", "confidence": 0.0,
                                   "accepted": False, "reason": "vocabulary_changed", "latency_ms": 0.0, "hands": []}
                    gate.reason = f"Forward gesture changed to {vocabulary.upper()}. Press SPACE to start."
                else:
                    gate.reason = "Gesture switching is available with --recognizer shape"

        if initially_armed:
            gate.set_armed(True)
        print(f"{source_name} demo ready. SPACE starts/pauses, X stops, R resets, ESC exits.", flush=True)
        running = True
        while running:
            clock.tick(30)
            now = monotonic()
            dt = max(0.0, min(now - last_tick, .10))
            last_tick = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    window = pygame.display.set_mode((max(640, event.w), max(400, event.h)), pygame.RESIZABLE)
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    else:
                        action = {pygame.K_SPACE: "arm", pygame.K_x: "stop", pygame.K_r: "reset", pygame.K_m: "mirror",
                                  pygame.K_g: "vocabulary"}.get(event.key)
                        if action:
                            handle(action)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    width, height = window.get_size()
                    scale = min(width / 1280, height / 800)
                    point = ((event.pos[0] - (width - 1280 * scale) / 2) / scale,
                             (event.pos[1] - (height - 800 * scale) / 2) / scale)
                    for action, bounds in buttons.items():
                        if bounds.collidepoint(point):
                            handle(action)
            if not running:
                break
            expired = gate.heartbeat(now)
            if expired:
                apply(expired)
            packet = source.latest()
            fresh = packet is not None and now - packet.timestamp <= .30
            if not fresh:
                last_result = {"command": "NO_COMMAND", "gesture": "NO_COMMAND", "confidence": 0.0,
                               "accepted": False, "reason": "camera_stale", "latency_ms": 0.0, "hands": []}
                gate.observe(last_result, now)
            if fresh and packet.sequence != last_sequence and now - last_prediction_started >= 1 / 15:
                last_prediction_started = now
                result = recognizer.predict(packet.frame)
                finished = monotonic()
                if finished - packet.timestamp > .30:
                    result.update(command="NO_COMMAND", accepted=False, reason="stale_frame")
                    stale_predictions += 1
                last_result, last_sequence = result, packet.sequence
                predictions += 1
                latency_sum += float(result["latency_ms"])
                commands[str(result["command"])] += 1
                apply(gate.observe(result, finished))
                preview_frame, preview_hands = packet.frame, result.get("hands", [])
                preview_dirty = True
            # A second check uses wall time after inference, so slow/absent
            # predictions cannot keep renewing a movement pulse.
            expired = gate.heartbeat(monotonic())
            if expired:
                apply(expired)
            robot.step(dt)
            last_capture_status = source.status()
            if preview_dirty and preview_frame is not None:
                annotated = preview_frame.copy()
                height, width = annotated.shape[:2]
                for hand in preview_hands or []:
                    points = [(round(point[0] * width), round(point[1] * height)) for point in hand]
                    for a, b in HAND_EDGES:
                        cv2.line(annotated, points[a], points[b], (60, 235, 175), 2)
                    for point in points:
                        cv2.circle(annotated, point, 3, (35, 95, 255), -1)
                if mirror:
                    annotated = cv2.flip(annotated, 1)
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                surface = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
                factor = min(578 / width, 414 / height)
                preview_surface = pygame.transform.smoothscale(surface, (round(width * factor), round(height * factor)))
                preview_dirty = False

            canvas.fill(bg)
            text("LIVE GESTURE  /  ROBOT CONTROL", 24, 20, 28)
            method = "HAND SHAPE + VIDEO TRACKING" if recognizer_mode == "shape" else bundle.get("method", "landmarks").upper() + " + SVM"
            text(f"{method}   |   Local CPU   |   Camera {camera_index}   |   Mirrored preview: {'ON' if mirror else 'OFF'}", 25, 62, 16, muted)
            forward_gesture = "INDEX FINGER" if vocabulary == "index" else "THUMB OUT"
            text(f"{forward_gesture}: forward     V SIGN: left     FIST: right     OPEN HAND: stop", 25, 90, 16, muted)
            text(source_name, 1053, 26, 16, green if source_name == "LIVE CAMERA" else amber)
            pygame.draw.line(canvas, (40, 58, 75), (24, 119), (1256, 119))
            pygame.draw.rect(canvas, panel, (24, 138, 610, 469), border_radius=12)
            pygame.draw.rect(canvas, panel, (658, 138, 598, 469), border_radius=12)
            text("01   CAMERA INPUT", 40, 151, 16, muted)
            dimensions = f"{last_capture_status.get('width', '?')} x {last_capture_status.get('height', '?')}"
            text(dimensions, 507, 151, 16, muted)
            pygame.draw.rect(canvas, (5, 11, 18), (40, 177, 578, 414), border_radius=7)
            if preview_surface is not None:
                canvas.blit(preview_surface, preview_surface.get_rect(center=(329, 384)))
            if not fresh:
                pygame.draw.rect(canvas, (18, 30, 43), (58, 305, 542, 128), border_radius=8)
                text("WAITING FOR A FRESH CAMERA FRAME", 78, 323, 20, amber)
                text("Close other camera apps or check camera permission.", 78, 360, 16, muted)
                text("Try --camera 1 if you use another camera.", 78, 388, 16, muted)

            text("02   DIFFERENTIAL-DRIVE ROBOT", 676, 151, 16, muted)
            area = pygame.Rect(676, 183, 562, 353)
            scale = min(area.width / robot.width, area.height / robot.height)
            ox, oy = area.centerx - robot.width * scale / 2, area.centery + robot.height * scale / 2

            def point(x: float, y: float) -> tuple[int, int]:
                return round(ox + x * scale), round(oy - y * scale)

            world = pygame.Rect(round(ox), round(oy - robot.height * scale), round(robot.width * scale), round(robot.height * scale))
            pygame.draw.rect(canvas, (28, 42, 55), world, border_radius=7)
            for meter in range(1, math.ceil(robot.width)):
                pygame.draw.line(canvas, (38, 54, 68), point(meter, 0), point(meter, robot.height))
            for meter in range(1, math.ceil(robot.height)):
                pygame.draw.line(canvas, (38, 54, 68), point(0, meter), point(robot.width, meter))
            for x, y, width, height in robot.obstacles or []:
                shelf = pygame.Rect(*point(x, y + height), round(width * scale), round(height * scale))
                pygame.draw.rect(canvas, (70, 86, 100), shelf, border_radius=5)
                pygame.draw.line(canvas, (110, 127, 141), shelf.midleft, shelf.midright, 2)
            if len(robot.trail) > 1:
                pygame.draw.lines(canvas, (41, 155, 145), False, [point(x, y) for x, y in robot.trail], 3)
            center = point(robot.x, robot.y)
            pygame.draw.circle(canvas, green, center, max(12, round(robot.radius * scale)))
            tip = point(robot.x + .30 * math.cos(robot.theta), robot.y + .30 * math.sin(robot.theta))
            pygame.draw.line(canvas, white, center, tip, 4)
            pygame.draw.circle(canvas, white, tip, 4)
            text(f"x {robot.x:.2f} m   y {robot.y:.2f} m   heading {math.degrees(robot.theta):.0f} deg", 676, 550, 16, muted)
            text(f"Robot: {robot.command}   |   Control: {'ENABLED' if gate.armed else 'PAUSED'}", 676, 577, 16, green if gate.armed else amber)

            pygame.draw.rect(canvas, (22, 36, 49), (24, 623, 1232, 100), border_radius=10)
            command = str(last_result["command"])
            accent = green if command in ("FORWARD", "LEFT", "RIGHT") else amber if command == "STOP" else muted
            text(command.replace("_", " "), 42, 632, 28, accent)
            if "stop_open_fingers" in last_result:
                text(f"Open fingers: {last_result['stop_open_fingers']}/4", 430, 643, 16, muted)
            text(gate.reason[:92], 43, 680, 16, muted)
            score_label = "Shape quality" if recognizer_mode == "shape" else "Top-class score"
            text(f"{score_label} {float(last_result['confidence']):.0%}", 855, 636, 18)
            text(f"{float(last_result['latency_ms']):.1f} ms", 1113, 635, 24)
            confirmation = ("STOP: immediate" if command == "STOP" and last_result.get("accepted") else
                            f"Confirm {gate.count}/{gate.confirmation_frames}   |   Need {gate.minimum_confidence:.0%}")
            text(confirmation, 855, 676, 16, muted)
            labels = {"arm": "Pause control" if gate.armed else "Start control [SPACE]",
                      "stop": "Emergency STOP [X]", "reset": "Reset robot [R]",
                      "vocabulary": f"Forward: {vocabulary.upper()} [G]"}
            for action, bounds in buttons.items():
                color = (103, 43, 48) if action == "stop" else (26, 82, 73) if action == "arm" else (36, 55, 72)
                pygame.draw.rect(canvas, color, bounds, border_radius=6)
                rendered = fonts[16].render(labels[action], True, white)
                canvas.blit(rendered, rendered.get_rect(center=bounds.center))
            text("G switch gesture   M mirror   ESC close", 803, 751, 14, muted)
            win_width, win_height = window.get_size()
            factor = min(win_width / 1280, win_height / 800)
            fitted = (max(1, round(1280 * factor)), max(1, round(800 * factor)))
            window.fill(bg)
            window.blit(pygame.transform.smoothscale(canvas, fitted),
                        ((win_width - fitted[0]) // 2, (win_height - fitted[1]) // 2))
            pygame.display.flip()
            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                running = False
        if screenshot is not None:
            screenshot = Path(screenshot)
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(canvas, str(screenshot))
            screenshot_saved = True
    except Exception:
        session_status = "failed"
        raise
    finally:
        robot.apply_command("STOP")
        released = bool(source.close())
        if recognizer is not None:
            recognizer.close()
        summary = {
            "status": session_status, "source": source_name, "started_at_utc": started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(), "model_path": str(model_path),
            "recognizer_mode": recognizer_mode, "vocabulary": vocabulary,
            "score_type": "geometry_quality_not_probability" if recognizer_mode == "shape" else "model_class_probability",
            "camera": last_capture_status, "camera_released": released,
            "ui_frames": frame_count, "predictions": predictions, "stale_predictions": stale_predictions,
            "predicted_commands": dict(commands), "emitted_commands": dict(emitted_commands),
            "mean_inference_ms": latency_sum / predictions if predictions else None,
            "final_robot_pose": robot.pose(), "frames_saved": int(screenshot_saved),
            "elapsed_seconds": monotonic() - ui_started,
            "live_policy": {"minimum_confidence": confidence, "confirmation_frames": confirmation_frames,
                            "command_timeout_seconds": timeout, "max_input_age_seconds": .30,
                            "stop_confirmation": "immediate for an accepted STOP"},
            "scope": "Live unlabelled interaction; this is not an accuracy evaluation. Default capture is local, with no recording.",
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pygame.quit()
    return summary

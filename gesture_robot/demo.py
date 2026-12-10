"""Show real held-out HaGRID image predictions driving a simulated mobile robot."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

from .simulation import DifferentialDriveRobot, COMMANDS


GESTURE_COMMAND = {"like": "FORWARD", "peace": "LEFT", "fist": "RIGHT", "palm": "STOP"}
# This order is fixed before inference. No photo is selected for a successful prediction.
PHOTO_SEQUENCE = [
    "like", "like", "peace", "like", "palm", "call", "fist", "like", "palm",
    "peace", "fist", "like", "one", "palm", "fist", "peace", "like", "palm", "__blank__",
]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
LOG_FIELDS = ["event_index", "sample_index", "image_path", "expected", "gesture", "command",
              "applied_command", "confidence", "accepted", "reason", "latency_ms",
              "robot_x", "robot_y", "robot_theta"]


def build_sequence(root: Path, split_path: Path | None = None) -> list[dict[str, str]]:
    split_path = Path(split_path) if split_path else root / "data" / "processed" / "stage1" / "splits.csv"
    if not split_path.is_file():
        raise FileNotFoundError(f"Run stage-1 training first; split file is missing: {split_path}")
    by_gesture: dict[str, list[dict[str, str]]] = defaultdict(list)
    with split_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"relative_path", "gesture", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Split manifest must contain: {sorted(required)}")
        for row in reader:
            if row["split"] == "test":
                by_gesture[row["gesture"]].append(row)
    for rows in by_gesture.values():
        rows.sort(key=lambda row: row["relative_path"])
    used: Counter[str] = Counter()
    sequence = []
    for gesture in PHOTO_SEQUENCE:
        if gesture == "__blank__":
            sequence.append({"relative_path": "", "gesture": "no hand", "true_command": "NO_COMMAND"})
            continue
        rows = by_gesture.get(gesture, [])
        if not rows:
            raise ValueError(f"The held-out test split has no '{gesture}' photos; rerun training with adequate class coverage")
        row = dict(rows[used[gesture] % len(rows)])
        row["true_command"] = row.get("true_command") or GESTURE_COMMAND.get(gesture, "NO_COMMAND")
        if not (root / row["relative_path"]).is_file():
            raise FileNotFoundError(root / row["relative_path"])
        sequence.append(row)
        used[gesture] += 1
    return sequence


def run_demo(root: Path, model_path: Path | None = None, headless: bool = False,
             max_frames: int | None = None, screenshot: Path | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if headless and max_frames is None:
        max_frames = len(PHOTO_SEQUENCE) * 51
    import cv2
    import joblib
    import numpy as np
    import pygame
    from .vision import GestureRecognizer

    selected_model = Path(model_path or root / "models" / "stage1_svm.joblib")
    bundle = joblib.load(selected_model)
    comparison = bundle.get("method") in ("landmarks", "hog")
    protocol = bundle.get("training", {}).get("split_protocol", "subject_independent")
    if comparison:
        from .comparison_features import ComparisonRecognizer
        recognizer = ComparisonRecognizer(selected_model)
        sequence = build_sequence(root, root / "data" / "processed" / "stage2" / protocol / "splits.csv")
        reports = root / "reports" / "stage2"
        prefix = f"{protocol}_{bundle['method']}_demo"
        caption = f"Stage 2   |   {bundle['method'].upper()} + SVM   |   {protocol}"
    else:
        recognizer = GestureRecognizer(selected_model)
        sequence = build_sequence(root)
        reports = root / "reports"
        prefix = "stage1_demo"
        caption = "Stage 1   |   Real image predictions"
    reports.mkdir(parents=True, exist_ok=True)
    log_path = reports / f"{prefix}_log.csv"
    summary_path = reports / f"{prefix}_summary.json"
    robot = DifferentialDriveRobot(width=8.4, height=4.4)
    background = (10, 18, 27)
    panel = (18, 30, 43)
    muted = (144, 163, 182)
    white = (234, 241, 248)
    cyan = (51, 211, 180)
    colors = {"FORWARD": cyan, "LEFT": (102, 175, 255), "RIGHT": (175, 145, 255),
              "STOP": (255, 189, 94), "NO_COMMAND": (157, 171, 190)}
    pygame.init()
    display_info = pygame.display.Info()
    initial_size = (1280, 800) if headless else (
        max(640, min(1280, display_info.current_w - 80)),
        max(400, min(800, display_info.current_h - 110)),
    )
    window = pygame.display.set_mode(initial_size, pygame.RESIZABLE)
    # Draw at a fixed logical resolution, then scale to the available window.
    # This also keeps every control accessible on smaller laptop displays.
    screen = pygame.Surface((1280, 800))
    pygame.display.set_caption(f"MA6216 Project 2 | Gesture-controlled robot | {caption}")
    # Load a known font file directly: malformed third-party Windows registry
    # entries can make pygame.font.SysFont fail while enumerating system fonts.
    font_directory = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    font_path = next((path for path in (font_directory / "segoeui.ttf", font_directory / "arial.ttf")
                      if path.is_file()), None)
    fonts = {size: pygame.font.Font(str(font_path) if font_path else None, size)
             for size in (14, 16, 18, 20, 24, 28, 34)}
    clock = pygame.time.Clock()
    index = 0
    frames = 0
    playing = True
    auto_advance = True
    photo_elapsed = 0.0
    hold_seconds = 1.65
    image_surface = None
    result: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    controls = [("play", pygame.Rect(28, 742, 126, 36)),
                ("next", pygame.Rect(166, 742, 126, 36)),
                ("reset", pygame.Rect(304, 742, 126, 36)),
                ("mode", pygame.Rect(442, 742, 152, 36))]

    def text(value: object, x: int, y: int, size: int = 18, color=white) -> None:
        screen.blit(fonts[size].render(str(value), True, color), (x, y))

    def infer_current() -> None:
        nonlocal result, image_surface, photo_elapsed
        row = sequence[index]
        if row["relative_path"]:
            bgr = cv2.imdecode(np.fromfile(str(root / row["relative_path"]), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Cannot read demonstration image: {row['relative_path']}")
        else:
            bgr = np.zeros((512, 384, 3), dtype=np.uint8)
        # Only image pixels enter the recognizer; expected labels never control the robot.
        result = recognizer.predict(bgr)
        command = str(result["command"])
        if command not in COMMANDS:
            raise ValueError(f"Recognizer returned an invalid command: {command}")
        if command != "NO_COMMAND" and not bool(result.get("accepted", False)):
            raise ValueError("Recognizer must return NO_COMMAND when it rejects a prediction")
        robot.apply_command(command)
        records.append({
            "event_index": len(records), "sample_index": index,
            "image_path": row["relative_path"] or "<blank RGB image>",
            "expected": row["true_command"], "gesture": result.get("gesture", ""),
            "command": command, "applied_command": command,
            "confidence": round(float(result.get("confidence", 0)), 6),
            "accepted": bool(result.get("accepted", False)), "reason": result.get("reason", ""),
            "latency_ms": round(float(result.get("latency_ms", 0)), 3),
            "robot_x": round(robot.x, 6), "robot_y": round(robot.y, 6), "robot_theta": round(robot.theta, 6),
        })
        annotated = bgr.copy()
        height, width = bgr.shape[:2]
        for landmarks in result.get("hands", []):
            points = [(round(float(p[0]) * width), round(float(p[1]) * height)) for p in landmarks]
            for a, b in HAND_EDGES:
                if max(a, b) < len(points):
                    cv2.line(annotated, points[a], points[b], (70, 230, 170), 2)
            for point in points:
                cv2.circle(annotated, point, 3, (30, 90, 250), -1)
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        raw_surface = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        ratio = min(376 / width, 350 / height)
        image_surface = pygame.transform.smoothscale(raw_surface, (round(width * ratio), round(height * ratio)))
        photo_elapsed = 0.0

    def advance() -> None:
        nonlocal index, playing
        if index + 1 < len(sequence):
            index += 1
            infer_current()
        else:
            playing = False
            robot.apply_command("STOP")

    def reset() -> None:
        nonlocal index, playing
        robot.reset()
        index = 0
        playing = True
        infer_current()

    def handle(action: str) -> None:
        nonlocal playing, auto_advance
        if action == "play":
            playing = not playing
        elif action == "next":
            advance()
        elif action == "reset":
            reset()
        elif action == "mode":
            auto_advance = not auto_advance

    def draw() -> None:
        screen.fill(background)
        text("GESTURE  /  ROBOT CONTROL", 28, 22, 28)
        text(f"MA6216   |   {caption}   |   CPU inference", 29, 63, 16, muted)
        text("Thumb up: FORWARD    V sign: LEFT    Fist: RIGHT    Open palm: STOP", 29, 86, 14, muted)
        text("RANDOM IMAGE SPLIT" if protocol == "A_random" else "TEST USERS ONLY", 1070, 30, 16, cyan)
        pygame.draw.line(screen, (40, 58, 75), (28, 104), (1252, 104))
        pygame.draw.rect(screen, panel, (28, 128, 420, 482), border_radius=14)
        pygame.draw.rect(screen, panel, (474, 128, 778, 482), border_radius=14)
        text("01   INPUT PHOTO", 48, 143, 16, muted)
        text(f"{index + 1:02d} / {len(sequence):02d}", 359, 143, 16, muted)
        pygame.draw.rect(screen, (8, 15, 23), (48, 178, 380, 354), border_radius=8)
        if image_surface is not None:
            screen.blit(image_surface, image_surface.get_rect(center=(238, 355)))
        if not sequence[index]["relative_path"]:
            text("NO HAND INPUT", 155, 340, 20, muted)
        text(f"Photo gesture: {sequence[index]['gesture']}", 48, 546, 18)
        text(f"Expected: {sequence[index]['true_command']}", 48, 574, 16, muted)

        text("02   DIFFERENTIAL-DRIVE WORKSHOP", 496, 143, 16, muted)
        area = pygame.Rect(496, 181, 734, 382)
        scale = min(area.width / robot.width, area.height / robot.height)
        ox = area.centerx - robot.width * scale / 2
        oy = area.centery + robot.height * scale / 2
        world = pygame.Rect(round(ox), round(oy - robot.height * scale), round(robot.width * scale), round(robot.height * scale))

        def point(x: float, y: float) -> tuple[int, int]:
            return round(ox + x * scale), round(oy - y * scale)

        pygame.draw.rect(screen, (28, 42, 55), world, border_radius=7)
        for meter in range(1, math.ceil(robot.width)):
            pygame.draw.line(screen, (38, 54, 68), point(meter, 0), point(meter, robot.height))
        for meter in range(1, math.ceil(robot.height)):
            pygame.draw.line(screen, (38, 54, 68), point(0, meter), point(robot.width, meter))
        for x, y, width, height in robot.obstacles or []:
            shelf = pygame.Rect(*point(x, y + height), round(width * scale), round(height * scale))
            pygame.draw.rect(screen, (70, 86, 100), shelf, border_radius=5)
            pygame.draw.line(screen, (110, 127, 141), shelf.midleft, shelf.midright, 2)
        if len(robot.trail) > 1:
            pygame.draw.lines(screen, (41, 155, 145), False, [point(x, y) for x, y in robot.trail], 3)
        cx, cy = point(robot.x, robot.y)
        radius = max(12, round(robot.radius * scale))
        pygame.draw.circle(screen, cyan, (cx, cy), radius)
        pygame.draw.circle(screen, (15, 50, 54), (cx, cy), radius, 3)
        tip = point(robot.x + 0.30 * math.cos(robot.theta), robot.y + 0.30 * math.sin(robot.theta))
        pygame.draw.line(screen, white, (cx, cy), tip, 4)
        pygame.draw.circle(screen, white, tip, 4)
        text(f"x {robot.x:4.2f} m     y {robot.y:4.2f} m     heading {math.degrees(robot.theta):5.1f} deg", 496, 575, 16, muted)
        text("0.8 s movement pulse   |   STOP cancels immediately   |   Rejection never renews motion", 28, 615, 14, muted)

        command = str(result.get("command", "NO_COMMAND"))
        accent = colors[command]
        pygame.draw.rect(screen, (22, 36, 49), (28, 642, 1224, 82), border_radius=12)
        pygame.draw.rect(screen, accent, (28, 650, 5, 66), border_radius=2)
        text(command.replace("_", " "), 49, 653, 28, accent)
        reason = str(result.get("reason", ""))[:96]
        text(reason, 51, 693, 14, muted)
        confidence = max(0.0, min(1.0, float(result.get("confidence", 0))))
        text(f"Confidence {confidence:.0%}", 820, 654, 18)
        pygame.draw.rect(screen, (48, 66, 82), (820, 689, 195, 6), border_radius=3)
        pygame.draw.rect(screen, accent, (820, 689, round(195 * confidence), 6), border_radius=3)
        text(f"{float(result.get('latency_ms', 0)):.1f} ms", 1062, 654, 24)
        text("photo -> command / CPU", 1055, 692, 14, muted)
        labels = {"play": "Pause" if playing else "Play", "next": "Next photo", "reset": "Reset robot", "mode": "Mode: AUTO" if auto_advance else "Mode: STEP"}
        for action, rect in controls:
            pygame.draw.rect(screen, (36, 55, 72), rect, border_radius=7)
            rendered = fonts[16].render(labels[action], True, white)
            screen.blit(rendered, rendered.get_rect(center=rect.center))
        text("SPACE pause   N next   R reset   M mode   S screenshot   ESC close", 624, 750, 14, muted)
        window_width, window_height = window.get_size()
        factor = min(window_width / 1280, window_height / 800)
        fitted = (max(1, round(1280 * factor)), max(1, round(800 * factor)))
        window.fill(background)
        window.blit(pygame.transform.smoothscale(screen, fitted),
                    ((window_width - fitted[0]) // 2, (window_height - fitted[1]) // 2))
        pygame.display.flip()

    status = "completed"
    try:
        infer_current()
        running = True
        while running:
            dt = 1 / 30 if headless else min(clock.tick(60) / 1000, 0.05)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    window = pygame.display.set_mode((max(640, event.w), max(400, event.h)), pygame.RESIZABLE)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_s:
                        pygame.image.save(screen, str(reports / f"{prefix}_preview.png"))
                    else:
                        action = {pygame.K_SPACE: "play", pygame.K_n: "next", pygame.K_RIGHT: "next", pygame.K_r: "reset", pygame.K_m: "mode"}.get(event.key)
                        if action:
                            handle(action)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    window_width, window_height = window.get_size()
                    factor = min(window_width / 1280, window_height / 800)
                    logical_position = (
                        (event.pos[0] - (window_width - 1280 * factor) / 2) / factor,
                        (event.pos[1] - (window_height - 800 * factor) / 2) / factor,
                    )
                    for action, rect in controls:
                        if rect.collidepoint(logical_position):
                            handle(action)
            if playing:
                robot.step(dt)
                photo_elapsed += dt
                if auto_advance and photo_elapsed >= hold_seconds:
                    advance()
            draw()
            frames += 1
            if max_frames is not None and frames >= max_frames:
                running = False
            if headless and not playing and index == len(sequence) - 1:
                running = False
        if screenshot:
            screenshot = Path(screenshot)
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(screen, str(screenshot))
    except Exception:
        status = "failed"
        raise
    finally:
        robot.apply_command("STOP")
        recognizer.close()
        with log_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        summary = {
            "status": status, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": f"{protocol} test split; fixed sequence chosen before inference",
            "model_path": str(selected_model),
            "protocol": protocol, "method": bundle.get("method", "landmarks"),
            "headless": headless, "frames": frames, "sequence_length": len(sequence),
            "images_processed": len(records),
            "predicted_commands": dict(Counter(row["command"] for row in records)),
            "applied_commands": dict(Counter(row["applied_command"] for row in records)),
            "final_pose": robot.pose(), "log_path": str(log_path),
            "screenshot": str(screenshot) if screenshot else None,
            "motion_policy": "bounded 0.8 s pulses; NO_COMMAND does not renew; STOP cancels immediately",
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        pygame.quit()
    return summary

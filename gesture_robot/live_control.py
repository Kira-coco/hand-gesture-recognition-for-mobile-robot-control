"""Temporal command confirmation and expiry for a live camera stream."""

from __future__ import annotations

from dataclasses import dataclass, field
import math


MOVEMENT = {"FORWARD", "LEFT", "RIGHT"}


@dataclass
class LiveCommandGate:
    confirmation_frames: int = 4
    minimum_confidence: float = .75
    timeout_seconds: float = .35
    armed: bool = False
    candidate: str = field(default="NO_COMMAND", init=False)
    count: int = field(default=0, init=False)
    active: str = field(default="STOP", init=False)
    last_verified: float | None = field(default=None, init=False)
    last_observation: float | None = field(default=None, init=False)
    reason: str = field(default="Press SPACE or Start control", init=False)

    def __post_init__(self) -> None:
        if self.confirmation_frames < 1 or not 0 <= self.minimum_confidence <= 1:
            raise ValueError("Invalid frame confirmation or confidence threshold")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("Command timeout must be positive")

    def set_armed(self, value: bool) -> str:
        self.armed = bool(value)
        self.candidate, self.count, self.active = "NO_COMMAND", 0, "STOP"
        self.last_verified = self.last_observation = None
        self.reason = "Show one clear gesture" if self.armed else "Control paused"
        return "STOP"

    def observe(self, result: dict, now: float) -> str:
        """Return only a real, accepted model command, or NO_COMMAND/STOP."""
        if not math.isfinite(now):
            raise ValueError("Observation time must be finite")
        if self.last_observation is not None and now - self.last_observation > self.timeout_seconds:
            self.candidate, self.count = "NO_COMMAND", 0
        self.last_observation = now
        command = str(result.get("command", "NO_COMMAND"))
        accepted = bool(result.get("accepted", False))
        confidence = float(result.get("confidence", 0))
        # A recognized STOP never waits for temporal confirmation.
        if command == "STOP" and accepted:
            self.candidate, self.count, self.active = "NO_COMMAND", 0, "STOP"
            self.last_verified = None
            self.reason = "STOP recognized: movement cancelled"
            return "STOP"
        if not self.armed:
            self.candidate, self.count = "NO_COMMAND", 0
            self.reason = "Press SPACE or Start control"
            return "NO_COMMAND"
        if command not in MOVEMENT or not accepted or not math.isfinite(confidence) or confidence < self.minimum_confidence:
            self.candidate, self.count = "NO_COMMAND", 0
            self.reason = "No new movement: " + str(result.get("reason", "uncertain"))
            if command in MOVEMENT and confidence < self.minimum_confidence:
                self.reason = f"Hold a clearer gesture (need {self.minimum_confidence:.0%})"
            return "NO_COMMAND"
        if command == self.candidate:
            self.count = min(self.count + 1, self.confirmation_frames)
        else:
            self.candidate, self.count = command, 1
        if self.count < self.confirmation_frames:
            self.reason = f"Hold steady: {self.count}/{self.confirmation_frames} matching frames"
            return "NO_COMMAND"
        self.active, self.last_verified = command, now
        self.reason = "Confirmed gesture: " + command
        return command

    def heartbeat(self, now: float) -> str | None:
        if self.active in MOVEMENT and (not self.armed or self.last_verified is None or
                                       now - self.last_verified >= self.timeout_seconds):
            self.active, self.last_verified = "STOP", None
            self.candidate, self.count = "NO_COMMAND", 0
            self.reason = "Movement expired: show a fresh, stable gesture"
            return "STOP"
        return None

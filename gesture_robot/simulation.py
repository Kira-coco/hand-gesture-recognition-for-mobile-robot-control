"""A small differential-drive robot with bounded command pulses.

This module has no graphics or vision dependencies. Distances are metres,
angles are radians, and positive angular velocity turns counter-clockwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math


COMMANDS = {"FORWARD", "LEFT", "RIGHT", "STOP", "NO_COMMAND"}


@dataclass
class DifferentialDriveRobot:
    width: float = 6.4
    height: float = 4.4
    pulse_seconds: float = 0.8
    wheel_base: float = 0.30
    radius: float = 0.17
    forward_speed: float = 0.8
    turn_speed: float = 1.45
    obstacles: list[tuple[float, float, float, float]] | None = None
    x: float = field(init=False)
    y: float = field(init=False)
    theta: float = field(init=False)
    v: float = field(init=False)
    w: float = field(init=False)
    time: float = field(init=False)
    deadline: float = field(init=False)
    command: str = field(init=False)
    last_received: str = field(init=False)
    collision_count: int = field(init=False)
    trail: list[tuple[float, float]] = field(init=False)

    def __post_init__(self) -> None:
        if min(self.width, self.height, self.pulse_seconds, self.wheel_base) <= 0:
            raise ValueError("World dimensions, wheel base, and pulse duration must be positive")
        if self.obstacles is None:
            self.obstacles = [
                (self.width * 0.56, 0.55, 1.15, 0.75),
                (self.width * 0.74, self.height - 1.3, 1.15, 0.75),
            ]
        self.reset()

    def reset(self) -> None:
        self.x, self.y, self.theta = 1.1, self.height / 2.0, 0.0
        self.v = self.w = self.time = self.deadline = 0.0
        self.command = self.last_received = "STOP"
        self.collision_count = 0
        self.trail = [(self.x, self.y)]

    @property
    def wheel_speeds(self) -> tuple[float, float]:
        return self.v - self.w * self.wheel_base / 2, self.v + self.w * self.wheel_base / 2

    def apply_command(self, command: str) -> None:
        if command not in COMMANDS:
            raise ValueError(f"Unknown robot command: {command}")
        self.last_received = command
        if command == "NO_COMMAND":
            # Rejecting a photo never creates or renews a movement pulse.
            return
        if command == "STOP":
            self.v = self.w = 0.0
            self.deadline = self.time
            self.command = "STOP"
            return
        self.v = self.forward_speed if command == "FORWARD" else 0.0
        self.w = self.turn_speed if command == "LEFT" else -self.turn_speed if command == "RIGHT" else 0.0
        self.deadline = self.time + self.pulse_seconds
        self.command = command

    def _free(self, x: float, y: float) -> bool:
        if not (self.radius <= x <= self.width - self.radius and self.radius <= y <= self.height - self.radius):
            return False
        for ox, oy, ow, oh in self.obstacles or []:
            closest_x = min(max(x, ox), ox + ow)
            closest_y = min(max(y, oy), oy + oh)
            if math.hypot(x - closest_x, y - closest_y) < self.radius:
                return False
        return True

    def step(self, dt: float) -> None:
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be a finite nonnegative duration")
        moving_dt = max(0.0, min(dt, self.deadline - self.time))
        if moving_dt:
            left, right = self.wheel_speeds
            velocity = (right + left) / 2
            angular = (right - left) / self.wheel_base
            theta_end = self.theta + angular * moving_dt
            if abs(angular) > 1e-10:
                next_x = self.x + velocity / angular * (math.sin(theta_end) - math.sin(self.theta))
                next_y = self.y - velocity / angular * (math.cos(theta_end) - math.cos(self.theta))
            else:
                next_x = self.x + velocity * moving_dt * math.cos(self.theta)
                next_y = self.y + velocity * moving_dt * math.sin(self.theta)
            if self._free(next_x, next_y):
                self.x, self.y = next_x, next_y
                self.theta = (theta_end + math.pi) % (2 * math.pi) - math.pi
                if math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 0.025:
                    self.trail.append((self.x, self.y))
            else:
                self.collision_count += 1
                self.v = self.w = 0.0
                self.deadline = self.time
                self.command = "STOP"
        self.time += dt
        if self.time >= self.deadline:
            self.v = self.w = 0.0
            self.command = "STOP"

    def pose(self) -> dict[str, float | int]:
        return {
            "x": self.x, "y": self.y, "theta": self.theta,
            "v": self.v, "w": self.w, "time": self.time,
            "deadline": self.deadline, "collisions": self.collision_count,
        }

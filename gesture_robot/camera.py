"""Latest-frame camera capture; no recording and no network access."""

from __future__ import annotations

from dataclasses import dataclass
import os
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any


@dataclass(frozen=True)
class FramePacket:
    frame: Any
    timestamp: float
    sequence: int


class LatestFrameCamera:
    """Read camera frames off the UI thread and retain only the freshest one."""

    source_name = "LIVE CAMERA"

    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        if index < 0:
            raise ValueError("Camera index must be nonnegative")
        self.index, self.width, self.height = index, width, height
        self._lock, self._stop = Lock(), Event()
        self._packet: FramePacket | None = None
        self._thread: Thread | None = None
        self._metadata = {"camera_index": index, "opened": False, "backend": None,
                          "frames": 0, "error": "Opening camera...", "source": self.source_name}

    def start(self) -> None:
        if self._thread is None:
            self._thread = Thread(target=self._capture, name="Project2-camera", daemon=True)
            self._thread.start()

    def latest(self) -> FramePacket | None:
        with self._lock:
            return self._packet

    def status(self) -> dict:
        with self._lock:
            return dict(self._metadata)

    def _capture(self) -> None:
        import cv2

        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY) if os.name == "nt" else (cv2.CAP_ANY,)
        sequence = 0
        while not self._stop.is_set():
            capture = None
            try:
                for backend in backends:
                    if self._stop.is_set():
                        return
                    candidate = cv2.VideoCapture(self.index, backend)
                    if candidate.isOpened():
                        capture = candidate
                        break
                    candidate.release()
                if capture is None:
                    with self._lock:
                        self._metadata.update(opened=False, error="Camera unavailable. Close other camera apps, check permission, or try --camera 1.")
                    self._stop.wait(1.5)
                    continue
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                capture.set(cv2.CAP_PROP_FPS, 30)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                with self._lock:
                    self._metadata.update(opened=True, backend=capture.getBackendName(), error="Waiting for first frame...")
                failures = 0
                while not self._stop.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None or not frame.size:
                        failures += 1
                        with self._lock:
                            self._metadata["error"] = "Camera frame interrupted; movement will expire."
                        if failures >= 20:
                            break
                        self._stop.wait(.05)
                        continue
                    failures = 0
                    sequence += 1
                    packet = FramePacket(frame, monotonic(), sequence)
                    with self._lock:
                        self._packet = packet
                        self._metadata.update(opened=True, width=frame.shape[1], height=frame.shape[0],
                                              frames=sequence, error="")
            except Exception as error:
                with self._lock:
                    self._metadata.update(opened=False, error=f"Camera error: {error}")
                self._stop.wait(1)
            finally:
                if capture is not None:
                    capture.release()
                with self._lock:
                    self._metadata["opened"] = False

    def close(self) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return self._thread is None or not self._thread.is_alive()


def probe_camera(index: int = 0, timeout: float = 12) -> dict:
    """Confirm live frame access, report dimensions, then release the device."""
    camera = LatestFrameCamera(index)
    started = monotonic()
    camera.start()
    try:
        while monotonic() - started < timeout:
            packet = camera.latest()
            if packet is not None and packet.sequence >= 3:
                return {"status": "passed", **camera.status(), "elapsed_seconds": monotonic() - started,
                        "frames_saved": 0}
            camera._stop.wait(.05)
        return {"status": "failed", **camera.status(), "elapsed_seconds": monotonic() - started,
                "frames_saved": 0}
    finally:
        camera.close()

"""Threaded RAM-only video stream reader with exponential-backoff reconnection."""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from typing import Optional, Union
from urllib.parse import urlparse

# Must be set before OpenCV/FFmpeg opens any RTSP stream for zero-buffer TCP playback with 5s I/O timeout
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|rw_timeout;5000000|fflags;nobuffer+discardcorrupt|flags;low_delay|max_delay;0|reorder_queue_size;0|probesize;65536|analyzeduration;100000|flush_packets;1",
)

import cv2
import numpy as np

logger = logging.getLogger("vision.camera")


class CameraStream:
    """Continuously reads the latest frame from a camera/RTSP/video source into RAM."""

    def __init__(
        self,
        camera_id: int,
        source: str,
        name: str = "",
        low_latency_drain: bool = True,
    ) -> None:
        self.camera_id = camera_id
        self.source = source.strip()
        self.name = name or f"Camera {camera_id}"
        self.low_latency_drain = bool(low_latency_drain)
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_timestamp: float = 0.0
        self._frame_seq: int = 0
        self._running = False
        self._generation: int = 0
        self._thread: Optional[threading.Thread] = None
        self._connected = False
        self._last_restart_at: float = 0.0

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_file_source(self) -> bool:
        _, is_file = self._parse_source()
        return is_file

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._generation += 1
        gen = self._generation
        self._thread = threading.Thread(
            target=self._reader_loop,
            args=(gen,),
            name=f"cam-reader-{self.camera_id}-g{gen}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._generation += 1
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def force_reconnect_if_stalled(self, stall_seconds: float = 8.0) -> bool:
        """Spawn a fresh RTSP reader if the current reader hung inside FFmpeg C++ (> stall_seconds)."""
        if not self._running or self.is_file_source:
            return False
        now = time.monotonic()
        with self._lock:
            last_ts = self._latest_timestamp
        if last_ts <= 0.0:
            return False
        age = now - last_ts
        if age < max(4.0, float(stall_seconds)):
            return False
        if (now - self._last_restart_at) < max(6.0, float(stall_seconds)):
            return False
        self._last_restart_at = now
        self._connected = False
        self._generation += 1
        gen = self._generation
        # Reset timestamp slightly so watchdog doesn't re-trigger while FFmpeg handshake completes
        with self._lock:
            self._latest_timestamp = now
        logger.warning(
            "[%s] No new frame for %.1fs — spawning fresh RTSP reader (gen=%d)...",
            self.name,
            age,
            gen,
        )
        self._thread = threading.Thread(
            target=self._reader_loop,
            args=(gen,),
            name=f"cam-reader-{self.camera_id}-g{gen}",
            daemon=True,
        )
        self._thread.start()
        return True

    def set_low_latency_drain(self, enabled: bool) -> None:
        self.low_latency_drain = bool(enabled)

    def update_source(self, source: str, name: str = "") -> None:
        if source.strip() != self.source:
            self.stop()
            self.source = source.strip()
            if name:
                self.name = name
            with self._lock:
                self._latest_frame = None
            self.start()
        elif name:
            self.name = name

    def get_latest_frame(self) -> tuple[Optional[np.ndarray], float]:
        """Return a shallow reference/copy of the latest RAM frame and its timestamp."""
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0
            return self._latest_frame.copy(), self._latest_timestamp

    def get_latest_frame_ref(self) -> tuple[Optional[np.ndarray], float]:
        """Return a zero-copy read-only reference to the latest RAM frame and its timestamp."""
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0
            return self._latest_frame, self._latest_timestamp

    def get_frame_age_seconds(self) -> float:
        """Seconds elapsed since the last decoded frame arrived."""
        with self._lock:
            if self._latest_timestamp <= 0.0:
                return 0.0
            return max(0.0, time.monotonic() - self._latest_timestamp)

    def get_latest_frame_info(self) -> tuple[Optional[np.ndarray], int, float]:
        """Return (frame_copy, monotonic_seq, timestamp) thread-safely without buffer reuse corruption."""
        with self._lock:
            if self._latest_frame is None:
                return None, self._frame_seq, 0.0
            return self._latest_frame.copy(), self._frame_seq, self._latest_timestamp

    def get_snapshot_jpeg(self, quality: int = 88) -> Optional[bytes]:
        """Encode the latest crisp RAM frame to JPEG bytes in memory (never written to disk)."""
        frame, _ = self.get_latest_frame()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return None
        return buf.tobytes()

    def _parse_source(self) -> tuple[Union[int, str], bool]:
        if self.source.isdigit():
            return int(self.source), False
        is_file = os.path.isfile(self.source) and not self.source.lower().startswith("rtsp://")
        return self.source, is_file

    def _poke_rtsp_host(self, rtsp_url: str) -> None:
        """Send a quick TCP SYN/ARP wake before FFmpeg opens RTSP on sleepy WiFi cameras."""
        try:
            parsed = urlparse(rtsp_url)
            host = parsed.hostname
            port = parsed.port or 554
            if host:
                sock = socket.create_connection((host, port), timeout=1.0)
                sock.close()
        except Exception:
            pass

    def _reader_loop(self, generation: Optional[int] = None) -> None:
        backoff = 1.0
        max_backoff = 5.0
        my_gen = self._generation if generation is None else generation

        while self._running and self._generation == my_gen:
            parsed_source, is_file = self._parse_source()
            if isinstance(parsed_source, str) and parsed_source.lower().startswith("rtsp://"):
                self._poke_rtsp_host(parsed_source)
                cap = cv2.VideoCapture(parsed_source, cv2.CAP_FFMPEG)
            else:
                cap = cv2.VideoCapture(parsed_source)

            if not cap.isOpened():
                self._connected = False
                logger.warning(
                    "[%s] Unable to open source '%s'. Retrying in %.1fs...",
                    self.name,
                    self.source,
                    backoff,
                )
                cap.release()
                self._sleep_interruptible(backoff, my_gen)
                backoff = min(max_backoff, backoff * 2.0)
                continue

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._connected = True
            backoff = 1.0
            logger.info("[%s] Connected to video source '%s'", self.name, self.source)

            # Throttle video-file playback to source FPS so .mp4 test loops behave naturally
            file_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0.0
            file_delay = (1.0 / file_fps) if (is_file and file_fps and file_fps > 1.0) else 0.0

            while self._running and self._generation == my_gen:
                if not is_file and self.low_latency_drain:
                    t_grab0 = time.perf_counter()
                    ok_grab = cap.grab()
                    grab_elapsed = time.perf_counter() - t_grab0
                    # Drain up to 3 buffered frames if grab returned instantaneously (< 4ms)
                    drained = 0
                    while ok_grab and drained < 3 and grab_elapsed < 0.004:
                        t_next0 = time.perf_counter()
                        if not cap.grab():
                            ok_grab = False
                            break
                        grab_elapsed = time.perf_counter() - t_next0
                        drained += 1
                    ok, frame = cap.retrieve() if ok_grab else (False, None)
                else:
                    ok, frame = cap.read()

                if not self._running or self._generation != my_gen:
                    break

                if not ok or frame is None:
                    if is_file:
                        # Loop .mp4 test videos seamlessly
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            with self._lock:
                                if self._generation == my_gen:
                                    self._latest_frame = frame
                                    self._latest_timestamp = time.monotonic()
                                    self._frame_seq += 1
                            continue
                    self._connected = False
                    logger.warning("[%s] Stream dropped. Reconnecting...", self.name)
                    break

                with self._lock:
                    if self._generation == my_gen:
                        self._latest_frame = frame
                        self._latest_timestamp = time.monotonic()
                        self._frame_seq += 1

                if file_delay > 0:
                    time.sleep(file_delay)

            cap.release()
            if self._running and self._generation == my_gen:
                self._sleep_interruptible(backoff, my_gen)
                backoff = min(max_backoff, backoff * 2.0)

    def _sleep_interruptible(self, seconds: float, generation: Optional[int] = None) -> None:
        end = time.monotonic() + seconds
        while self._running and (generation is None or self._generation == generation) and time.monotonic() < end:
            time.sleep(min(0.25, max(0.01, end - time.monotonic())))

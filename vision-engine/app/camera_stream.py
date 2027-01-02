"""Threaded RAM-only video stream reader with exponential-backoff reconnection."""

from __future__ import annotations

from collections import deque
import logging
import os
import socket
import sys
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
        max_width: int = 1280,
        max_height: int = 720,
        target_capture_fps: float = 0.0,
    ) -> None:
        self.camera_id = camera_id
        self.source = source.strip()
        self.name = name or f"Camera {camera_id}"
        self.low_latency_drain = bool(low_latency_drain)
        self.max_width = max(320, int(max_width or 1280))
        self.max_height = max(240, int(max_height or 720))
        self.target_capture_fps = max(0.0, float(target_capture_fps or 0.0))
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_timestamp: float = 0.0
        self._frame_seq: int = 0
        self._frame_burst: deque[tuple[np.ndarray, float]] = deque(maxlen=4)
        self._running = False
        self._generation: int = 0
        self._thread: Optional[threading.Thread] = None
        self._connected = False
        self._last_restart_at: float = 0.0
        self._reconnect_count: int = 0
        self._last_error: str = ""
        self._capture_width: int = 0
        self._capture_height: int = 0
        self._measured_fps: float = 0.0
        self._fps_window_t0: float = time.monotonic()
        self._fps_window_frames: int = 0
        self._quality_last_at: float = 0.0
        self._quality_brightness: float = 0.0
        self._quality_glare_pct: float = 0.0
        self._quality_sharpness: float = 0.0

    def update_capture_profile(
        self,
        max_width: int,
        max_height: int,
        target_capture_fps: float = 0.0,
    ) -> None:
        self.max_width = max(320, int(max_width or 1280))
        self.max_height = max(240, int(max_height or 720))
        self.target_capture_fps = max(0.0, float(target_capture_fps or 0.0))

    def _fit_frame_budget(self, frame: np.ndarray) -> np.ndarray:
        """Downscale oversized RTSP/4K frames in RAM to the host PC resolution cap."""
        if frame is None or frame.size == 0:
            return frame
        fh, fw = frame.shape[:2]
        self._capture_width = int(fw)
        self._capture_height = int(fh)
        if fw <= self.max_width and fh <= self.max_height:
            return frame
        scale = min(self.max_width / float(fw), self.max_height / float(fh))
        if scale >= 0.99:
            return frame
        nw = max(2, int(round(fw * scale)))
        nh = max(2, int(round(fh * scale)))
        return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)

    def get_health_snapshot(self) -> dict:
        with self._lock:
            age = round(max(0.0, time.monotonic() - self._latest_timestamp), 1) if self._latest_timestamp > 0 else -1.0
            frame_ref = self._latest_frame
        now_m = time.monotonic()
        if frame_ref is not None and (now_m - self._quality_last_at) >= 5.0:
            self._quality_last_at = now_m
            try:
                small = cv2.resize(frame_ref, (320, 180), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                self._quality_brightness = round(float(np.mean(gray)), 1)
                self._quality_glare_pct = round(float(np.mean(gray >= 245)) * 100.0, 1)
                self._quality_sharpness = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
            except Exception:
                pass
        return {
            "camera_id": self.camera_id,
            "name": self.name,
            "connected": bool(self._connected),
            "reconnect_count": int(self._reconnect_count),
            "last_error": self._last_error,
            "capture_res": f"{self._capture_width}x{self._capture_height}" if self._capture_width > 0 else "",
            "measured_fps": round(self._measured_fps, 1),
            "last_frame_age_s": age,
            "brightness": self._quality_brightness,
            "glare_pct": self._quality_glare_pct,
            "sharpness": self._quality_sharpness,
        }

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
        self._started_at = time.monotonic()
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
            reconnect_grace_until = float(getattr(self, "_reconnect_grace_until", 0.0))
            if now < reconnect_grace_until:
                return False
            if last_ts <= 0.0:
                started_at = float(getattr(self, "_started_at", 0.0))
                if started_at <= 0.0 or (now - started_at) < max(12.0, float(stall_seconds) * 1.5):
                    return False
                age = now - started_at
            else:
                age = now - last_ts
                if age < max(4.0, float(stall_seconds)):
                    return False
            if (now - self._last_restart_at) < max(6.0, float(stall_seconds)):
                return False
            self._last_restart_at = now
            self._connected = False
            self._generation += 1
            gen = self._generation
            # Hold watchdog cooldown separately without fabricating a fake fresh _latest_timestamp
            self._reconnect_grace_until = now + max(6.0, float(stall_seconds))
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
                self._frame_burst.clear()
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

    def get_sharpest_recent_frame(
        self,
        roi_norms: Optional[list[tuple[float, float, float, float]]] = None,
        max_age_s: float = 0.45,
    ) -> Optional[np.ndarray]:
        """Pick the sharpest (least motion-blurred) frame from the recent 4-frame burst for fast-walker Face-ID."""
        now_m = time.monotonic()
        with self._lock:
            candidates = [(f, ts) for f, ts in self._frame_burst if (now_m - ts) <= max_age_s]
            latest = self._latest_frame
        if not candidates:
            return latest.copy() if latest is not None else None
        if len(candidates) == 1:
            return candidates[0][0].copy()

        best_frame = candidates[-1][0]
        best_score = -1.0
        for frm, _ in candidates:
            fh, fw = frm.shape[:2]
            if roi_norms:
                score_sum = 0.0
                valid_n = 0
                for rx1, ry1, rx2, ry2 in roi_norms[:3]:
                    x1 = max(0, int(rx1 * fw))
                    y1 = max(0, int(ry1 * fh))
                    x2 = min(fw, int(rx2 * fw))
                    y2 = min(fh, int((ry1 + 0.45 * max(0.05, ry2 - ry1)) * fh))
                    if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                        patch = cv2.cvtColor(frm[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                        small = cv2.resize(patch, (96, 96), interpolation=cv2.INTER_AREA)
                        score_sum += float(cv2.Laplacian(small, cv2.CV_64F).var())
                        valid_n += 1
                sc = (score_sum / valid_n) if valid_n > 0 else 0.0
            else:
                small = cv2.resize(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
                sc = float(cv2.Laplacian(small, cv2.CV_64F).var())
            if sc > best_score:
                best_score = sc
                best_frame = frm
        return best_frame.copy()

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
            elif isinstance(parsed_source, int) and sys.platform == "win32":
                # DirectShow prevents Windows Media Foundation (CAP_MSMF) DXGI GPU flicker & hangs on laptops
                cap = cv2.VideoCapture(parsed_source, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(parsed_source)
            else:
                cap = cv2.VideoCapture(parsed_source)

            if not cap.isOpened():
                with self._lock:
                    if self._generation == my_gen:
                        self._connected = False
                        self._reconnect_count += 1
                        self._last_error = f"Unable to open camera source ({self.source[:48]})"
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
            if isinstance(parsed_source, int):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.max_width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.max_height))
                if self.target_capture_fps > 0.0:
                    cap.set(cv2.CAP_PROP_FPS, float(self.target_capture_fps))
            with self._lock:
                if self._generation != my_gen:
                    cap.release()
                    break
                self._connected = True
                self._last_error = ""
                self._reconnect_grace_until = 0.0
            backoff = 1.0
            logger.info(
                "[%s] Connected to video source '%s' (cap=%dx%d)",
                self.name,
                self.source,
                self.max_width,
                self.max_height,
            )

            # Throttle video-file playback to source FPS so .mp4 test loops behave naturally
            file_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 0.0
            file_delay = (1.0 / file_fps) if (is_file and file_fps and file_fps > 1.0) else 0.0

            while self._running and self._generation == my_gen:
                if (not is_file) and (not isinstance(parsed_source, int)) and self.low_latency_drain:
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
                            fitted = self._fit_frame_budget(frame)
                            with self._lock:
                                if self._generation == my_gen:
                                    self._latest_frame = fitted
                                    self._latest_timestamp = time.monotonic()
                                    self._frame_seq += 1
                                    self._frame_burst.append((fitted, self._latest_timestamp))
                            continue
                    with self._lock:
                        if self._generation == my_gen:
                            self._connected = False
                            self._reconnect_count += 1
                            self._last_error = "Stream dropped / frame timeout"
                    logger.warning("[%s] Stream dropped. Reconnecting...", self.name)
                    break

                fitted = self._fit_frame_budget(frame)
                now_m = time.monotonic()
                self._fps_window_frames += 1
                dt_win = now_m - self._fps_window_t0
                if dt_win >= 2.0:
                    self._measured_fps = self._fps_window_frames / dt_win
                    self._fps_window_frames = 0
                    self._fps_window_t0 = now_m

                with self._lock:
                    if self._generation == my_gen:
                        self._latest_frame = fitted
                        self._latest_timestamp = now_m
                        self._frame_seq += 1
                        self._frame_burst.append((fitted, now_m))

                if file_delay > 0:
                    time.sleep(file_delay)
                elif isinstance(parsed_source, int) and self.target_capture_fps > 0.0:
                    # Only pace local USB webcams; NEVER sleep on live TCP RTSP streams (prevents TCP buffer lag!)
                    min_interval = 1.0 / max(1.0, self.target_capture_fps * 1.25)
                    elapsed_since_read = time.monotonic() - now_m
                    if elapsed_since_read < min_interval:
                        time.sleep(min(0.05, min_interval - elapsed_since_read))

            cap.release()
            if self._running and self._generation == my_gen:
                self._sleep_interruptible(backoff, my_gen)
                backoff = min(max_backoff, backoff * 2.0)

    def _sleep_interruptible(self, seconds: float, generation: Optional[int] = None) -> None:
        end = time.monotonic() + seconds
        while self._running and (generation is None or self._generation == generation) and time.monotonic() < end:
            time.sleep(min(0.25, max(0.01, end - time.monotonic())))

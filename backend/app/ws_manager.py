"""WebSocket manager and RAM-only snapshot relay (zero disk writes)."""

import asyncio
import base64
import json
import struct
import time
from datetime import datetime, timezone
from typing import Any, Optional
from fastapi import WebSocket


class ConnectionManager:
    """Manages dashboard and vision-engine WebSocket connections plus RAM-only frame cache."""

    def __init__(self) -> None:
        self.dashboard_clients: set[WebSocket] = set()
        self.vision_clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        # Strict RAM-only JPEG cache per camera_id (never saved to disk)
        self._snapshot_cache: dict[int, tuple[bytes, datetime]] = {}
        self._pending_snapshot_waiters: dict[int, list[asyncio.Future[bytes]]] = {}
        self._pending_autodetect_waiters: dict[str, asyncio.Future[list[dict[str, Any]]]] = {}
        self._pending_snap_waiters: dict[str, asyncio.Future[list[dict[str, Any]]]] = {}
        # On-demand live MJPEG viewer refcounting (zero idle overhead when 0)
        self.active_live_viewers: dict[int, int] = {}
        self.active_overlay_viewers: dict[int, int] = {}
        self._live_raw_frames: dict[int, tuple[bytes, float, int]] = {}
        self._live_overlay_frames: dict[int, tuple[bytes, float, int]] = {}
        self._live_frame_conds: dict[int, asyncio.Condition] = {}
        self._live_frame_seqs: dict[int, int] = {}
        self._live_last_rx_at: dict[int, float] = {}
        self.camera_monitors: dict[int, dict[str, Any]] = {}
        self.latest_hardware: dict[str, Any] = {
            "device_label": "Waiting for Vision Engine...",
            "backend": "offline",
            "fps": 0.0,
            "inference_latency_ms": 0.0,
            "cpu_percent": 0.0,
            "memory_percent": 0.0,
            "gpu_memory_mb": None,
            "gpu_utilization_percent": None,
            "active_cameras": 0,
            "staff_tracks_active": 0,
            "imgsz": 640,
            "threads_capped_to": 1,
            "timestamp": None,
        }

    async def connect_dashboard(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self.dashboard_clients.add(ws)

    async def disconnect_dashboard(self, ws: WebSocket) -> None:
        async with self._lock:
            self.dashboard_clients.discard(ws)

    async def connect_vision(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self.vision_clients.add(ws)
            active_cams = [
                (cid, count, self.active_overlay_viewers.get(cid, 0) > 0)
                for cid, count in self.active_live_viewers.items()
                if count > 0
            ]
        for cid, _, need_overlay in active_cams:
            try:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "set_live_stream",
                            "camera_id": cid,
                            "enabled": True,
                            "overlay": need_overlay,
                            "fps": 15.0,
                        }
                    )
                )
            except Exception:
                pass

    async def disconnect_vision(self, ws: WebSocket) -> None:
        async with self._lock:
            self.vision_clients.discard(ws)

    async def broadcast_dashboard(self, payload: dict[str, Any]) -> None:
        message = json.dumps(payload, default=str)
        async with self._lock:
            clients = list(self.dashboard_clients)
        stale: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_text(message)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                for ws in stale:
                    self.dashboard_clients.discard(ws)

    async def broadcast_vision(self, payload: dict[str, Any]) -> None:
        message = json.dumps(payload, default=str)
        async with self._lock:
            clients = list(self.vision_clients)
        stale: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_text(message)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                for ws in stale:
                    self.vision_clients.discard(ws)

    async def notify_config_updated(self) -> None:
        await self.broadcast_vision({"type": "config_updated"})
        await self.broadcast_dashboard({"type": "config_updated"})

    def update_hardware_telemetry(self, telemetry: dict[str, Any]) -> None:
        self.latest_hardware = telemetry

    def store_snapshot_ram(self, camera_id: int, jpeg_bytes: bytes) -> None:
        """Store camera JPEG frame strictly in RAM and resolve any waiting calibration request."""
        self._snapshot_cache[camera_id] = (jpeg_bytes, datetime.now(timezone.utc))
        waiters = self._pending_snapshot_waiters.pop(camera_id, [])
        for fut in waiters:
            if not fut.done():
                fut.set_result(jpeg_bytes)

    def get_cached_snapshot_ram(self, camera_id: int, max_age_seconds: float = 5.0) -> Optional[bytes]:
        entry = self._snapshot_cache.get(camera_id)
        if not entry:
            return None
        data, ts = entry
        if (datetime.now(timezone.utc) - ts).total_seconds() <= max_age_seconds:
            return data
        return None

    async def request_live_snapshot(self, camera_id: int, timeout: float = 3.0) -> Optional[bytes]:
        """Ask connected vision-engine for an immediate RAM snapshot."""
        if not self.vision_clients:
            return self.get_cached_snapshot_ram(camera_id, max_age_seconds=30.0)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bytes] = loop.create_future()
        self._pending_snapshot_waiters.setdefault(camera_id, []).append(fut)
        await self.broadcast_vision({"type": "snapshot_request", "camera_id": camera_id})
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            waiters = self._pending_snapshot_waiters.get(camera_id, [])
            if fut in waiters:
                waiters.remove(fut)
            return self.get_cached_snapshot_ram(camera_id, max_age_seconds=30.0)

    def handle_vision_snapshot_message(self, camera_id: int, jpeg_b64: str) -> None:
        raw = base64.b64decode(jpeg_b64)
        self.store_snapshot_ram(camera_id, raw)

    async def request_furniture_boxes(
        self, camera_id: int, confidence: float, timeout: float = 5.0
    ) -> Optional[list[dict[str, Any]]]:
        """Ask connected vision-engine to run yolo11n (classes 56 & 60) on its live RAM frame."""
        if not self.vision_clients:
            return None

        import uuid

        request_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[list[dict[str, Any]]] = loop.create_future()
        self._pending_autodetect_waiters[request_id] = fut
        await self.broadcast_vision(
            {
                "type": "auto_detect_request",
                "request_id": request_id,
                "camera_id": camera_id,
                "confidence": confidence,
            }
        )
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending_autodetect_waiters.pop(request_id, None)
            return None

    def handle_vision_furniture_message(
        self, request_id: str, boxes: list[dict[str, Any]]
    ) -> None:
        fut = self._pending_autodetect_waiters.pop(request_id, None)
        if fut and not fut.done():
            fut.set_result(boxes)

    async def request_magic_snap(
        self, camera_id: int, x: float, y: float, mode: str = "group_by_table", timeout: float = 10.0
    ) -> Optional[list[dict[str, Any]]]:
        """Ask connected vision-engine for FastSAM/YOLOE snap candidates at normalized point (x, y)."""
        if not self.vision_clients:
            return None

        import uuid

        request_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[list[dict[str, Any]]] = loop.create_future()
        self._pending_snap_waiters[request_id] = fut
        await self.broadcast_vision(
            {
                "type": "magic_snap_request",
                "request_id": request_id,
                "camera_id": camera_id,
                "x": float(x),
                "y": float(y),
                "mode": mode,
            }
        )
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending_snap_waiters.pop(request_id, None)
            return None

    def handle_vision_magic_snap_message(
        self, request_id: str, candidates: list[dict[str, Any]]
    ) -> None:
        fut = self._pending_snap_waiters.pop(request_id, None)
        if fut and not fut.done():
            fut.set_result(candidates)

    def _live_stream_prefs_payload(self, camera_id: int) -> dict[str, Any]:
        """Build unified `set_live_stream` payload declaring exact overlay + raw viewer needs."""
        total = max(0, int(self.active_live_viewers.get(camera_id, 0)))
        ovr = max(0, int(self.active_overlay_viewers.get(camera_id, 0)))
        need_overlay = ovr > 0
        need_raw = total > ovr
        return {
            "type": "set_live_stream",
            "camera_id": camera_id,
            "enabled": total > 0,
            "overlay": need_overlay,
            "raw": need_raw,
            "fps": 15.0,
        }

    async def register_live_viewer(self, camera_id: int, overlay: bool = False) -> int:
        """Increment viewer count for camera_id and enable Vision Engine stream if > 0."""
        async with self._lock:
            new_count = self.active_live_viewers.get(camera_id, 0) + 1
            self.active_live_viewers[camera_id] = new_count
            if overlay:
                self.active_overlay_viewers[camera_id] = (
                    self.active_overlay_viewers.get(camera_id, 0) + 1
                )
            if camera_id not in self._live_frame_conds:
                self._live_frame_conds[camera_id] = asyncio.Condition()
            payload = self._live_stream_prefs_payload(camera_id)

        await self.broadcast_vision(payload)
        return new_count

    async def unregister_live_viewer(self, camera_id: int, overlay: bool = False) -> int:
        """Decrement viewer count; immediately disable Vision Engine stream when count reaches 0."""
        async with self._lock:
            cur = self.active_live_viewers.get(camera_id, 0)
            new_count = max(0, cur - 1)
            self.active_live_viewers[camera_id] = new_count

            if overlay:
                cur_ov = self.active_overlay_viewers.get(camera_id, 0)
                self.active_overlay_viewers[camera_id] = max(0, cur_ov - 1)
            elif new_count < self.active_overlay_viewers.get(camera_id, 0):
                self.active_overlay_viewers[camera_id] = new_count

            if new_count == 0:
                self._live_raw_frames.pop(camera_id, None)
                self._live_overlay_frames.pop(camera_id, None)
                self._live_last_rx_at.pop(camera_id, None)
            payload = self._live_stream_prefs_payload(camera_id)

        await self.broadcast_vision(payload)
        return new_count

    def _schedule_cond_notify(self, cond: asyncio.Condition) -> None:
        async def _wake() -> None:
            async with cond:
                cond.notify_all()

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_wake())
        except RuntimeError:
            pass

    def handle_live_frame_bytes(
        self, camera_id: int, raw: bytes, overlay: bool = False
    ) -> None:
        """Store incoming raw live JPEG bytes in RAM and notify active MJPEG viewers immediately."""
        if not raw:
            return
        now_ts = time.monotonic()
        seq = self._live_frame_seqs.get(camera_id, 0) + 1
        self._live_frame_seqs[camera_id] = seq
        self._live_last_rx_at[camera_id] = now_ts
        if overlay:
            self._live_overlay_frames[camera_id] = (raw, now_ts, seq)
        else:
            self._live_raw_frames[camera_id] = (raw, now_ts, seq)
        cond = self._live_frame_conds.get(camera_id)
        if cond is not None:
            self._schedule_cond_notify(cond)

    def handle_live_binary_message(self, payload: bytes) -> bool:
        """Parse compact `LVF1` binary live frame packets (12-byte header + JPEG bytes)."""
        if len(payload) <= 12 or payload[:4] != b"LVF1":
            return False
        camera_id, overlay_flag = struct.unpack(">IB", payload[4:9])
        self.handle_live_frame_bytes(
            int(camera_id), payload[12:], overlay=bool(overlay_flag)
        )
        return True

    def handle_live_frame_message(
        self, camera_id: int, jpeg_b64: str, overlay: bool = False
    ) -> None:
        """Store incoming base64 live JPEG frame in RAM and notify all active MJPEG viewers."""
        self.handle_live_frame_bytes(camera_id, base64.b64decode(jpeg_b64), overlay=overlay)

    def get_latest_frame_for_telegram(self, camera_id: int, max_age_seconds: float = 15.0) -> Optional[bytes]:
        """Return freshest in-RAM JPEG (prefer overlay, fallback raw) for Telegram photo alerts (0 disk writes)."""
        now_ts = time.monotonic()
        for store in (self._live_overlay_frames, self._live_raw_frames):
            entry = store.get(camera_id)
            if entry and entry[0] and (now_ts - entry[1]) <= max_age_seconds:
                return entry[0]
        return None

    def get_live_stream_health(self) -> dict[str, Any]:
        """Return viewer counts, latest frame sequences, and frame age for browser stall watchdogs."""
        now_ts = time.monotonic()
        active = {str(cid): cnt for cid, cnt in self.active_live_viewers.items() if cnt > 0}
        seqs = {str(cid): int(self._live_frame_seqs.get(cid, 0)) for cid in self.active_live_viewers if self.active_live_viewers[cid] > 0}
        ages = {
            str(cid): round(max(0.0, now_ts - self._live_last_rx_at[cid]), 2)
            for cid in self.active_live_viewers
            if self.active_live_viewers[cid] > 0 and cid in self._live_last_rx_at
        }
        return {
            "active_live_viewers": active,
            "frame_seqs": seqs,
            "frame_age_seconds": ages,
            "vision_connected": len(self.vision_clients) > 0,
        }

    async def get_next_live_frame(
        self,
        camera_id: int,
        overlay: bool,
        last_ts: float,
        timeout: float = 0.5,
    ) -> tuple[Optional[bytes], float]:
        """Wait atomically for a newer RAM live frame for camera_id, returning (jpeg_bytes, ts)."""
        store = self._live_overlay_frames if overlay else self._live_raw_frames
        alt_store = self._live_raw_frames if overlay else self._live_overlay_frames
        entry = store.get(camera_id)
        if entry and entry[1] > last_ts:
            return entry[0], entry[1]

        cond = self._live_frame_conds.get(camera_id)
        if cond is None:
            cond = asyncio.Condition()
            self._live_frame_conds[camera_id] = cond

        async with cond:
            # Re-check inside lock before waiting so a concurrent frame is never missed
            entry = store.get(camera_id)
            if entry and entry[1] > last_ts:
                return entry[0], entry[1]
            try:
                await asyncio.wait_for(cond.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass

        entry = store.get(camera_id)
        if entry and entry[1] > last_ts:
            return entry[0], entry[1]
        # Cross-stream fallback only if preferred store is absent or stale (>1.5s) while alternate store is active
        if entry is None or (time.monotonic() - entry[1]) > 1.5:
            alt_entry = alt_store.get(camera_id)
            if alt_entry and alt_entry[1] > last_ts:
                return alt_entry[0], alt_entry[1]
        return None, last_ts


    def update_camera_monitor(self, camera_id: int, summary: dict[str, Any]) -> None:
        self.camera_monitors[int(camera_id)] = summary

    def get_camera_monitor(self, camera_id: int) -> Optional[dict[str, Any]]:
        return self.camera_monitors.get(int(camera_id))


ws_manager = ConnectionManager()

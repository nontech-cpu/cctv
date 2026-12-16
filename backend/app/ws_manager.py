"""WebSocket manager and RAM-only snapshot relay (zero disk writes)."""

import asyncio
import base64
import json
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
        self._live_raw_frames: dict[int, tuple[bytes, float]] = {}
        self._live_overlay_frames: dict[int, tuple[bytes, float]] = {}
        self._live_frame_events: dict[int, asyncio.Event] = {}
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

    async def register_live_viewer(self, camera_id: int, overlay: bool = False) -> int:
        """Increment viewer count for camera_id and enable Vision Engine stream if > 0."""
        async with self._lock:
            new_count = self.active_live_viewers.get(camera_id, 0) + 1
            self.active_live_viewers[camera_id] = new_count
            if overlay:
                self.active_overlay_viewers[camera_id] = (
                    self.active_overlay_viewers.get(camera_id, 0) + 1
                )
            need_overlay = self.active_overlay_viewers.get(camera_id, 0) > 0
            if camera_id not in self._live_frame_events:
                self._live_frame_events[camera_id] = asyncio.Event()

        await self.broadcast_vision(
            {
                "type": "set_live_stream",
                "camera_id": camera_id,
                "enabled": True,
                "overlay": need_overlay,
                "fps": 15.0,
            }
        )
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
            need_overlay = self.active_overlay_viewers.get(camera_id, 0) > 0

            if new_count == 0:
                self._live_raw_frames.pop(camera_id, None)
                self._live_overlay_frames.pop(camera_id, None)

        await self.broadcast_vision(
            {
                "type": "set_live_stream",
                "camera_id": camera_id,
                "enabled": new_count > 0,
                "overlay": need_overlay,
                "fps": 15.0,
            }
        )
        return new_count

    def handle_live_frame_message(
        self, camera_id: int, jpeg_b64: str, overlay: bool = False
    ) -> None:
        """Store incoming live JPEG frame in RAM and wake waiting MJPEG streams."""
        raw = base64.b64decode(jpeg_b64)
        now_ts = time.monotonic()
        if overlay:
            self._live_overlay_frames[camera_id] = (raw, now_ts)
        else:
            self._live_raw_frames[camera_id] = (raw, now_ts)
        ev = self._live_frame_events.get(camera_id)
        if ev is not None:
            ev.set()

    async def get_next_live_frame(
        self,
        camera_id: int,
        overlay: bool,
        last_ts: float,
        timeout: float = 0.5,
    ) -> tuple[Optional[bytes], float]:
        """Wait for a newer RAM live frame for camera_id, returning (jpeg_bytes, ts)."""
        store = self._live_overlay_frames if overlay else self._live_raw_frames
        entry = store.get(camera_id)
        if entry and entry[1] > last_ts:
            return entry

        ev = self._live_frame_events.get(camera_id)
        if ev is None:
            ev = asyncio.Event()
            self._live_frame_events[camera_id] = ev
        ev.clear()

        try:
            await asyncio.wait_for(ev.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

        entry = store.get(camera_id)
        if entry and entry[1] > last_ts:
            return entry
        # Fallback: if overlay requested but only raw frame arrived so far, yield raw
        if overlay:
            raw_entry = self._live_raw_frames.get(camera_id)
            if raw_entry and raw_entry[1] > last_ts:
                return raw_entry
        return None, last_ts


ws_manager = ConnectionManager()

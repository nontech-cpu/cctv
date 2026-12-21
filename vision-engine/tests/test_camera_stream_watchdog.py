"""Tests for RTSP stall watchdog & generation-gated reconnect in CameraStream."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import patch

VISION_ROOT = Path(__file__).resolve().parents[1]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from app.camera_stream import CameraStream


def test_force_reconnect_if_stalled_spawns_new_generation():
    stream = CameraStream(camera_id=1, source="rtsp://127.0.0.1:554/stream1", name="Test Cam")
    stream._running = True
    stream._connected = True
    stream._generation = 1
    stream._latest_timestamp = time.monotonic() - 12.0

    # Fresh frame age < stall_seconds should NOT reconnect
    assert stream.force_reconnect_if_stalled(stall_seconds=15.0) is False

    # Stale frame >= stall_seconds MUST bump generation and spawn fresh reader thread
    started_gens = []

    def _fake_reader(gen=None):
        started_gens.append(gen)

    with patch.object(stream, "_reader_loop", side_effect=_fake_reader):
        assert stream.force_reconnect_if_stalled(stall_seconds=8.0) is True
        if stream._thread is not None:
            stream._thread.join(timeout=1.0)

    assert stream._generation == 2
    assert started_gens == [2]
    assert stream._connected is False

    # Cooldown prevents rapid reconnect storm while handshake completes
    stream._latest_timestamp = time.monotonic() - 10.0
    assert stream.force_reconnect_if_stalled(stall_seconds=8.0) is False

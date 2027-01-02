"""Unified Single-Source-of-Truth Track Identity Store & Multi-Camera Gallery Sharing (V2).

Replaces fragmented per-camera identity dictionaries with one atomic, thread-safe
TrackIdentityStore that enforces:
  - 1-Employee-to-1-Track mutual exclusivity
  - 60-second occlusion retention (synchronized with BoT-SORT lost-track buffer)
  - Immediate atomic invalidation when biometric Layer 3/4 unlocks a track
  - Clean manual assignment (`Link name`)
"""

from __future__ import annotations

import threading
from typing import Any, Optional


class TrackIdentityStore:
    """Thread-safe single source of truth for active & briefly-occluded track identities per camera."""

    def __init__(self, occlusion_hold_seconds: float = 60.0) -> None:
        self._lock = threading.Lock()
        self._occlusion_hold_s = max(5.0, float(occlusion_hold_seconds))
        self._identities: dict[int, dict[int, dict[str, Any]]] = {}
        self._seen_ts: dict[int, dict[int, float]] = {}
        self._id_reasons: dict[int, dict[int, str]] = {}
        self._unknown_clusters: dict[int, dict[int, str]] = {}
        self._face_confirmed_tids: dict[int, set[int]] = {}
        self._epochs: dict[int, int] = {}

    def get_epoch(self, camera_id: int) -> int:
        with self._lock:
            return int(self._epochs.get(camera_id, 0))

    def get_identities(self, camera_id: int) -> dict[int, dict[str, Any]]:
        with self._lock:
            return dict(self._identities.get(camera_id) or {})

    def get_id_reasons(self, camera_id: int) -> dict[int, str]:
        with self._lock:
            return dict(self._id_reasons.get(camera_id) or {})

    def get_unknown_clusters(self, camera_id: int) -> dict[int, str]:
        with self._lock:
            return dict(self._unknown_clusters.get(camera_id) or {})

    def get_face_confirmed_tids(self, camera_id: int) -> set[int]:
        with self._lock:
            return set(self._face_confirmed_tids.get(camera_id) or ())

    def drop_camera(self, camera_id: int) -> None:
        with self._lock:
            self._identities.pop(camera_id, None)
            self._seen_ts.pop(camera_id, None)
            self._id_reasons.pop(camera_id, None)
            self._unknown_clusters.pop(camera_id, None)
            self._face_confirmed_tids.pop(camera_id, None)
            self._epochs.pop(camera_id, None)

    def clear_all(self) -> None:
        with self._lock:
            self._identities.clear()
            self._seen_ts.clear()
            self._id_reasons.clear()
            self._unknown_clusters.clear()
            self._face_confirmed_tids.clear()
            self._epochs.clear()

    def apply_face_cycle(
        self,
        camera_id: int,
        new_identities: dict[int, dict[str, Any]],
        cleared_tids: set[int],
        active_now_tids: set[int],
        now: float,
        id_reasons: Optional[dict[int, str]] = None,
        unknown_clusters: Optional[dict[int, str]] = None,
        face_confirmed_tids: Optional[set[int]] = None,
        retired_tids: Optional[set[int]] = None,
        expected_epoch: Optional[int] = None,
    ) -> tuple[dict[int, dict[str, Any]], list[tuple[int, int]]]:
        """Atomically merge async face results, enforce 1-to-1 exclusivity, and retain occluded tracks <= 60s.

        Returns:
            (merged_identities_copy, cleared_pairs) where cleared_pairs is a list of
            (cleared_tid, cleared_employee_id) so callers can purge stale carryover entries atomically.
        """
        cleared_pairs: list[tuple[int, int]] = []
        with self._lock:
            cur_epoch = int(self._epochs.get(camera_id, 0))
            if expected_epoch is not None and int(expected_epoch) != cur_epoch:
                # A manual Link Name happened while this async face job was in flight — ignore stale results!
                return dict(self._identities.get(camera_id) or {}), []

            merged = dict(self._identities.get(camera_id) or {})
            seen = self._seen_ts.setdefault(camera_id, {})

            # 0. Retired departed door tracks are evicted unconditionally across all store maps
            if retired_tids:
                for rtid in retired_tids:
                    rtid_i = int(rtid)
                    removed_r = merged.pop(rtid_i, None)
                    seen.pop(rtid_i, None)
                    if camera_id in self._id_reasons:
                        self._id_reasons[camera_id].pop(rtid_i, None)
                    if camera_id in self._unknown_clusters:
                        self._unknown_clusters[camera_id].pop(rtid_i, None)
                    if camera_id in self._face_confirmed_tids:
                        self._face_confirmed_tids[camera_id].discard(rtid_i)
                    if removed_r and removed_r.get("employee_id") is not None:
                        cleared_pairs.append((rtid_i, int(removed_r["employee_id"])))

            # 1. Explicit biometric unlocks / preemptions are purged immediately
            for ctid in cleared_tids:
                ctid_i = int(ctid)
                if ctid_i not in new_identities:
                    removed = merged.pop(ctid_i, None)
                    seen.pop(ctid_i, None)
                    if removed and removed.get("employee_id") is not None:
                        cleared_pairs.append((ctid_i, int(removed["employee_id"])))

            # 2. Merge fresh identities while enforcing strict 1-Employee-to-1-Track invariant
            for k_id, v_id in new_identities.items():
                k_i = int(k_id)
                if retired_tids and k_i in retired_tids:
                    continue
                new_emp = v_id.get("employee_id")
                if new_emp is not None:
                    for prev_k in [
                        pk
                        for pk, pv in list(merged.items())
                        if pk != k_i and pv.get("employee_id") == new_emp
                    ]:
                        merged.pop(prev_k, None)
                        seen.pop(prev_k, None)
                        cleared_pairs.append((int(prev_k), int(new_emp)))
                merged[k_i] = dict(v_id)
                seen[k_i] = now

            for a_tid in active_now_tids:
                if retired_tids and int(a_tid) in retired_tids:
                    continue
                seen[int(a_tid)] = now

            # 3. Retain temporarily occluded tracks for up to occlusion_hold_seconds (matching BoT-SORT buffer)
            merged = {
                k_m: v_m
                for k_m, v_m in merged.items()
                if (k_m in active_now_tids) or ((now - seen.get(k_m, 0.0)) <= self._occlusion_hold_s)
            }
            for stale_k in [k for k, ts_v in list(seen.items()) if (now - ts_v) > (self._occlusion_hold_s + 5.0)]:
                seen.pop(stale_k, None)

            self._identities[camera_id] = merged
            if id_reasons is not None:
                self._id_reasons[camera_id] = dict(id_reasons)
            if unknown_clusters is not None:
                self._unknown_clusters[camera_id] = dict(unknown_clusters)
            if face_confirmed_tids is not None:
                self._face_confirmed_tids[camera_id] = set(face_confirmed_tids)
            return dict(merged), cleared_pairs

    def manual_assign(
        self,
        camera_id: int,
        track_id: int,
        employee_id: int,
        name: str,
        role: str,
        confidence: float,
        now: float,
    ) -> dict[int, dict[str, Any]]:
        """Atomically bind a manual 'Link name' assignment and clear any duplicate employee claim."""
        with self._lock:
            self._epochs[camera_id] = int(self._epochs.get(camera_id, 0)) + 1
            cur = dict(self._identities.get(camera_id) or {})
            seen = self._seen_ts.setdefault(camera_id, {})
            for pk in [
                k for k, v in list(cur.items()) if k != track_id and v.get("employee_id") == employee_id
            ]:
                cur.pop(pk, None)
                seen.pop(pk, None)
            cur[int(track_id)] = {
                "employee_id": int(employee_id),
                "name": str(name),
                "role": str(role),
                "confidence": float(confidence),
            }
            seen[int(track_id)] = now
            self._identities[camera_id] = cur
            if camera_id in self._id_reasons:
                self._id_reasons[camera_id].pop(int(track_id), None)
            if camera_id in self._unknown_clusters:
                self._unknown_clusters[camera_id].pop(int(track_id), None)
            return dict(cur)

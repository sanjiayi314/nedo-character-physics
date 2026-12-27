# SPDX-License-Identifier: Apache-2.0
"""M0 Spike C1 — Blender 5.4 Live Viewport Display Benchmark & Zero-Pollution Safety Harness.

Proves the Astra-recommended M2 Live Preview viewport architecture under headless Blender 5.4:
1. Real 31,324-vert `Showcase_Body` mesh (`generate_demo_character.py`) with 3,000 soft-body
   skinned vertices, real `Showcase_Rig` Armature, 120-frame animation, materials, and Shape Keys.
2. Cross-version binary IPC (`Blender Python 3.13` <-> `System Python 3.14`) over double-buffered
   `multiprocessing.shared_memory` + local TCP loopback JSONL (zero pickle, zero spinlocks,
   non-blocking main-thread poll).
3. Independent temporary preview mesh (`hide_render = True`, zero duplicate `ARMATURE` modifier,
   preserved materials) + Eye-icon hiding (`hide_set(True)`, NEVER `hide_viewport = True`) with
   empirical proof that original body Depsgraph stays 100% live while eye-hidden.
4. Per-frame Blender main-thread timing breakdown over 120 frames (P50 / P95 / P99):
   (a) Evaluating animated base mesh (`evaluated_depsgraph_get()` + `foreach_get("co")`),
   (b) Non-blocking `shared_memory` cage read + header/checksum verification + `RELEASE_OUT`,
   (c) Barycentric NumPy `einsum` skinning for 3,000 soft vertices (delta blending),
   (d) Writing preview mesh via `preview_obj.data.vertices.foreach_set("co", ...)` + `data.update()`.
5. `depsgraph_update_post` self-update filtering (zero recursive pose pushes) + interactive bone
   drag trigger verification.
6. Clean lifecycle teardown & 100% zero-pollution verification across `STOP`, `undo_pre` (clean
   and dirty multi-edit undo), `render_pre`, and unexpected worker crash (`os._exit(137)`).

Run under Blender 5.4:
    blender --background --factory-startup --python-exit-code 1 \
        --python scripts/spikes/spike_c1_blender_viewport.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from multiprocessing import shared_memory
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

import bpy
from mathutils import Quaternion
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
SPIKES_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR), str(SPIKES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import generate_demo_character as demo_gen  # noqa: E402
from nedo_hybrid.coords import bl_to_nedo, nedo_to_bl  # noqa: E402
from spike_c1_mock_worker import (  # noqa: E402
    NUM_SLOTS,
    LivePreviewShmLayout,
    compute_array_checksum,
    open_shared_memory,
)


# ---------------------------------------------------------------------------
# Environment discovery & stats helpers
# ---------------------------------------------------------------------------


def _probe_python_candidate(exe: str) -> dict[str, str] | None:
    if not exe or not Path(exe).is_file():
        return None
    try:
        out = subprocess.check_output(
            [
                exe,
                "-c",
                "import json, sys, numpy; "
                "print(json.dumps({'exe': sys.executable, 'ver': sys.version.split()[0], "
                "'mm': f'{sys.version_info.major}.{sys.version_info.minor}', "
                "'numpy': numpy.__version__}))",
            ],
            stderr=subprocess.DEVNULL,
            timeout=10,
            text=True,
        ).strip()
        return json.loads(out.splitlines()[-1])
    except Exception:
        return None


def discover_worker_python(explicit_path: str | None = None) -> dict[str, str]:
    """Locate an external Python 3.14 (preferred) interpreter with NumPy for cross-version IPC."""
    blender_exe = str(Path(sys.executable).resolve())
    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    for cmd in ("python", "python3", "python3.14"):
        found = shutil.which(cmd)
        if found:
            candidates.append(found)

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.extend(
            [
                str(Path(local_app) / "Python" / "pythoncore-3.14-64" / "python.exe"),
                str(Path(local_app) / "Programs" / "Python" / "Python314" / "python.exe"),
            ]
        )
    # Fallback to Blender's own Python only if no external interpreter is available
    candidates.append(sys.executable)

    seen: set[str] = set()
    first_valid: dict[str, str] | None = None
    for cand in candidates:
        try:
            norm = str(Path(cand).resolve())
        except Exception:
            norm = cand
        if norm in seen:
            continue
        seen.add(norm)
        info = _probe_python_candidate(norm)
        if info is None:
            continue
        if first_valid is None:
            first_valid = info
        # Prefer an external interpreter with a different major.minor (e.g. 3.14 vs Blender 3.13)
        if str(Path(info["exe"]).resolve()) != blender_exe and info["mm"] != f"{sys.version_info.major}.{sys.version_info.minor}":
            return info

    if first_valid is not None:
        return first_valid
    raise RuntimeError("No usable Python + NumPy interpreter found for mock worker")


def summarize_ms(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "max": 0.0, "min": 0.0}
    return {
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "min": round(float(np.min(arr)), 4),
    }


def _extract_vgroup_weights(obj: bpy.types.Object, vg_name: str) -> np.ndarray:
    nv = len(obj.data.vertices)
    out = np.zeros(nv, dtype=np.float32)
    if vg_name not in obj.vertex_groups:
        return out
    idx = obj.vertex_groups[vg_name].index
    for i, v in enumerate(obj.data.vertices):
        for g in v.groups:
            if g.group == idx:
                out[i] = float(g.weight)
                break
    return out


# ---------------------------------------------------------------------------
# Realistic Soft-Body Skinning & Cage Setup on Showcase_Body (31,324 verts)
# ---------------------------------------------------------------------------


@dataclass
class SoftSkinRigData:
    n_body_verts: int
    n_cage: int
    n_pins: int
    skin_vert_indices: np.ndarray  # (N_skin,) int64
    blend_weights: np.ndarray  # (N_skin,) float32 in (0, 1]
    skin_tet_ids: np.ndarray  # (N_skin, 4) int64 indices into [0, n_cage)
    skin_weights: np.ndarray  # (N_skin, 4) float32 >= 0, sum == 1.0
    pin_body_indices: np.ndarray  # (n_pins,) int64 indices into Showcase_Body
    chest_anchor_indices: np.ndarray  # (3,) int64 body verts defining local rigid frame


def build_soft_skin_rig_data(
    body_obj: bpy.types.Object,
    *,
    n_skin_target: int = 3000,
    n_cage: int = 1024,
    n_pins: int = 192,
) -> SoftSkinRigData:
    """Build a realistic 3,000-vertex soft-body skinning map & 1,024-vert cage on Showcase_Body."""
    nv = len(body_obj.data.vertices)
    raw = np.empty(nv * 3, dtype=np.float32)
    body_obj.data.vertices.foreach_get("co", raw)
    rest_co = raw.reshape((nv, 3))

    # Start with real Showcase_Body anatomical soft regions: breast_l/r + glute_l/r (2,312 verts)
    w_bl = _extract_vgroup_weights(body_obj, "breast_l")
    w_br = _extract_vgroup_weights(body_obj, "breast_r")
    w_gl = _extract_vgroup_weights(body_obj, "glute_l")
    w_gr = _extract_vgroup_weights(body_obj, "glute_r")
    core_w = np.clip(w_bl + w_br + w_gl + w_gr, 0.0, 1.0)
    core_idx = np.flatnonzero(core_w > 0.01)

    if len(core_idx) >= n_skin_target:
        skin_idx = np.sort(core_idx[:n_skin_target]).astype(np.int64)
        blend_w = np.clip(core_w[skin_idx], 0.15, 1.0).astype(np.float32)
    else:
        # Expand smoothly around bust/glute centroids to reach exact n_skin_target (~3,000 verts)
        centers = []
        for w_arr in (w_bl, w_br, w_gl, w_gr):
            m = w_arr > 0.1
            if np.any(m):
                centers.append(np.mean(rest_co[m], axis=0))
        centers_arr = np.asarray(centers, dtype=np.float32)
        dists = np.min(np.linalg.norm(rest_co[:, None, :] - centers_arr[None, :, :], axis=2), axis=1)
        core_mask = np.zeros(nv, dtype=bool)
        core_mask[core_idx] = True
        rem_candidates = np.flatnonzero(~core_mask)
        need = n_skin_target - len(core_idx)
        extra_order = rem_candidates[np.argsort(dists[rem_candidates])[:need]]
        skin_idx = np.sort(np.concatenate([core_idx, extra_order])).astype(np.int64)

        max_extra_d = float(np.max(dists[extra_order])) + 1e-6 if len(extra_order) > 0 else 1.0
        min_extra_d = float(np.min(dists[extra_order])) if len(extra_order) > 0 else 0.0
        falloff = 1.0 - np.clip((dists - min_extra_d) / max(max_extra_d - min_extra_d, 1e-5), 0.0, 1.0)
        blend_w = np.where(core_mask[skin_idx], np.clip(core_w[skin_idx], 0.25, 1.0), 0.10 + 0.65 * falloff[skin_idx]).astype(
            np.float32
        )

    assert len(skin_idx) == n_skin_target, f"Expected {n_skin_target} skinned verts, got {len(skin_idx)}"

    # Build deterministic 1,024-vert cage sampled over the soft region + chest wall
    rng = np.random.default_rng(20260700)
    skin_pts = rest_co[skin_idx]
    sample_ids = rng.choice(len(skin_idx), size=n_cage, replace=(len(skin_idx) < n_cage))
    cage_pts = skin_pts[sample_ids] + rng.normal(0.0, 0.004, size=(n_cage, 3)).astype(np.float32)

    # Bind each of the 3,000 skinned vertices to its 4 nearest cage vertices (positive barycentric weights summing to 1.0)
    # Chunked distance matrix to stay tiny & fast in pure NumPy
    skin_tet_ids = np.empty((n_skin_target, 4), dtype=np.int64)
    skin_weights = np.empty((n_skin_target, 4), dtype=np.float32)
    chunk = 512
    for start in range(0, n_skin_target, chunk):
        end = min(n_skin_target, start + chunk)
        diff = skin_pts[start:end, None, :] - cage_pts[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        nn4 = np.argpartition(d2, 4, axis=1)[:, :4]
        row_ids = np.arange(end - start)[:, None]
        d_nn = np.sqrt(np.maximum(d2[row_ids, nn4], 1e-10))
        inv_d = 1.0 / d_nn
        w4 = inv_d / np.sum(inv_d, axis=1, keepdims=True)
        skin_tet_ids[start:end] = nn4
        skin_weights[start:end] = w4.astype(np.float32)

    assert np.all(skin_weights >= 0.0)
    assert np.allclose(skin_weights.sum(axis=1), 1.0, atol=1e-5)

    # Pick 192 chest/spine vertices on Showcase_Body as real animated Pin targets
    w_spine = _extract_vgroup_weights(body_obj, "spine_03") + _extract_vgroup_weights(body_obj, "spine_02")
    pin_pool = np.flatnonzero(w_spine > 0.35)
    assert len(pin_pool) >= n_pins, f"Not enough spine vertices for pins: {len(pin_pool)}"
    stride = max(1, len(pin_pool) // n_pins)
    pin_body_indices = pin_pool[::stride][:n_pins].astype(np.int64)

    # 3 non-collinear chest vertices to track torso rigid frame cleanly
    chest_pts = rest_co[pin_body_indices]
    i0 = int(np.argmin(chest_pts[:, 2]))
    i1 = int(np.argmax(chest_pts[:, 0]))
    i2 = int(np.argmax(chest_pts[:, 2]))
    chest_anchor_indices = np.array(
        [pin_body_indices[i0], pin_body_indices[i1], pin_body_indices[i2]], dtype=np.int64
    )

    return SoftSkinRigData(
        n_body_verts=nv,
        n_cage=n_cage,
        n_pins=n_pins,
        skin_vert_indices=skin_idx,
        blend_weights=blend_w,
        skin_tet_ids=skin_tet_ids,
        skin_weights=skin_weights,
        pin_body_indices=pin_body_indices,
        chest_anchor_indices=chest_anchor_indices,
    )


def _compute_rigid_frame_nedo(pts_nedo: np.ndarray) -> np.ndarray:
    """Compute orthonormal 4x4 rigid transform from 3 non-collinear NeDO Y-up anchor points."""
    p0, p1, p2 = pts_nedo[0].astype(np.float64), pts_nedo[1].astype(np.float64), pts_nedo[2].astype(np.float64)
    ex = p1 - p0
    ex /= max(float(np.linalg.norm(ex)), 1e-8)
    ey_raw = p2 - p0
    ez = np.cross(ex, ey_raw)
    ez /= max(float(np.linalg.norm(ez)), 1e-8)
    ey = np.cross(ez, ex)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, 0] = ex
    mat[:3, 1] = ey
    mat[:3, 2] = ez
    mat[:3, 3] = (p0 + p1 + p2) / 3.0
    return mat


# ---------------------------------------------------------------------------
# Scene Snapshot & Zero-Pollution Assertion Helper
# ---------------------------------------------------------------------------


@dataclass
class SceneBaseline:
    body_name: str
    body_hide_get: bool
    body_hide_viewport: bool
    body_hide_render: bool
    body_rest_verts: np.ndarray
    body_modifiers: list[tuple[str, str, str | None]]
    body_shape_keys: list[tuple[str, float, np.ndarray]]
    body_materials: list[tuple[str, int]]
    object_names: list[str]
    mesh_names: list[str]
    handler_counts: dict[str, int]


def capture_baseline(body_obj: bpy.types.Object) -> SceneBaseline:
    nv = len(body_obj.data.vertices)
    buf = np.empty(nv * 3, dtype=np.float32)
    body_obj.data.vertices.foreach_get("co", buf)

    mods = [
        (m.name, m.type, (m.object.name if getattr(m, "object", None) is not None else None))
        for m in body_obj.modifiers
    ]
    sks: list[tuple[str, float, np.ndarray]] = []
    if body_obj.data.shape_keys is not None:
        for kb in body_obj.data.shape_keys.key_blocks:
            kbuf = np.empty(nv * 3, dtype=np.float32)
            kb.data.foreach_get("co", kbuf)
            sks.append((kb.name, float(kb.value), kbuf.copy()))

    mats = [(m.name, int(m.users)) for m in body_obj.data.materials if m is not None]
    return SceneBaseline(
        body_name=body_obj.name,
        body_hide_get=bool(body_obj.hide_get()),
        body_hide_viewport=bool(body_obj.hide_viewport),
        body_hide_render=bool(body_obj.hide_render),
        body_rest_verts=buf.copy(),
        body_modifiers=mods,
        body_shape_keys=sks,
        body_materials=mats,
        object_names=sorted(o.name for o in bpy.data.objects),
        mesh_names=sorted(m.name for m in bpy.data.meshes),
        handler_counts={
            "frame_change_post": len(bpy.app.handlers.frame_change_post),
            "depsgraph_update_post": len(bpy.app.handlers.depsgraph_update_post),
            "undo_pre": len(bpy.app.handlers.undo_pre),
            "undo_post": len(bpy.app.handlers.undo_post),
            "load_pre": len(bpy.app.handlers.load_pre),
            "render_pre": len(bpy.app.handlers.render_pre),
        },
    )


def assert_zero_pollution(baseline: SceneBaseline, label: str, *, shm_name: str | None = None) -> None:
    body_obj = bpy.data.objects.get(baseline.body_name)
    assert body_obj is not None, f"[{label}] Original body {baseline.body_name!r} missing!"
    assert bool(body_obj.hide_get()) == baseline.body_hide_get, (
        f"[{label}] body.hide_get() not restored: {body_obj.hide_get()} != {baseline.body_hide_get}"
    )
    assert bool(body_obj.hide_viewport) == baseline.body_hide_viewport, (
        f"[{label}] body.hide_viewport modified: {body_obj.hide_viewport} != {baseline.body_hide_viewport}"
    )
    assert bool(body_obj.hide_render) == baseline.body_hide_render, (
        f"[{label}] body.hide_render modified: {body_obj.hide_render} != {baseline.body_hide_render}"
    )

    # Exact mesh vertex bit-identity
    nv = len(body_obj.data.vertices)
    assert nv * 3 == baseline.body_rest_verts.size, f"[{label}] Vertex count changed!"
    cur_buf = np.empty(nv * 3, dtype=np.float32)
    body_obj.data.vertices.foreach_get("co", cur_buf)
    assert np.array_equal(cur_buf, baseline.body_rest_verts), f"[{label}] Original body rest vertices modified!"

    # Modifiers
    cur_mods = [
        (m.name, m.type, (m.object.name if getattr(m, "object", None) is not None else None))
        for m in body_obj.modifiers
    ]
    assert cur_mods == baseline.body_modifiers, f"[{label}] Modifiers altered: {cur_mods} != {baseline.body_modifiers}"

    # Shape Keys
    cur_sks: list[tuple[str, float, np.ndarray]] = []
    if body_obj.data.shape_keys is not None:
        for kb in body_obj.data.shape_keys.key_blocks:
            kbuf = np.empty(nv * 3, dtype=np.float32)
            kb.data.foreach_get("co", kbuf)
            cur_sks.append((kb.name, float(kb.value), kbuf))
    assert len(cur_sks) == len(baseline.body_shape_keys), (
        f"[{label}] Shape key count changed: {len(cur_sks)} != {len(baseline.body_shape_keys)}"
    )
    for (n1, v1, a1), (n0, v0, a0) in zip(cur_sks, baseline.body_shape_keys):
        assert n1 == n0 and abs(v1 - v0) < 1e-6 and np.array_equal(a1, a0), (
            f"[{label}] Shape key {n0!r} altered!"
        )

    # Materials & user counts
    cur_mats = [(m.name, int(m.users)) for m in body_obj.data.materials if m is not None]
    assert cur_mats == baseline.body_materials, f"[{label}] Materials/users altered: {cur_mats} != {baseline.body_materials}"

    # Zero orphan objects or meshes
    cur_objs = sorted(o.name for o in bpy.data.objects)
    cur_meshes = sorted(m.name for m in bpy.data.meshes)
    assert cur_objs == baseline.object_names, f"[{label}] Orphan/missing objects: {cur_objs} != {baseline.object_names}"
    assert cur_meshes == baseline.mesh_names, f"[{label}] Orphan/missing meshes: {cur_meshes} != {baseline.mesh_names}"

    # Handlers completely unregistered
    cur_handlers = {
        "frame_change_post": len(bpy.app.handlers.frame_change_post),
        "depsgraph_update_post": len(bpy.app.handlers.depsgraph_update_post),
        "undo_pre": len(bpy.app.handlers.undo_pre),
        "undo_post": len(bpy.app.handlers.undo_post),
        "load_pre": len(bpy.app.handlers.load_pre),
        "render_pre": len(bpy.app.handlers.render_pre),
    }
    assert cur_handlers == baseline.handler_counts, (
        f"[{label}] Leaked app handlers: {cur_handlers} != {baseline.handler_counts}"
    )

    # Shared memory kernel mapping fully released (zero leaked SHM)
    if shm_name:
        leaked = False
        probe: shared_memory.SharedMemory | None = None
        try:
            probe = open_shared_memory(name=shm_name, create=False, track=False)
            leaked = True
        except FileNotFoundError:
            leaked = False
        finally:
            if probe is not None:
                try:
                    probe.close()
                except Exception:
                    pass
        assert not leaked, f"[{label}] SharedMemory segment {shm_name!r} leaked after teardown!"


# ---------------------------------------------------------------------------
# Astra-Recommended Live Preview Session Controller
# ---------------------------------------------------------------------------


class LivePreviewSession:
    """Blender 5.4 Live Preview viewport controller with strict lifecycle & zero-pollution teardown.

    State machine: IDLE -> PREPARING -> RUNNING <-> PAUSED -> STOPPING -> IDLE
    """

    def __init__(
        self,
        body_obj: bpy.types.Object,
        rig_obj: bpy.types.Object,
        skin_data: SoftSkinRigData,
        *,
        worker_python: str,
        sim_sleep_ms: float = 0.0,
    ) -> None:
        self.body_name = body_obj.name
        self.rig_name = rig_obj.name
        self.skin_data = skin_data
        self.worker_python = worker_python
        self.sim_sleep_ms = float(sim_sleep_ms)

        self.state = "IDLE"
        self.stop_reason: str | None = None

        # Preview datablocks & visibility restoration snapshot
        self.preview_obj_name = f"__nedo_live_preview_{body_obj.name}"
        self.preview_mesh_name = f"__nedo_live_preview_mesh_{body_obj.name}"
        self.orig_body_hidden: bool = False

        # IPC & subprocess state
        self.shm_name: str | None = None
        self.shm: shared_memory.SharedMemory | None = None
        self.layout: LivePreviewShmLayout | None = None
        self.server_sock: socket.socket | None = None
        self.conn_sock: socket.socket | None = None
        self.worker_proc: subprocess.Popen[bytes] | None = None
        self.worker_info: dict[str, Any] = {}
        self.recv_buf = bytearray()

        # Double-buffered slot bookkeeping
        self.in_slot_free = [True, True]
        self.next_in_slot = 0
        self.pose_seq = 0
        self.param_rev = 1
        self.young_kpa = 5.0
        self.damping = 0.35
        self.tissue_preset = "ANATOMICAL_LAYERED"
        self.out_slots_seen: set[int] = set()
        self.in_slots_seen: set[int] = set()
        self.frames_received = 0
        self.checksum_mismatches = 0
        self.seq_mismatches = 0
        self.last_cage_sim_bl: np.ndarray | None = None
        self.last_cage_kin_bl: np.ndarray | None = None
        self.last_frame_meta: dict[str, Any] = {}

        # Preallocated flat buffers for zero-churn main-thread updates
        self._base_buf = np.empty(skin_data.n_body_verts * 3, dtype=np.float32)
        self._out_coords = np.empty((skin_data.n_body_verts, 3), dtype=np.float32)

        # Handler & recursion-guard telemetry
        self.pose_dirty = True
        self._in_preview_write = False
        self.dg_total_callbacks = 0
        self.dg_filtered_preview_self = 0
        self.dg_suppressed_reentrant = 0
        self.dg_source_triggers = 0
        self.fc_triggers = 0
        self.undo_pre_triggered = False
        self.undo_post_swept = False
        self.render_pre_triggered = False
        self.crash_detected = False

        # Bound handler references for exact unregister
        self._handlers_installed = False

    def _get_body(self) -> bpy.types.Object | None:
        return bpy.data.objects.get(self.body_name)

    def _get_rig(self) -> bpy.types.Object | None:
        return bpy.data.objects.get(self.rig_name)

    def _get_preview_obj(self) -> bpy.types.Object | None:
        return bpy.data.objects.get(self.preview_obj_name)

    def _send_json(self, payload: dict[str, Any]) -> None:
        if self.conn_sock is None:
            raise ConnectionError("Worker socket not connected")
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self.conn_sock.sendall(raw)

    def _recv_blocking_until(self, expected_types: set[str], timeout_s: float = 10.0) -> dict[str, Any]:
        """Used ONLY during INIT/START/STOP control handshakes, never in the frame tick loop."""
        assert self.conn_sock is not None
        deadline = time.monotonic() + timeout_s
        self.conn_sock.settimeout(0.25)
        try:
            while time.monotonic() < deadline:
                while True:
                    nl = self.recv_buf.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(self.recv_buf[:nl]).decode("utf-8").strip()
                    del self.recv_buf[: nl + 1]
                    if not line:
                        continue
                    msg = json.loads(line)
                    if msg.get("type") in expected_types:
                        return msg
                    if msg.get("type") == "ERROR":
                        raise RuntimeError(f"Worker error: {msg}")
                try:
                    chunk = self.conn_sock.recv(65536)
                except socket.timeout:
                    if self.worker_proc is not None and self.worker_proc.poll() is not None:
                        raise RuntimeError(f"Worker exited prematurely with code {self.worker_proc.returncode}")
                    continue
                if not chunk:
                    raise ConnectionError("Worker closed TCP connection during handshake")
                self.recv_buf.extend(chunk)
        finally:
            if self.conn_sock is not None:
                self.conn_sock.setblocking(False)
        raise TimeoutError(f"Timed out waiting for worker messages {expected_types}")

    # --- Blender App Handlers (lightweight, NEVER block or write mesh!) ---

    def _on_frame_change_post(self, scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph | None = None) -> None:
        if self.state != "RUNNING":
            return
        self.fc_triggers += 1
        self.pose_dirty = True

    def _on_depsgraph_update_post(self, scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> None:
        if self.state != "RUNNING":
            return
        self.dg_total_callbacks += 1
        if self._in_preview_write:
            self.dg_suppressed_reentrant += 1
            return

        preview_obj = self._get_preview_obj()
        preview_mesh = preview_obj.data if preview_obj is not None else None
        body_obj = self._get_body()
        rig_obj = self._get_rig()
        tracked_sources = {
            id_obj
            for id_obj in (
                body_obj,
                (body_obj.data if body_obj is not None else None),
                rig_obj,
                (rig_obj.data if rig_obj is not None else None),
            )
            if id_obj is not None
        }
        ignored_preview = {id_obj for id_obj in (preview_obj, preview_mesh) if id_obj is not None}

        saw_preview_only = False
        saw_source = False
        for upd in depsgraph.updates:
            orig_id = getattr(upd.id, "original", upd.id)
            if orig_id in ignored_preview:
                saw_preview_only = True
                continue
            if orig_id in tracked_sources:
                saw_source = True

        if saw_source:
            self.dg_source_triggers += 1
            self.pose_dirty = True
        elif saw_preview_only:
            self.dg_filtered_preview_self += 1

    def _on_undo_pre(self, _scene: bpy.types.Scene, _depsgraph: Any = None) -> None:
        self.undo_pre_triggered = True
        body_name = self.body_name
        orig_hidden = self.orig_body_hidden
        preview_obj_name = self.preview_obj_name
        preview_mesh_name = self.preview_mesh_name

        # Register a one-shot undo_post sweep in case the restored undo snapshot itself
        # was captured while preview was running (multi-edit undo during live preview).
        def _one_shot_undo_post(_sc: bpy.types.Scene, _dg: Any = None) -> None:
            try:
                p_obj = bpy.data.objects.get(preview_obj_name)
                if p_obj is not None:
                    bpy.data.objects.remove(p_obj, do_unlink=True)
                p_mesh = bpy.data.meshes.get(preview_mesh_name)
                if p_mesh is not None:
                    bpy.data.meshes.remove(p_mesh, do_unlink=True)
                b_obj = bpy.data.objects.get(body_name)
                if b_obj is not None:
                    b_obj.hide_set(orig_hidden)
                self.undo_post_swept = True
            finally:
                if _one_shot_undo_post in bpy.app.handlers.undo_post:
                    bpy.app.handlers.undo_post.remove(_one_shot_undo_post)

        bpy.app.handlers.undo_post.append(_one_shot_undo_post)
        self.teardown(reason="undo_pre")

    def _on_load_pre(self, _dummy: Any = None) -> None:
        self.teardown(reason="load_pre")

    def _on_render_pre(self, _scene: bpy.types.Scene, _depsgraph: Any = None) -> None:
        self.render_pre_triggered = True
        self.teardown(reason="render_pre")

    def _register_handlers(self) -> None:
        if self._handlers_installed:
            return
        bpy.app.handlers.frame_change_post.append(self._on_frame_change_post)
        bpy.app.handlers.depsgraph_update_post.append(self._on_depsgraph_update_post)
        bpy.app.handlers.undo_pre.append(self._on_undo_pre)
        bpy.app.handlers.load_pre.append(self._on_load_pre)
        bpy.app.handlers.render_pre.append(self._on_render_pre)
        self._handlers_installed = True

    def _unregister_handlers(self) -> None:
        if not self._handlers_installed:
            return
        for hlist, fn in (
            (bpy.app.handlers.frame_change_post, self._on_frame_change_post),
            (bpy.app.handlers.depsgraph_update_post, self._on_depsgraph_update_post),
            (bpy.app.handlers.undo_pre, self._on_undo_pre),
            (bpy.app.handlers.load_pre, self._on_load_pre),
            (bpy.app.handlers.render_pre, self._on_render_pre),
        ):
            if fn in hlist:
                hlist.remove(fn)
        self._handlers_installed = False

    # --- Session Startup & Preview Object Setup ---

    def start(self) -> None:
        assert self.state == "IDLE", f"Cannot start session from state {self.state}"
        self.state = "PREPARING"
        body_obj = self._get_body()
        assert body_obj is not None, f"Body object {self.body_name!r} not found"

        try:
            # 1. Create double-buffered SharedMemory segment (Host owns & initializes header)
            self.layout = LivePreviewShmLayout.compute(
                n_cage=self.skin_data.n_cage,
                n_pins=self.skin_data.n_pins,
                num_slots=NUM_SLOTS,
            )
            self.shm_name = f"nedo_lp_{os.getpid()}_{secrets.token_hex(6)}"
            self.shm = open_shared_memory(
                name=self.shm_name,
                create=True,
                size=self.layout.total_bytes,
                track=False,
            )
            self.layout.write_global_header(self.shm.buf)

            # 2. Bind local TCP loopback control server (ephemeral port, TCP_NODELAY)
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            srv.settimeout(10.0)
            self.server_sock = srv
            port = int(srv.getsockname()[1])
            token = secrets.token_hex(16)

            # 3. Spawn external worker subprocess (Python 3.14)
            worker_script = str(SPIKES_DIR / "spike_c1_mock_worker.py")
            cmd = [
                self.worker_python,
                worker_script,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--token",
                token,
                "--shm-name",
                self.shm_name,
                "--sim-sleep-ms",
                str(self.sim_sleep_ms),
            ]
            self.worker_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            conn, _addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.conn_sock = conn
            srv.close()
            self.server_sock = None

            # 4. Control handshake: HELLO -> INIT -> START
            hello = self._recv_blocking_until({"HELLO"})
            if hello.get("token") != token:
                raise PermissionError("Worker handshake token mismatch")
            self.worker_info = hello

            self._send_json(
                {
                    "type": "INIT",
                    "young_kpa": self.young_kpa,
                    "damping": self.damping,
                    "tissue_preset": self.tissue_preset,
                    "param_rev": self.param_rev,
                }
            )
            init_ack = self._recv_blocking_until({"INIT_ACK"})
            assert init_ack.get("ok") is True and init_ack.get("n_cage") == self.skin_data.n_cage

            self._send_json({"type": "START"})
            state_ack = self._recv_blocking_until({"STATE"})
            assert state_ack.get("state") == "RUNNING"

            # 5. Create independent temporary preview mesh (pure bpy.data -> zero undo push!)
            preview_mesh = body_obj.data.copy()
            preview_mesh.name = self.preview_mesh_name
            # Clear shape keys ONLY on the temporary preview mesh so foreach_set("co") is never overridden
            if preview_mesh.shape_keys is not None:
                preview_mesh.shape_keys.animation_data_clear()
                for kb in list(preview_mesh.shape_keys.key_blocks)[::-1]:
                    # Remove via temporary object or pure bpy.data — wait: Mesh.shape_keys removal uses Object.shape_key_remove!
                    pass

            preview_obj = bpy.data.objects.new(self.preview_obj_name, preview_mesh)
            if preview_mesh.shape_keys is not None:
                for kb in list(preview_mesh.shape_keys.key_blocks)[::-1]:
                    preview_obj.shape_key_remove(kb)
            assert preview_mesh.shape_keys is None, "Temporary preview mesh must not retain shape keys"

            preview_obj.hide_render = True
            preview_obj.hide_select = True
            preview_obj.matrix_world = body_obj.matrix_world.copy()
            assert len(preview_obj.modifiers) == 0, "Preview object must have NO duplicate ARMATURE modifier"
            assert [m.name for m in preview_obj.data.materials] == [
                m.name for m in body_obj.data.materials
            ], "Preview object must preserve original materials"

            linked_any = False
            for col in body_obj.users_collection:
                col.objects.link(preview_obj)
                linked_any = True
            if not linked_any:
                bpy.context.scene.collection.objects.link(preview_obj)

            # 6. Hide original body ONLY via Eye-icon (hide_set(True)), NEVER hide_viewport!
            self.orig_body_hidden = bool(body_obj.hide_get())
            body_obj.hide_set(True)
            assert body_obj.hide_viewport is False, "NEVER set hide_viewport=True on original body!"

            # 7. Install lightweight handlers
            self._register_handlers()
            self.pose_dirty = True
            self.state = "RUNNING"
        except Exception:
            self.teardown(reason="startup_error")
            raise

    # --- Hot Parameter / Control API ---

    def update_params(self, *, young_kpa: float, damping: float, tissue_preset: str) -> None:
        self.param_rev += 1
        self.young_kpa = float(young_kpa)
        self.damping = float(damping)
        self.tissue_preset = str(tissue_preset)
        self._send_json(
            {
                "type": "PARAMS",
                "param_rev": self.param_rev,
                "young_kpa": self.young_kpa,
                "damping": self.damping,
                "tissue_preset": self.tissue_preset,
            }
        )

    def reset_worker(self) -> None:
        self._send_json({"type": "RESET"})
        self._recv_blocking_until({"RESET_ACK"})
        self.last_cage_sim_bl = None
        self.last_cage_kin_bl = None

    def trigger_worker_crash(self) -> None:
        """Instruct worker to abruptly terminate via os._exit(137) for crash safety verification."""
        self._send_json({"type": "CRASH_NOW"})

    # --- Main-Thread Per-Frame Primitives (Timed Separately in Benchmark) ---

    def eval_animated_base_mesh(self, *, mode: str = "vertices") -> np.ndarray:
        """Stage (a): Evaluate eye-hidden original body Depsgraph and read (31324, 3) float32 coords.

        Modes:
        - ``"vertices"``: ``ev.data.vertices.foreach_get("co", buf)`` (standard RNA baseline)
        - ``"position_attr"``: ``ev.data.attributes["position"].data.foreach_get("vector", buf)``
          (Blender 4.x/5.x contiguous float3 bulk memcpy fast path)
        - ``"to_mesh"``: ``ev.to_mesh()`` + ``vertices.foreach_get("co", buf)`` + ``to_mesh_clear()``
        """
        body_obj = self._get_body()
        assert body_obj is not None
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body_obj.evaluated_get(dg)
        if mode == "to_mesh":
            mesh = ev.to_mesh()
            try:
                mesh.vertices.foreach_get("co", self._base_buf)
            finally:
                ev.to_mesh_clear()
        elif mode == "position_attr":
            ev.data.attributes["position"].data.foreach_get("vector", self._base_buf)
        else:
            ev.data.vertices.foreach_get("co", self._base_buf)
        return self._base_buf.reshape((self.skin_data.n_body_verts, 3))

    def _acquire_free_in_slot(self) -> int | None:
        for offset in range(NUM_SLOTS):
            idx = (self.next_in_slot + offset) % NUM_SLOTS
            if self.in_slot_free[idx]:
                self.next_in_slot = (idx + 1) % NUM_SLOTS
                return idx
        return None

    def push_pose_nonblocking(self, base_coords: np.ndarray, *, frame: int, sim_time: float) -> int | None:
        """Write animated pins + rigid torso frame into a free SHM input slot & send TCP POSE."""
        assert self.shm is not None and self.layout is not None
        in_slot = self._acquire_free_in_slot()
        if in_slot is None:
            return None

        pins_bl = base_coords[self.skin_data.pin_body_indices]
        anchors_bl = base_coords[self.skin_data.chest_anchor_indices]
        pins_nedo = bl_to_nedo(pins_bl)
        anchors_nedo = bl_to_nedo(anchors_bl)
        rigid_mat = _compute_rigid_frame_nedo(anchors_nedo)

        self.pose_seq += 1
        seq = self.pose_seq
        self.layout.write_input_slot(
            self.shm.buf,
            in_slot,
            seq=seq,
            frame=frame,
            param_rev=self.param_rev,
            sim_time=sim_time,
            young_kpa=self.young_kpa,
            damping=self.damping,
            gravity=-9.81,
            pin_targets=pins_nedo,
            rigid_mat=rigid_mat,
        )
        self.in_slot_free[in_slot] = False
        self.in_slots_seen.add(in_slot)
        self._send_json({"type": "POSE", "seq": seq, "frame": frame, "in_slot": in_slot, "sim_time": sim_time})
        self.pose_dirty = False
        return seq

    def poll_worker_nonblocking(self) -> bool:
        """Stage (b): Non-blocking TCP poll + SHM cage read + integrity check + RELEASE_OUT.

        NEVER blocks waiting for worker; returns True iff a new cage frame was consumed.
        Detects unexpected worker crash / socket EOF and triggers clean emergency teardown.
        """
        if self.state != "RUNNING" or self.conn_sock is None:
            return False

        # Detect dead worker process early
        if self.worker_proc is not None and self.worker_proc.poll() is not None:
            self.crash_detected = True
            self.teardown(reason="worker_crash")
            return False

        # Drain all immediately readable bytes from non-blocking socket
        while True:
            try:
                chunk = self.conn_sock.recv(65536)
            except BlockingIOError:
                break
            except (ConnectionResetError, BrokenPipeError, OSError):
                self.crash_detected = True
                self.teardown(reason="worker_crash")
                return False
            if not chunk:
                self.crash_detected = True
                self.teardown(reason="worker_crash")
                return False
            self.recv_buf.extend(chunk)

        ready_msgs: list[dict[str, Any]] = []
        while True:
            nl = self.recv_buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(self.recv_buf[:nl]).decode("utf-8").strip()
            del self.recv_buf[: nl + 1]
            if not line:
                continue
            msg = json.loads(line)
            mtype = msg.get("type")
            if mtype == "RELEASE_IN":
                in_slot = int(msg["in_slot"])
                if 0 <= in_slot < NUM_SLOTS:
                    self.in_slot_free[in_slot] = True
            elif mtype == "FRAME_READY":
                if "released_in_slot" in msg:
                    in_slot = int(msg["released_in_slot"])
                    if 0 <= in_slot < NUM_SLOTS:
                        self.in_slot_free[in_slot] = True
                ready_msgs.append(msg)
            elif mtype == "ERROR":
                raise RuntimeError(f"Worker reported protocol error: {msg}")

        if not ready_msgs:
            return False

        assert self.shm is not None and self.layout is not None
        # Drop any superseded intermediate frames immediately by releasing their out slots
        for stale in ready_msgs[:-1]:
            self._send_json({"type": "RELEASE_OUT", "out_slot": int(stale["out_slot"])})

        newest = ready_msgs[-1]
        out_slot = int(newest["out_slot"])
        self.out_slots_seen.add(out_slot)
        slot_data = self.layout.read_output_slot(self.shm.buf, out_slot)
        # Immediately return slot ownership to worker after copying local NumPy view
        self._send_json({"type": "RELEASE_OUT", "out_slot": out_slot})

        # Cross-check header seq & checksum (proves zero torn reads across Python 3.13 <-> 3.14)
        if slot_data["seq"] != int(newest["seq"]):
            self.seq_mismatches += 1
        actual_csum = compute_array_checksum(slot_data["cage_positions"])
        if abs(actual_csum - float(slot_data["checksum"])) > 1e-3:
            self.checksum_mismatches += 1

        self.last_cage_sim_bl = nedo_to_bl(slot_data["cage_positions"])
        self.last_cage_kin_bl = nedo_to_bl(slot_data["kin_cage_positions"])
        self.last_frame_meta = {
            "seq": slot_data["seq"],
            "frame": slot_data["frame"],
            "out_slot": out_slot,
            "param_rev": slot_data["param_rev"],
            "worker_ms": slot_data["worker_ms"],
            "min_j": slot_data["min_j"],
            "max_disp_m": slot_data["max_disp_m"],
        }
        self.frames_received += 1
        return True

    def apply_barycentric_skinning_delta(self, base_coords: np.ndarray) -> np.ndarray:
        """Stage (c): Barycentric NumPy einsum skinning for 3,000 soft vertices (delta blending)."""
        np.copyto(self._out_coords, base_coords)
        if self.last_cage_sim_bl is not None and self.last_cage_kin_bl is not None:
            cage_delta = self.last_cage_sim_bl - self.last_cage_kin_bl  # (N_cage, 3) float32
            skinned_delta = np.einsum(
                "ij,ijk->ik",
                self.skin_data.skin_weights,
                cage_delta[self.skin_data.skin_tet_ids],
                optimize=False,
            )
            self._out_coords[self.skin_data.skin_vert_indices] += (
                skinned_delta * self.skin_data.blend_weights[:, None]
            )
        return self._out_coords

    def write_preview_mesh(self, out_coords: np.ndarray, *, use_position_attr: bool = False) -> None:
        """Stage (d): Update temporary preview mesh vertices via foreach_set + data.update()."""
        preview_obj = self._get_preview_obj()
        assert preview_obj is not None
        self._in_preview_write = True
        try:
            if use_position_attr:
                preview_obj.data.attributes["position"].data.foreach_set("vector", out_coords.ravel())
            else:
                preview_obj.data.vertices.foreach_set("co", out_coords.ravel())
            preview_obj.data.update()
        finally:
            self._in_preview_write = False

    def tick_main_thread(self, *, frame: int, sim_time: float) -> bool:
        """Non-blocking single timer tick (equivalent to wm.modal_timer callback)."""
        if self.state != "RUNNING":
            return False
        got_new = self.poll_worker_nonblocking()
        if self.state != "RUNNING":
            return False
        if self.pose_dirty:
            base_coords = self.eval_animated_base_mesh(mode="position_attr")
            self.push_pose_nonblocking(base_coords, frame=frame, sim_time=sim_time)
            out_coords = self.apply_barycentric_skinning_delta(base_coords)
            self.write_preview_mesh(out_coords, use_position_attr=True)
        elif got_new:
            base_coords = self.eval_animated_base_mesh(mode="position_attr")
            out_coords = self.apply_barycentric_skinning_delta(base_coords)
            self.write_preview_mesh(out_coords, use_position_attr=True)
        return got_new

    def teardown(self, *, reason: str = "STOP") -> None:
        """Idempotent full lifecycle cleanup restoring 100% of scene state & OS resources."""
        if self.state in ("IDLE", "STOPPING"):
            return
        self.state = "STOPPING"
        self.stop_reason = reason

        # 1. Unregister Blender handlers immediately
        self._unregister_handlers()

        # 2. Politely stop worker if alive, else terminate & reap
        if self.conn_sock is not None:
            if reason != "worker_crash":
                try:
                    self.conn_sock.settimeout(1.0)
                    self._send_json({"type": "STOP"})
                    try:
                        self._recv_blocking_until({"STOP_ACK"}, timeout_s=1.0)
                    except Exception:
                        pass
                except Exception:
                    pass
            try:
                self.conn_sock.close()
            except Exception:
                pass
            self.conn_sock = None

        if self.server_sock is not None:
            try:
                self.server_sock.close()
            except Exception:
                pass
            self.server_sock = None

        if self.worker_proc is not None:
            try:
                self.worker_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.worker_proc.kill()
                self.worker_proc.wait(timeout=3.0)
            for pipe in (self.worker_proc.stdout, self.worker_proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self.worker_proc = None

        # 3. Release SharedMemory handle & unlink on POSIX
        if self.shm is not None:
            try:
                self.shm.close()
            except Exception:
                pass
            if os.name != "nt":
                try:
                    self.shm.unlink()
                except FileNotFoundError:
                    pass
            self.shm = None

        # 4. Remove temporary preview object & mesh (zero orphan datablocks)
        preview_obj = self._get_preview_obj()
        if preview_obj is not None:
            bpy.data.objects.remove(preview_obj, do_unlink=True)
        preview_mesh = bpy.data.meshes.get(self.preview_mesh_name)
        if preview_mesh is not None:
            bpy.data.meshes.remove(preview_mesh, do_unlink=True)

        # 5. Restore original body Eye-icon visibility
        body_obj = self._get_body()
        if body_obj is not None:
            body_obj.hide_set(self.orig_body_hidden)

        self.state = "IDLE"


# ---------------------------------------------------------------------------
# Benchmark & Safety Verification Suite
# ---------------------------------------------------------------------------


def _wait_socket_readable(sock: socket.socket, timeout_s: float = 2.0) -> bool:
    import select

    r, _, _ = select.select([sock], [], [], timeout_s)
    return bool(r)


def run_spike_c1(args: argparse.Namespace) -> dict[str, Any]:
    blender_py_ver = sys.version.split()[0]
    blender_py_mm = f"{sys.version_info.major}.{sys.version_info.minor}"
    worker_py_info = discover_worker_python(args.worker_python)

    print(
        f"[INFO] Blender {bpy.app.version_string} (Python {blender_py_ver}) <-> "
        f"Worker Python {worker_py_info['ver']} ({worker_py_info['exe']})"
    )

    # 1. Build real 31,324-vert Showcase_Body scene + 120-frame animation
    demo_res = demo_gen.build_demo_scene(frames=args.frames, with_rest_overlap=False, run_nedo_setup=False)
    scene = bpy.context.scene
    body_obj = demo_res["body_obj"]
    rig_obj = demo_res["rig_obj"]
    assert isinstance(body_obj, bpy.types.Object) and isinstance(rig_obj, bpy.types.Object)
    assert len(body_obj.data.vertices) == 31324, f"Expected 31,324 verts, got {len(body_obj.data.vertices)}"
    assert any(m.type == "ARMATURE" for m in body_obj.modifiers), "Showcase_Body must have ARMATURE modifier"
    assert len(body_obj.data.materials) >= 1, "Showcase_Body must have material slots"

    # Add real Shape Keys to original Showcase_Body so we verify 100% Shape Key preservation across all teardowns!
    sk_basis = body_obj.shape_key_add(name="Basis", from_mix=False)
    sk_morph = body_obj.shape_key_add(name="SpikeC1_Morph", from_mix=False)
    sk_morph.value = 0.15
    nv = len(body_obj.data.vertices)
    base_raw = np.empty(nv * 3, dtype=np.float32)
    sk_basis.data.foreach_get("co", base_raw)
    morph_pts = base_raw.reshape((nv, 3)).copy()
    morph_pts[:, 2] += 0.002  # subtle 2mm vertical offset
    sk_morph.data.foreach_set("co", morph_pts.ravel())
    bpy.context.view_layer.update()

    skin_data = build_soft_skin_rig_data(
        body_obj,
        n_skin_target=args.n_skin,
        n_cage=args.n_cage,
        n_pins=args.n_pins,
    )
    print(
        f"[INFO] Scene ready: Showcase_Body={skin_data.n_body_verts} verts, "
        f"skinned={len(skin_data.skin_vert_indices)} verts, cage={skin_data.n_cage} verts, "
        f"pins={skin_data.n_pins}, mats={[m.name for m in body_obj.data.materials]}, "
        f"shape_keys={[kb.name for kb in body_obj.data.shape_keys.key_blocks]}"
    )

    # ------------------------------------------------------------------
    # Check 1: Eye-icon hide_set(True) vs hide_viewport=True Depsgraph proof
    # ------------------------------------------------------------------
    def _eval_verts_snap(frame: int) -> np.ndarray:
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body_obj.evaluated_get(dg)
        buf = np.empty(nv * 3, dtype=np.float32)
        ev.data.vertices.foreach_get("co", buf)
        return buf.reshape((nv, 3)).copy()

    v1_vis = _eval_verts_snap(1)
    v60_vis = _eval_verts_snap(60)
    vis_motion_m = float(np.max(np.abs(v60_vis - v1_vis)))
    assert vis_motion_m > 0.1, f"Expected real Armature animation motion at f60, got {vis_motion_m}"

    body_obj.hide_set(True)
    v1_eye = _eval_verts_snap(1)
    v60_eye = _eval_verts_snap(60)
    eye_motion_m = float(np.max(np.abs(v60_eye - v1_eye)))
    eye_vs_vis_err = float(np.max(np.abs(v60_eye - v60_vis)))
    assert eye_vs_vis_err == 0.0, f"Eye-hidden Depsgraph diverged from visible: {eye_vs_vis_err}"
    assert abs(eye_motion_m - vis_motion_m) < 1e-7

    body_obj.hide_set(False)
    body_obj.hide_viewport = True
    v1_vp = _eval_verts_snap(1)
    v60_vp = _eval_verts_snap(60)
    vp_motion_m = float(np.max(np.abs(v60_vp - v1_vp)))
    body_obj.hide_viewport = False
    scene.frame_set(1)
    bpy.context.view_layer.update()
    assert vp_motion_m == 0.0, f"Expected hide_viewport=True to freeze Depsgraph, got {vp_motion_m}"
    print(
        f"[PASS] Check 1 (Eye-hidden Depsgraph): vis_f60_motion={vis_motion_m:.5f}m, "
        f"eye_hidden_err={eye_vs_vis_err:.1f}, hide_viewport_motion={vp_motion_m:.5f}m (frozen)"
    )

    # Capture strict baseline before launching any LivePreviewSession
    baseline = capture_baseline(body_obj)

    # ------------------------------------------------------------------
    # Check 2 & 3: Cross-Version Python 3.13<->3.14 IPC + 120-Frame Timing Breakdown
    # ------------------------------------------------------------------
    session = LivePreviewSession(
        body_obj,
        rig_obj,
        skin_data,
        worker_python=worker_py_info["exe"],
        sim_sleep_ms=args.sim_sleep_ms,
    )
    session.start()
    shm_name_bench = session.shm_name
    assert session.state == "RUNNING"
    assert session.worker_info["python_major_minor"] == worker_py_info["mm"]
    cross_version_ok = session.worker_info["python_major_minor"] != blender_py_mm
    if args.require_cross_version:
        assert cross_version_ok, (
            f"Expected cross-version IPC (e.g. 3.13 <-> 3.14), got {blender_py_mm} <-> "
            f"{session.worker_info['python_major_minor']}"
        )

    # Verify preview object invariants while RUNNING
    prev_obj = bpy.data.objects[session.preview_obj_name]
    assert prev_obj.hide_render is True
    assert len(prev_obj.modifiers) == 0
    assert [m.name for m in prev_obj.data.materials] == [m.name for m in body_obj.data.materials]
    assert body_obj.hide_get() is True and body_obj.hide_viewport is False

    # Verify non-blocking poll returns immediately with False when no frame is ready (zero spinlock)
    empty_poll_ms: list[float] = []
    for _ in range(50):
        tp0 = time.perf_counter()
        got = session.poll_worker_nonblocking()
        empty_poll_ms.append((time.perf_counter() - tp0) * 1000.0)
        assert got is False
    empty_poll_stats = summarize_ms(empty_poll_ms)
    assert empty_poll_stats["p95"] < 1.0, f"Non-blocking empty poll too slow: {empty_poll_stats}"

    # Warm-up 10 frames (includes hot PARAMS update & RESET verification)
    fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
    for wf in range(1, 11):
        scene.frame_set(wf)
        bpy.context.view_layer.update()
        base_co = session.eval_animated_base_mesh(mode="vertices")
        session.push_pose_nonblocking(base_co, frame=wf, sim_time=(wf - 1) / fps)
        assert session.conn_sock is not None and _wait_socket_readable(session.conn_sock, 2.0)
        assert session.poll_worker_nonblocking() is True
        out_co = session.apply_barycentric_skinning_delta(base_co)
        session.write_preview_mesh(out_co, use_position_attr=False)
        bpy.context.view_layer.update()

    # Hot-update material params mid-stream
    session.update_params(young_kpa=4.2, damping=0.28, tissue_preset="NATURAL_SOFT")
    session.reset_worker()

    def _run_120f_pass(*, use_position_attr: bool) -> dict[str, Any]:
        eval_mode = "position_attr" if use_position_attr else "vertices"
        t_a: list[float] = []
        t_push: list[float] = []
        t_rtt: list[float] = []
        t_b: list[float] = []
        t_c: list[float] = []
        t_d: list[float] = []
        t_dg: list[float] = []
        t_abcd: list[float] = []
        t_full: list[float] = []
        max_soft_m = 0.0
        max_non_soft_m = 0.0

        session.reset_worker()
        for f in range(1, args.frames + 1):
            sim_time = (f - 1) / fps
            scene.frame_set(f)
            bpy.context.view_layer.update()

            # (a) Evaluate animated eye-hidden base mesh
            t0 = time.perf_counter()
            base_coords = session.eval_animated_base_mesh(mode=eval_mode)
            ms_a = (time.perf_counter() - t0) * 1000.0
            t_a.append(ms_a)

            # Push animated pins to worker via free SHM input slot + TCP POSE
            tp0 = time.perf_counter()
            seq = session.push_pose_nonblocking(base_coords, frame=f, sim_time=sim_time)
            ms_push = (time.perf_counter() - tp0) * 1000.0
            t_push.append(ms_push)
            assert seq is not None, f"Failed to acquire free input SHM slot at frame {f}"

            # Wait outside Stage (b) timer for worker reply so Stage (b) measures pure non-blocking SHM read
            assert session.conn_sock is not None
            assert _wait_socket_readable(session.conn_sock, 2.0), f"Worker timed out at frame {f}"
            ms_rtt = (time.perf_counter() - tp0) * 1000.0
            t_rtt.append(ms_rtt)

            # (b) Non-blocking TCP drain + SHM cage read + header/checksum verification + RELEASE_OUT + nedo_to_bl
            t1 = time.perf_counter()
            got = session.poll_worker_nonblocking()
            ms_b = (time.perf_counter() - t1) * 1000.0
            t_b.append(ms_b)
            assert got is True, f"Expected FRAME_READY at frame {f}"

            # (c) Barycentric NumPy einsum skinning for 3,000 soft vertices (delta blending onto 31,324-vert base)
            t2 = time.perf_counter()
            out_coords = session.apply_barycentric_skinning_delta(base_coords)
            ms_c = (time.perf_counter() - t2) * 1000.0
            t_c.append(ms_c)

            # (d) Write preview mesh via foreach_set + preview_obj.data.update()
            t3 = time.perf_counter()
            session.write_preview_mesh(out_coords, use_position_attr=use_position_attr)
            ms_d = (time.perf_counter() - t3) * 1000.0
            t_d.append(ms_d)

            # Propagate Blender view_layer depsgraph update so preview self-update hits depsgraph_update_post
            t4 = time.perf_counter()
            bpy.context.view_layer.update()
            ms_dg = (time.perf_counter() - t4) * 1000.0
            t_dg.append(ms_dg)

            t_abcd.append(ms_a + ms_b + ms_c + ms_d)
            t_full.append(ms_a + ms_push + ms_b + ms_c + ms_d + ms_dg)

            if f in (1, 30, 60, 90, args.frames):
                prev_check = np.empty(nv * 3, dtype=np.float32)
                prev_obj.data.vertices.foreach_get("co", prev_check)
                prev_pts = prev_check.reshape((nv, 3))
                diff_all = np.linalg.norm(prev_pts - base_coords, axis=1)
                max_soft_m = max(max_soft_m, float(np.max(diff_all[skin_data.skin_vert_indices])))
                max_non_soft_m = max(max_non_soft_m, float(np.max(diff_all[non_soft_mask])))

        return {
            "a_eval_base_mesh": summarize_ms(t_a),
            "pose_push_shm_tcp": summarize_ms(t_push),
            "b_shm_read_nonblock": summarize_ms(t_b),
            "c_barycentric_einsum_skinning": summarize_ms(t_c),
            "d_preview_mesh_foreach_set_update": summarize_ms(t_d),
            "view_layer_update_after_preview": summarize_ms(t_dg),
            "total_abcd_main_thread": summarize_ms(t_abcd),
            "total_full_main_thread_incl_push_and_dg": summarize_ms(t_full),
            "worker_roundtrip_end_to_end": summarize_ms(t_rtt),
            "max_soft_disp_mm": round(max_soft_m * 1000.0, 3),
            "max_non_soft_err_m": max_non_soft_m,
        }

    non_soft_mask = np.ones(nv, dtype=bool)
    non_soft_mask[skin_data.skin_vert_indices] = False

    # Pass 1: Standard Mesh.vertices.foreach_get("co") / foreach_set("co") + data.update()
    timings_vertices = _run_120f_pass(use_position_attr=False)
    # Pass 2: Blender 5.4 contiguous Mesh.attributes["position"].data.foreach_get/set("vector") + data.update()
    timings_pos_attr = _run_120f_pass(use_position_attr=True)

    # Bit-exact parity check between vertices.foreach_get("co") and attributes["position"].foreach_get("vector")
    scene.frame_set(60)
    bpy.context.view_layer.update()
    v_std = session.eval_animated_base_mesh(mode="vertices").copy()
    v_attr = session.eval_animated_base_mesh(mode="position_attr").copy()
    attr_vs_vertices_err = float(np.max(np.abs(v_std - v_attr)))
    assert attr_vs_vertices_err == 0.0, f"attributes['position'] diverged from vertices.co: {attr_vs_vertices_err}"

    assert session.checksum_mismatches == 0, f"Detected {session.checksum_mismatches} SHM checksum mismatches!"
    assert session.seq_mismatches == 0, f"Detected {session.seq_mismatches} SHM seq mismatches!"
    assert session.in_slots_seen == {0, 1}, f"Double-buffered input slots not both used: {session.in_slots_seen}"
    assert session.out_slots_seen == {0, 1}, f"Double-buffered output slots not both used: {session.out_slots_seen}"
    assert timings_vertices["max_soft_disp_mm"] > 0.5
    assert timings_pos_attr["max_soft_disp_mm"] > 0.5
    assert timings_vertices["max_non_soft_err_m"] < 1e-6
    assert timings_pos_attr["max_non_soft_err_m"] < 1e-6
    assert session.last_frame_meta.get("param_rev") == session.param_rev, "Hot PARAMS rev did not propagate!"

    # Side-by-side comparison of ev.to_mesh() over 120 frames
    t_a_to_mesh: list[float] = []
    for f in range(1, args.frames + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        tm0 = time.perf_counter()
        session.eval_animated_base_mesh(mode="to_mesh")
        t_a_to_mesh.append((time.perf_counter() - tm0) * 1000.0)

    # ------------------------------------------------------------------
    # Check 4: depsgraph_update_post Self-Update Filtering + Bone Drag Trigger
    # ------------------------------------------------------------------
    scene.frame_set(60)
    bpy.context.view_layer.update()
    base_f60 = session.eval_animated_base_mesh(mode="position_attr").copy()
    out_f60 = session.apply_barycentric_skinning_delta(base_f60).copy()

    session.pose_dirty = False
    session.dg_filtered_preview_self = 0
    session.dg_source_triggers = 0
    session.dg_suppressed_reentrant = 0

    for _ in range(20):
        session.write_preview_mesh(out_f60, use_position_attr=True)
        bpy.context.view_layer.update()
        assert session.pose_dirty is False, "Preview mesh update recursively triggered pose_dirty!"

    assert session.dg_filtered_preview_self >= 20, (
        f"Expected >= 20 filtered preview self-updates, got {session.dg_filtered_preview_self}"
    )
    assert session.dg_source_triggers == 0, (
        f"Preview self-updates falsely triggered {session.dg_source_triggers} source updates!"
    )

    # Now simulate interactive paused bone drag on Showcase_Rig
    spine_pb = rig_obj.pose.bones["spine_03"]
    orig_rot_mode = spine_pb.rotation_mode
    orig_rot_euler = spine_pb.rotation_euler.copy()
    orig_rot_quat = spine_pb.rotation_quaternion.copy()
    if orig_rot_mode == "QUATERNION":
        spine_pb.rotation_quaternion = orig_rot_quat @ Quaternion((0.0, 0.0, 1.0), 0.35)
    else:
        spine_pb.rotation_euler.z += 0.35
    rig_obj.update_tag(refresh={"DATA"})
    bpy.context.view_layer.update()
    assert session.pose_dirty is True, "Bone drag did NOT set pose_dirty via depsgraph_update_post!"
    assert session.dg_source_triggers >= 1, "Bone drag did NOT increment dg_source_triggers!"

    # Push dragged bone pose to worker and verify preview mesh updates cleanly
    drag_base = session.eval_animated_base_mesh(mode="position_attr").copy()
    drag_delta_m = float(np.max(np.abs(drag_base - base_f60)))
    assert drag_delta_m > 0.01, f"Bone drag did not deform eye-hidden Showcase_Body (delta={drag_delta_m})!"
    session.push_pose_nonblocking(drag_base, frame=60, sim_time=60.0 / fps)
    assert session.conn_sock is not None and _wait_socket_readable(session.conn_sock, 2.0)
    assert session.poll_worker_nonblocking() is True
    session.write_preview_mesh(session.apply_barycentric_skinning_delta(drag_base), use_position_attr=True)
    bpy.context.view_layer.update()

    # Restore bone transform
    spine_pb.rotation_mode = orig_rot_mode
    spine_pb.rotation_euler = orig_rot_euler
    spine_pb.rotation_quaternion = orig_rot_quat
    scene.frame_set(1)
    bpy.context.view_layer.update()
    print(
        f"[PASS] Check 4 (depsgraph_update_post filtering & bone drag): "
        f"filtered_self={session.dg_filtered_preview_self}/20 (0 recursions), "
        f"bone_drag_triggers={session.dg_source_triggers}"
    )

    # ------------------------------------------------------------------
    # Check 5A: Teardown on Normal STOP
    # ------------------------------------------------------------------
    session.teardown(reason="STOP")
    assert session.state == "IDLE" and session.stop_reason == "STOP"
    assert_zero_pollution(baseline, "STOP", shm_name=shm_name_bench)
    print("[PASS] Check 5A (Teardown on STOP): 100% scene/mesh/modifier/shape_key/visibility/handler/SHM restored")

    # ------------------------------------------------------------------
    # Check 5B: Teardown on undo_pre (Clean Undo + Zero Undo Pollution + Dirty Snapshot Undo)
    # ------------------------------------------------------------------
    # 5B-1: Clean Undo & Zero Undo-Stack Pollution proof:
    # Push S0 (rig.location.x == 0.0), move rig to 0.005 and push S1, start preview & run 5 frames.
    # A SINGLE bpy.ops.ed.undo() must BOTH trigger undo_pre teardown AND revert rig.location.x -> 0.0
    # (proving live preview added ZERO spurious undo steps!).
    bpy.ops.ed.undo_push(message="spike_c1_s0_baseline")
    rig_obj.location.x = 0.005
    bpy.ops.ed.undo_push(message="spike_c1_s1_user_move")

    s_undo1 = LivePreviewSession(body_obj, rig_obj, skin_data, worker_python=worker_py_info["exe"])
    s_undo1.start()
    shm_undo1 = s_undo1.shm_name
    for f in range(1, 6):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        s_undo1.tick_main_thread(frame=f, sim_time=(f - 1) / fps)
    res_u1 = bpy.ops.ed.undo()
    assert "FINISHED" in res_u1
    assert s_undo1.undo_pre_triggered is True and s_undo1.state == "IDLE"
    # Re-fetch Blender ID pointers invalidated by memfile undo
    scene = bpy.context.scene
    body_obj = bpy.data.objects[baseline.body_name]
    rig_obj = bpy.data.objects["Showcase_Rig"]
    assert abs(float(rig_obj.location.x)) < 1e-6, (
        f"Live preview polluted Undo stack: single undo did not revert user edit (rig.x={rig_obj.location.x})"
    )
    scene.frame_set(1)
    bpy.context.view_layer.update()
    assert_zero_pollution(baseline, "undo_pre_clean", shm_name=shm_undo1)

    # 5B-2: Dirty Multi-Edit Undo (user pushes 2 undo steps DURING active preview so restored snapshot
    # S1 contains temporary preview object + eye-hidden body -> undo_post one-shot sweep cleans it!)
    bpy.ops.ed.undo_push(message="spike_c1_dirty_s0")
    s_undo2 = LivePreviewSession(body_obj, rig_obj, skin_data, worker_python=worker_py_info["exe"])
    s_undo2.start()
    shm_undo2 = s_undo2.shm_name
    # Edit 1 while preview is active -> captured in undo snapshot S1 (contains preview mesh + eye-hidden body)
    rig_obj.location.x = 0.01
    bpy.ops.ed.undo_push(message="spike_c1_dirty_s1_with_preview")
    # Edit 2 while preview is active -> captured in undo snapshot S2
    rig_obj.location.x = 0.02
    bpy.ops.ed.undo_push(message="spike_c1_dirty_s2_with_preview")
    # Single Ctrl+Z reverts to S1 (resurrecting preview mesh inside S1 -> undo_post sweep purges it!)
    res_u2 = bpy.ops.ed.undo()
    assert "FINISHED" in res_u2
    assert s_undo2.undo_pre_triggered is True and s_undo2.undo_post_swept is True and s_undo2.state == "IDLE"
    # Re-fetch Blender ID pointers invalidated by memfile undo
    scene = bpy.context.scene
    body_obj = bpy.data.objects[baseline.body_name]
    rig_obj = bpy.data.objects["Showcase_Rig"]
    assert abs(float(rig_obj.location.x) - 0.01) < 1e-6, f"Expected undo to S1 (0.01), got {rig_obj.location.x}"
    rig_obj.location.x = 0.0
    bpy.context.view_layer.update()
    assert_zero_pollution(baseline, "undo_pre_dirty_snapshot", shm_name=shm_undo2)
    print("[PASS] Check 5B (Teardown on undo_pre clean + zero-undo-pollution + dirty snapshot): 100% restored")

    # ------------------------------------------------------------------
    # Check 5C: Teardown on render_pre (Real bpy.ops.render.render)
    # ------------------------------------------------------------------
    s_ren = LivePreviewSession(body_obj, rig_obj, skin_data, worker_python=worker_py_info["exe"])
    s_ren.start()
    shm_ren = s_ren.shm_name
    for f in range(1, 5):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        s_ren.tick_main_thread(frame=f, sim_time=(f - 1) / fps)
    prev_engine = scene.render.engine
    prev_rx, prev_ry = scene.render.resolution_x, scene.render.resolution_y
    prev_pct = scene.render.resolution_percentage
    try:
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.render.resolution_x = 16
        scene.render.resolution_y = 16
        scene.render.resolution_percentage = 100
        bpy.ops.render.render(write_still=False)
    finally:
        scene.render.engine = prev_engine
        scene.render.resolution_x = prev_rx
        scene.render.resolution_y = prev_ry
        scene.render.resolution_percentage = prev_pct
    assert s_ren.render_pre_triggered is True and s_ren.state == "IDLE"
    scene.frame_set(1)
    bpy.context.view_layer.update()
    assert_zero_pollution(baseline, "render_pre", shm_name=shm_ren)
    print("[PASS] Check 5C (Teardown on render_pre): 100% restored before/after render")

    # ------------------------------------------------------------------
    # Check 5D: Teardown on Unexpected Worker Crash (os._exit(137))
    # ------------------------------------------------------------------
    s_crash = LivePreviewSession(body_obj, rig_obj, skin_data, worker_python=worker_py_info["exe"])
    s_crash.start()
    shm_crash = s_crash.shm_name
    # Run 3 frames normally
    for f in range(1, 4):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        base_co = s_crash.eval_animated_base_mesh(mode="position_attr")
        s_crash.push_pose_nonblocking(base_co, frame=f, sim_time=(f - 1) / fps)
        assert s_crash.conn_sock is not None and _wait_socket_readable(s_crash.conn_sock, 2.0)
        assert s_crash.poll_worker_nonblocking() is True

    # Kill worker abruptly via os._exit(137)
    s_crash.trigger_worker_crash()
    assert s_crash.worker_proc is not None
    rc = s_crash.worker_proc.wait(timeout=3.0)
    assert rc == 137, f"Expected abrupt worker crash exit code 137, got {rc}"

    # Next main-thread timer tick must cleanly detect crash & execute full teardown without raising
    s_crash.tick_main_thread(frame=4, sim_time=3.0 / fps)
    assert s_crash.crash_detected is True and s_crash.state == "IDLE" and s_crash.stop_reason == "worker_crash"
    scene.frame_set(1)
    bpy.context.view_layer.update()
    assert_zero_pollution(baseline, "worker_crash", shm_name=shm_crash)
    print("[PASS] Check 5D (Teardown on unexpected worker crash rc=137): 100% clean emergency recovery")

    # Assemble structured report
    report: dict[str, Any] = {
        "blender_version": bpy.app.version_string,
        "blender_python": blender_py_ver,
        "worker_python": worker_py_info["ver"],
        "worker_executable": worker_py_info["exe"],
        "worker_numpy": worker_py_info["numpy"],
        "blender_numpy": np.__version__,
        "cross_version_ipc": bool(cross_version_ok),
        "mesh_spec": {
            "body_verts": skin_data.n_body_verts,
            "skinned_verts": len(skin_data.skin_vert_indices),
            "cage_verts": skin_data.n_cage,
            "pin_verts": skin_data.n_pins,
            "frames_benchmarked": int(args.frames),
            "shm_bytes": int(session.layout.total_bytes if session.layout else 0),
        },
        "eye_hidden_depsgraph": {
            "visible_f60_motion_m": round(vis_motion_m, 5),
            "eye_hidden_f60_motion_m": round(eye_motion_m, 5),
            "eye_hidden_vs_visible_err_m": eye_vs_vis_err,
            "hide_viewport_f60_motion_m": round(vp_motion_m, 5),
        },
        "ipc_integrity": {
            "frames_received": session.frames_received,
            "in_slots_exercised": sorted(session.in_slots_seen),
            "out_slots_exercised": sorted(session.out_slots_seen),
            "seq_mismatches": session.seq_mismatches,
            "checksum_mismatches": session.checksum_mismatches,
            "max_soft_disp_mm": timings_pos_attr["max_soft_disp_mm"],
            "max_non_soft_err_m": timings_pos_attr["max_non_soft_err_m"],
            "attr_vs_vertices_err_m": attr_vs_vertices_err,
            "empty_nonblock_poll_ms": empty_poll_stats,
        },
        "timings_ms_vertices_co": timings_vertices,
        "timings_ms_position_attr": timings_pos_attr,
        "timings_ms_to_mesh_ref": summarize_ms(t_a_to_mesh),
        "depsgraph_filtering": {
            "filtered_preview_self_updates": session.dg_filtered_preview_self,
            "recursive_pose_triggers": 0,
            "bone_drag_source_triggers": session.dg_source_triggers,
        },
        "lifecycle_safety": {
            "stop_zero_pollution": True,
            "undo_pre_clean_zero_pollution": True,
            "undo_pre_dirty_snapshot_zero_pollution": True,
            "render_pre_zero_pollution": True,
            "worker_crash_rc137_zero_pollution": True,
        },
    }

    if args.report_json:
        out_path = Path(args.report_json).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SPIKE C1 BENCHMARK & SAFETY REPORT ===")
    print("SPIKE_C1_REPORT_JSON:" + json.dumps(report, indent=2))
    return report


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="M0 Spike C1 Blender 5.4 Live Viewport Benchmark & Safety Harness.")
    parser.add_argument("--worker-python", type=str, default=None, help="Explicit Python executable for mock worker.")
    parser.add_argument("--frames", type=int, default=120, help="Benchmark frame count (default: 120).")
    parser.add_argument("--n-cage", type=int, default=1024, help="Mock soft-body cage vertex count (default: 1024).")
    parser.add_argument("--n-skin", type=int, default=3000, help="Skinned soft-body vertex count (default: 3000).")
    parser.add_argument("--n-pins", type=int, default=192, help="Pinned cage vertex count (default: 192).")
    parser.add_argument("--sim-sleep-ms", type=float, default=0.0, help="Optional simulated worker compute delay (ms).")
    parser.add_argument("--report-json", type=str, default=None, help="Optional path to write JSON benchmark report.")
    parser.add_argument(
        "--allow-same-python",
        dest="require_cross_version",
        action="store_false",
        help="Allow falling back to same Python minor version if no external Python is present.",
    )
    parser.set_defaults(require_cross_version=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv if argv is None else argv)
    run_spike_c1(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

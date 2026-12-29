# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for depsgraph geometry dirty filtering and M5 O(1) structure fast-path."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest

from test_live_preview_auto_stop_guard import stubbed_blender_nedo


# ---------------------------------------------------------------------------
# Helpers: Realistic Fake Blender Mesh & LivePreviewSession Harness
# ---------------------------------------------------------------------------


class _FakeCollection:
    """Minimal bpy_prop_collection supporting len(), foreach_get(), foreach_set()."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self._arrays = {k: np.asarray(v) for k, v in arrays.items()}
        first = next(iter(self._arrays.values()))
        self._len = int(first.shape[0])

    def __len__(self) -> int:
        return self._len

    def foreach_get(self, attr: str, out) -> None:
        src = self._arrays[attr].ravel()
        out[:] = src

    def foreach_set(self, attr: str, data) -> None:
        arr = self._arrays[attr]
        arr[...] = np.asarray(data, dtype=arr.dtype).reshape(arr.shape)


def _oct_encode_normals(normals: np.ndarray) -> np.ndarray:
    """Deterministic invertible octahedral int16 encoding matching Blender's INT16_2D concept."""
    n = np.asarray(normals, dtype=np.float64)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(norms, 1e-12)
    l1 = np.sum(np.abs(n), axis=1, keepdims=True)
    p = n[:, :2] / np.maximum(l1, 1e-12)
    neg = n[:, 2] < 0.0
    if np.any(neg):
        px = p[neg, 0].copy()
        py = p[neg, 1].copy()
        p[neg, 0] = (1.0 - np.abs(py)) * np.where(px >= 0.0, 1.0, -1.0)
        p[neg, 1] = (1.0 - np.abs(px)) * np.where(py >= 0.0, 1.0, -1.0)
    return np.clip(np.rint(p * 32767.0), -32767, 32767).astype(np.int16)


def _oct_decode_normals(enc: np.ndarray) -> np.ndarray:
    """Inverse of _oct_encode_normals."""
    p = np.asarray(enc, dtype=np.float64) / 32767.0
    z = 1.0 - np.abs(p[:, 0]) - np.abs(p[:, 1])
    x = p[:, 0].copy()
    y = p[:, 1].copy()
    neg = z < 0.0
    if np.any(neg):
        ox = x[neg].copy()
        oy = y[neg].copy()
        x[neg] = (1.0 - np.abs(oy)) * np.where(ox >= 0.0, 1.0, -1.0)
        y[neg] = (1.0 - np.abs(ox)) * np.where(oy >= 0.0, 1.0, -1.0)
    v = np.stack([x, y, z], axis=1)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return v.astype(np.float32)


class _FakeMaterial:
    def __init__(self, ptr: int):
        self._ptr = ptr

    def as_pointer(self) -> int:
        return self._ptr


class _FakeMesh:
    """Pure-NumPy Blender Mesh stub supporting _mesh_connectivity_hash, _structure, and PreviewNormalAdapter."""

    _next_ptr = 10000

    def __init__(
        self,
        *,
        name: str = "FakeMesh",
        verts: np.ndarray,
        edges: np.ndarray,
        loop_verts: np.ndarray,
        loop_edges: np.ndarray,
        poly_starts: np.ndarray,
        poly_totals: np.ndarray,
        poly_smooth: np.ndarray | None = None,
        edge_sharp: np.ndarray | None = None,
        edge_seam: np.ndarray | None = None,
        poly_mat_idx: np.ndarray | None = None,
        uv_layers: list[tuple[str, np.ndarray]] | None = None,
        materials: list[_FakeMaterial] | None = None,
        normals: np.ndarray | None = None,
        users: int = 1,
        ptr: int | None = None,
    ):
        _FakeMesh._next_ptr += 1
        self._ptr = ptr if ptr is not None else _FakeMesh._next_ptr
        self.name = name
        self.users = users
        self.is_editable = True
        self.has_custom_normals = True
        self.use_fake_user = False
        self._props: dict[str, object] = {}

        nv = len(verts)
        ne = len(edges)
        nl = len(loop_verts)
        nf = len(poly_starts)

        self._verts = np.asarray(verts, dtype=np.float32).copy()
        self._edges = np.asarray(edges, dtype=np.int32).copy()
        self._loop_verts = np.asarray(loop_verts, dtype=np.int32).copy()
        self._loop_edges = np.asarray(loop_edges, dtype=np.int32).copy()
        self._poly_starts = np.asarray(poly_starts, dtype=np.int32).copy()
        self._poly_totals = np.asarray(poly_totals, dtype=np.int32).copy()
        self._poly_smooth = (
            np.ones(nf, dtype=np.bool_)
            if poly_smooth is None
            else np.asarray(poly_smooth, dtype=np.bool_).copy()
        )
        self._edge_sharp = (
            np.zeros(ne, dtype=np.bool_)
            if edge_sharp is None
            else np.asarray(edge_sharp, dtype=np.bool_).copy()
        )
        self._edge_seam = (
            np.zeros(ne, dtype=np.bool_)
            if edge_seam is None
            else np.asarray(edge_seam, dtype=np.bool_).copy()
        )
        self._poly_mat_idx = (
            np.zeros(nf, dtype=np.int32)
            if poly_mat_idx is None
            else np.asarray(poly_mat_idx, dtype=np.int32).copy()
        )

        if normals is None:
            normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (nl, 1))
        self._encoded = _oct_encode_normals(normals)
        self._corner_normals = _oct_decode_normals(self._encoded)

        self.vertices = _FakeCollection({"co": self._verts})
        self.edges = _FakeCollection(
            {
                "vertices": self._edges,
                "use_edge_sharp": self._edge_sharp,
                "use_seam": self._edge_seam,
            }
        )
        self.loops = _FakeCollection(
            {
                "vertex_index": self._loop_verts,
                "edge_index": self._loop_edges,
            }
        )
        self.polygons = _FakeCollection(
            {
                "loop_start": self._poly_starts,
                "loop_total": self._poly_totals,
                "use_smooth": self._poly_smooth,
                "material_index": self._poly_mat_idx,
            }
        )
        self.corner_normals = _FakeCollection({"vector": self._corner_normals})

        if uv_layers is None:
            uv_layers = [("UVMap", np.zeros((nl, 2), dtype=np.float32))]
        self.uv_layers = [
            SimpleNamespace(name=n, uv=_FakeCollection({"vector": np.asarray(v, dtype=np.float32).copy()}))
            for n, v in uv_layers
        ]
        self.materials = list(materials) if materials is not None else [_FakeMaterial(9001)]
        self.attributes = {
            "custom_normal": SimpleNamespace(
                domain="CORNER",
                data_type="INT16_2D",
                data=_FakeCollection({"value": self._encoded}),
            )
        }
        self._setter_hook = None

    def as_pointer(self) -> int:
        return self._ptr

    def __getitem__(self, key: str):
        return self._props[key]

    def __setitem__(self, key: str, value) -> None:
        self._props[key] = value

    def __delitem__(self, key: str) -> None:
        del self._props[key]

    def __contains__(self, key: str) -> bool:
        return key in self._props

    def keys(self):
        return self._props.keys()

    def get(self, key: str, default=None):
        return self._props.get(key, default)

    def update(self) -> None:
        self._corner_normals[...] = _oct_decode_normals(self._encoded)

    def normals_split_custom_set(self, normals_list) -> None:
        arr = np.asarray(normals_list, dtype=np.float32)
        self._encoded[...] = _oct_encode_normals(arr)
        self._corner_normals[...] = _oct_decode_normals(self._encoded)
        if self._setter_hook is not None:
            self._setter_hook(self)

    def copy(self) -> _FakeMesh:
        uv_copy = []
        for layer in self.uv_layers:
            buf = np.empty((len(self.loops), 2), dtype=np.float32)
            layer.uv.foreach_get("vector", buf.ravel())
            uv_copy.append((layer.name, buf))
        dup = _FakeMesh(
            name=f"{self.name}.copy",
            verts=self._verts,
            edges=self._edges,
            loop_verts=self._loop_verts,
            loop_edges=self._loop_edges,
            poly_starts=self._poly_starts,
            poly_totals=self._poly_totals,
            poly_smooth=self._poly_smooth,
            edge_sharp=self._edge_sharp,
            edge_seam=self._edge_seam,
            poly_mat_idx=self._poly_mat_idx,
            uv_layers=uv_copy,
            materials=list(self.materials),
            normals=self._corner_normals,
            users=0,
        )
        dup._encoded[...] = self._encoded
        dup._corner_normals[...] = self._corner_normals
        dup._props = dict(self._props)
        return dup


def _build_grid_mesh(nx: int = 4, ny: int = 4, *, name: str = "Grid") -> _FakeMesh:
    """Build a clean quad grid mesh with smooth vertex fans and consistent edge/loop topology."""
    xs = np.linspace(-1.0, 1.0, nx, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, ny, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys, indexing="ij")
    verts = np.stack([xv.ravel(), yv.ravel(), np.zeros(nx * ny, dtype=np.float32)], axis=1)

    edge_map: dict[tuple[int, int], int] = {}
    edges_list: list[tuple[int, int]] = []

    def _edge_id(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        eid = edge_map.get(key)
        if eid is None:
            eid = len(edges_list)
            edge_map[key] = eid
            edges_list.append(key)
        return eid

    loop_verts: list[int] = []
    loop_edges: list[int] = []
    poly_starts: list[int] = []
    poly_totals: list[int] = []

    for i in range(nx - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v11 = (i + 1) * ny + (j + 1)
            v01 = i * ny + (j + 1)
            quad = (v00, v10, v11, v01)
            poly_starts.append(len(loop_verts))
            poly_totals.append(4)
            for k in range(4):
                u = quad[k]
                w = quad[(k + 1) % 4]
                loop_verts.append(u)
                loop_edges.append(_edge_id(u, w))

    # Add 2 loose edges so M16-B same-count loose-edge rewiring can be tested cleanly.
    edges_list.append((0, ny - 1))
    edges_list.append(((nx - 1) * ny, nx * ny - 1))

    return _FakeMesh(
        name=name,
        verts=verts,
        edges=np.asarray(edges_list, dtype=np.int32),
        loop_verts=np.asarray(loop_verts, dtype=np.int32),
        loop_edges=np.asarray(loop_edges, dtype=np.int32),
        poly_starts=np.asarray(poly_starts, dtype=np.int32),
        poly_totals=np.asarray(poly_totals, dtype=np.int32),
    )


class _FakeObject:
    _next_ptr = 50000

    def __init__(self, name: str, data, obj_type: str = "MESH", mode: str = "OBJECT"):
        _FakeObject._next_ptr += 1
        self._ptr = _FakeObject._next_ptr
        self.name = name
        self.data = data
        self.type = obj_type
        self.mode = mode
        self._props: dict[str, object] = {}

    def as_pointer(self) -> int:
        return self._ptr

    def get(self, key: str, default=None):
        return self._props.get(key, default)

    def __getitem__(self, key: str):
        return self._props[key]

    def __setitem__(self, key: str, value) -> None:
        self._props[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self._props


def _build_live_session_harness(stubbed_blender_nedo, monkeypatch):
    """Build a LivePreviewSession wired with body, preview, collider, armature, and 2 soft cages."""
    lp = stubbed_blender_nedo.live_preview
    session = lp.LivePreviewSession()
    session.state = lp.STATE_RUNNING
    session._session_token = "tok_test_123"

    body_mesh = _build_grid_mesh(3, 3, name="BodyMesh")
    preview_mesh = body_mesh.copy()
    preview_mesh.users = 1
    preview_mesh.name = "PreviewMesh"
    collider_mesh = _build_grid_mesh(3, 3, name="ColliderMesh")
    cage0_mesh = _build_grid_mesh(3, 3, name="Cage0Mesh")
    cage1_mesh = _build_grid_mesh(3, 3, name="Cage1Mesh")

    arm_data = _FakeObject("RigData", None, obj_type="ARMATURE_DATA")
    arm_obj = _FakeObject("Rig", arm_data, obj_type="ARMATURE")
    body_obj = _FakeObject("Body", body_mesh)
    preview_obj = _FakeObject("Preview", preview_mesh)
    collider_obj = _FakeObject("Collider", collider_mesh)
    cage0_obj = _FakeObject("Cage0", cage0_mesh)
    cage1_obj = _FakeObject("Cage1", cage1_mesh)

    preview_obj[lp.PREVIEW_OWNER_PROP] = session._session_token
    preview_obj[lp.PREVIEW_KIND_PROP] = "object"
    preview_mesh[lp.PREVIEW_OWNER_PROP] = session._session_token
    preview_mesh[lp.PREVIEW_KIND_PROP] = "mesh"

    soft_items = [
        SimpleNamespace(cage_obj=cage0_obj, target_body_obj=body_obj, name="Cage0", enabled=True),
        SimpleNamespace(cage_obj=cage1_obj, target_body_obj=body_obj, name="Cage1", enabled=True),
    ]
    settings = SimpleNamespace(
        body_object=body_obj,
        proxy_collider=collider_obj,
        soft_items=soft_items,
    )
    scene = SimpleNamespace(
        name="Scene",
        nedo_settings=settings,
        as_pointer=lambda: 80001,
    )

    session._scene_ptr = scene.as_pointer()
    session._configured_body_ptr = body_obj.as_pointer()
    session._configured_proxy_ptr = collider_obj.as_pointer()
    session._soft_items_count = len(soft_items)
    session._soft_items_signature = session._snapshot_soft_items_signature(settings)

    session._body_obj_ptr = body_obj.as_pointer()
    session._body_mesh_ptr = body_mesh.as_pointer()
    session._body_topo_fp = lp._mesh_topology_fingerprint(body_mesh)
    session._body_conn_hash = lp._mesh_connectivity_hash(body_mesh)
    session.n_body_verts = len(body_mesh.vertices)

    session._preview_obj_ptr = preview_obj.as_pointer()
    session._preview_mesh_ptr = preview_mesh.as_pointer()
    session._preview_conn_hash = lp._mesh_connectivity_hash(preview_mesh)

    session._collider_obj_ptr = collider_obj.as_pointer()
    session._collider_mesh_ptr = collider_mesh.as_pointer()
    session._collider_topo_fp = lp._mesh_topology_fingerprint(collider_mesh)
    session._collider_conn_hash = lp._mesh_connectivity_hash(collider_mesh)

    session._arm_obj_ptr = arm_obj.as_pointer()
    session._arm_data_ptr = arm_data.as_pointer()

    session._cage_bindings = [
        (
            0,
            cage0_obj.name,
            cage0_obj.as_pointer(),
            cage0_mesh.as_pointer(),
            lp._mesh_topology_fingerprint(cage0_mesh),
            lp._mesh_connectivity_hash(cage0_mesh),
        ),
        (
            1,
            cage1_obj.name,
            cage1_obj.as_pointer(),
            cage1_mesh.as_pointer(),
            lp._mesh_topology_fingerprint(cage1_mesh),
            lp._mesh_connectivity_hash(cage1_mesh),
        ),
    ]
    session._check_tracked_mode_transitions([body_obj, preview_obj, collider_obj, cage0_obj, cage1_obj])

    objs_by_ptr = {
        o.as_pointer(): o for o in (body_obj, preview_obj, collider_obj, cage0_obj, cage1_obj, arm_obj)
    }
    monkeypatch.setattr(session, "_get_scene", lambda: scene)
    monkeypatch.setattr(session, "_get_body", lambda: body_obj)
    monkeypatch.setattr(session, "_get_preview_obj", lambda: preview_obj)
    monkeypatch.setattr(session, "_get_collider", lambda: collider_obj)
    monkeypatch.setattr(session, "_get_arm", lambda: arm_obj)
    monkeypatch.setattr(lp, "_find_body_armature", lambda _b: arm_obj)
    monkeypatch.setattr(lp, "_find_object_by_ptr_or_name", lambda ptr, _name: objs_by_ptr.get(ptr))

    stop_calls: list[tuple[str, str]] = []

    def _fake_stop(reason: str = "", error_message: str = "", **_kw):
        stop_calls.append((reason, error_message))
        session.stop_reason = reason
        session.state = lp.STATE_IDLE
        return {"ok": True, "reason": reason}

    monkeypatch.setattr(session, "stop", _fake_stop)

    hash_calls: list[str] = []
    orig_hash = lp._mesh_connectivity_hash

    def _spy_hash(mesh):
        hash_calls.append(getattr(mesh, "name", str(mesh.as_pointer())))
        return orig_hash(mesh)

    monkeypatch.setattr(lp, "_mesh_connectivity_hash", _spy_hash)

    ctx = SimpleNamespace(scene=scene)
    return SimpleNamespace(
        lp=lp,
        session=session,
        scene=scene,
        ctx=ctx,
        arm_obj=arm_obj,
        arm_data=arm_data,
        body_obj=body_obj,
        preview_obj=preview_obj,
        collider_obj=collider_obj,
        cage0_obj=cage0_obj,
        cage1_obj=cage1_obj,
        hash_calls=hash_calls,
        stop_calls=stop_calls,
    )


# ---------------------------------------------------------------------------
# 1. Depsgraph Geometry Dirty Filtering & Targeted Connectivity Checks
# ---------------------------------------------------------------------------


def test_pose_and_preview_self_updates_skip_connectivity_hash(stubbed_blender_nedo, monkeypatch):
    h = _build_live_session_harness(stubbed_blender_nedo, monkeypatch)
    s = h.session

    # 1a. Pure armature pose update -> sets pose_dirty, 0 connectivity hashes
    s.pose_dirty = False
    dg_pose = SimpleNamespace(
        updates=[
            SimpleNamespace(id=h.arm_obj, is_updated_geometry=False),
            SimpleNamespace(id=h.arm_data, is_updated_geometry=False),
        ]
    )
    s._on_depsgraph_update_post(h.scene, dg_pose)
    assert s.pose_dirty is True
    assert s.dg_source_triggers == 1
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == []

    # 1b. Real Blender playback pattern: armature update + Armature-deformed mesh objects
    #     reporting is_updated_geometry=True on the Object IDs (base Mesh datablocks untouched).
    dg_playback = SimpleNamespace(
        updates=[
            SimpleNamespace(id=h.body_obj, is_updated_geometry=True),
            SimpleNamespace(id=h.collider_obj, is_updated_geometry=True),
            SimpleNamespace(id=h.cage0_obj, is_updated_geometry=True),
            SimpleNamespace(id=h.arm_obj, is_updated_geometry=True),
        ]
    )
    s._on_depsgraph_update_post(h.scene, dg_playback)
    assert s.dg_source_triggers == 2
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == []

    # 1c. Preview self-update after Live Preview wrote coordinates -> filtered, 0 connectivity hashes
    s.pose_dirty = False
    s._preview_self_write_pending = True
    dg_preview_self = SimpleNamespace(
        updates=[SimpleNamespace(id=h.preview_obj.data, is_updated_geometry=True)]
    )
    s._on_depsgraph_update_post(h.scene, dg_preview_self)
    assert s.pose_dirty is False
    assert s.dg_filtered_preview_self == 1
    assert s._preview_self_write_pending is False
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == []

    # 1d. Transform-only update on body/collider/cage -> 0 connectivity hashes
    dg_xform = SimpleNamespace(
        updates=[
            SimpleNamespace(id=h.body_obj, is_updated_geometry=False),
            SimpleNamespace(id=h.collider_obj, is_updated_geometry=False),
            SimpleNamespace(id=h.cage1_obj, is_updated_geometry=False),
        ]
    )
    s._on_depsgraph_update_post(h.scene, dg_xform)
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == []


def test_real_geometry_update_checks_only_dirty_mesh_and_catches_m16b_rewire(stubbed_blender_nedo, monkeypatch):
    h = _build_live_session_harness(stubbed_blender_nedo, monkeypatch)
    s = h.session

    # Geometry update on cage1.data only -> hashes ONLY Cage1Mesh, then clears dirty set
    dg_cage1 = SimpleNamespace(
        updates=[SimpleNamespace(id=h.cage1_obj.data, is_updated_geometry=True)]
    )
    s._on_depsgraph_update_post(h.scene, dg_cage1)
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == ["Cage1Mesh"]

    # Next steady-state tick without new geometry updates -> 0 hashes
    h.hash_calls.clear()
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == []

    # External geometry edit on preview mesh (without _preview_self_write_pending) -> hashes ONLY PreviewMesh
    dg_preview_ext = SimpleNamespace(
        updates=[SimpleNamespace(id=h.preview_obj.data, is_updated_geometry=True)]
    )
    s._on_depsgraph_update_post(h.scene, dg_preview_ext)
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == ["PreviewMesh"]

    # M16-B same-count loose-edge rewiring on body_obj.data -> caught immediately!
    h.hash_calls.clear()
    # Swap endpoints of the 2 loose edges (counts nv, ne, np, nl remain identical!)
    e_arr = h.body_obj.data._edges
    a0, a1 = int(e_arr[-2, 0]), int(e_arr[-2, 1])
    b0, b1 = int(e_arr[-1, 0]), int(e_arr[-1, 1])
    e_arr[-2] = [a0, b0]
    e_arr[-1] = [a1, b1]
    assert h.lp._mesh_topology_fingerprint(h.body_obj.data) == s._body_topo_fp

    dg_body_geom = SimpleNamespace(
        updates=[SimpleNamespace(id=h.body_obj.data, is_updated_geometry=True)]
    )
    s._on_depsgraph_update_post(h.scene, dg_body_geom)
    assert s._validate_live_integrity(h.ctx) is None
    assert h.hash_calls == ["BodyMesh"]
    assert h.stop_calls and h.stop_calls[-1][0] == "topology_changed"


def test_missing_is_updated_geometry_attr_degrades_conservatively(stubbed_blender_nedo, monkeypatch):
    h = _build_live_session_harness(stubbed_blender_nedo, monkeypatch)
    s = h.session

    # Stub update object without is_updated_geometry attribute
    dg_stub = SimpleNamespace(updates=[SimpleNamespace(id=h.collider_obj)])
    s._on_depsgraph_update_post(h.scene, dg_stub)
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == ["ColliderMesh"]


def test_edit_mode_transitions_and_reset_force_full_connectivity_check(stubbed_blender_nedo, monkeypatch):
    h = _build_live_session_harness(stubbed_blender_nedo, monkeypatch)
    s = h.session

    # Enter EDIT mode on body -> forces full connectivity check across all 5 meshes
    h.body_obj.mode = "EDIT"
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == ["BodyMesh", "PreviewMesh", "ColliderMesh", "Cage0Mesh", "Cage1Mesh"]

    # Exit EDIT mode back to OBJECT -> forces full connectivity check once more
    h.hash_calls.clear()
    h.body_obj.mode = "OBJECT"
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == ["BodyMesh", "PreviewMesh", "ColliderMesh", "Cage0Mesh", "Cage1Mesh"]

    # Subsequent steady-state frame in OBJECT mode -> 0 connectivity hashes
    h.hash_calls.clear()
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == []

    # reset() path sets _topology_check_needed=True -> forces full connectivity check
    s._topology_check_needed = True
    assert s._validate_live_integrity(h.ctx) == (h.body_obj, h.preview_obj)
    assert h.hash_calls == ["BodyMesh", "PreviewMesh", "ColliderMesh", "Cage0Mesh", "Cage1Mesh"]


# ---------------------------------------------------------------------------
# 2. M5 PreviewNormalAdapter O(1) Fast-Path & One-Time Setter Verification
# ---------------------------------------------------------------------------


def test_m5_apply_display_probes_structure_once_then_zero_full_hashes(stubbed_blender_nedo, monkeypatch):
    _ = stubbed_blender_nedo
    pna = importlib.import_module("blender_nedo.preview_normal_adapter")
    mesh = _build_grid_mesh(4, 4, name="M5Preview")
    # Interior vertices of 4x4 grid: (1,1), (1,2), (2,1), (2,2) -> indices 5, 6, 9, 10
    target_verts = [5, 6, 9, 10]
    target_mask = np.zeros(len(mesh.vertices), dtype=bool)
    target_mask[target_verts] = True

    struct_calls: list[str] = []
    orig_structure = pna._structure

    def _spy_structure(m):
        struct_calls.append(m.name)
        return orig_structure(m)

    monkeypatch.setattr(pna, "_structure", _spy_structure)

    # Cold path __init__: 2 full _structure calls (mesh + scratch copy)
    adapter = pna.PreviewNormalAdapter(
        mesh,
        target_mask,
        ownership_check=lambda m: m is mesh,
        enabled=True,
    )
    assert len(struct_calls) == 2
    assert adapter._setter_structure_verified is False

    # Frame 1 (first non-rest deformation): exactly 1 full _structure call (scratch setter probe)
    struct_calls.clear()
    base_coords = mesh._verts.copy()
    for frame_idx in range(1, 6):
        # Smooth bulge on interior target vertices -> non-restIdentity deformation
        deformed = base_coords.copy()
        deformed[target_verts, 2] = 0.05 * frame_idx
        mesh.vertices.foreach_set("co", deformed.ravel())
        mesh.update()

        before_non_target = mesh._encoded[~adapter.target].copy()
        report = adapter.apply_display(
            mesh,
            display_revision=frame_idx,
            accepted_solver_seq=frame_idx,
            scene_gen_id=1,
        )
        assert report["applied"] is True, f"Frame {frame_idx} failed: {report}"
        assert report["nonTargetRawEncodingExact"] is True
        assert report["positionsAndStructureExact"] is True
        assert np.array_equal(mesh._encoded[~adapter.target], before_non_target)

        if frame_idx == 1:
            assert struct_calls == ["NeDO M5 normal scratch"], (
                f"Expected exactly 1 full _structure probe on first setter call, got {struct_calls}"
            )
            assert adapter._setter_structure_verified is True
            struct_calls.clear()
        else:
            assert struct_calls == [], (
                f"Steady-state frame {frame_idx} must not call full _structure(), got {struct_calls}"
            )

    # Cold path restore_baseline: retains full _structure checks (pre + post)
    struct_calls.clear()
    assert adapter.restore_baseline(mesh) is True
    assert len(struct_calls) == 2
    assert np.array_equal(mesh._encoded, adapter.base_encoded)


def test_m5_first_setter_structure_tamper_caught_and_rolled_back(stubbed_blender_nedo, monkeypatch):
    _ = stubbed_blender_nedo
    pna = importlib.import_module("blender_nedo.preview_normal_adapter")
    mesh = _build_grid_mesh(4, 4, name="M5Preview")
    target_verts = [5, 6, 9, 10]
    target_mask = np.zeros(len(mesh.vertices), dtype=bool)
    target_mask[target_verts] = True

    adapter = pna.PreviewNormalAdapter(
        mesh,
        target_mask,
        ownership_check=lambda m: m is mesh,
        enabled=True,
    )

    # Inject a Blender setter bug that mutates edge sharp flags on scratch
    def _corrupt_sharp(scratch_mesh):
        scratch_mesh._edge_sharp[0] = not scratch_mesh._edge_sharp[0]

    adapter.scratch._setter_hook = _corrupt_sharp

    deformed = mesh._verts.copy()
    deformed[target_verts, 2] = 0.1
    mesh.vertices.foreach_set("co", deformed.ravel())
    mesh.update()

    before_enc = mesh._encoded.copy()
    report = adapter.apply_display(mesh, display_revision=1, accepted_solver_seq=1, scene_gen_id=1)
    assert report["applied"] is False
    assert report["exactRollback"] is True
    assert "modified structural data" in report["error"]
    assert adapter._setter_structure_verified is False
    assert np.array_equal(mesh._encoded, before_enc)


def test_m5_fast_path_meta_guard_catches_uv_material_and_attr_tamper(stubbed_blender_nedo):
    _ = stubbed_blender_nedo
    pna = importlib.import_module("blender_nedo.preview_normal_adapter")
    mesh = _build_grid_mesh(4, 4, name="M5Preview")
    target_verts = [5, 6, 9, 10]
    target_mask = np.zeros(len(mesh.vertices), dtype=bool)
    target_mask[target_verts] = True

    adapter = pna.PreviewNormalAdapter(
        mesh,
        target_mask,
        ownership_check=lambda m: m is mesh,
        enabled=True,
    )

    # First valid frame caches _setter_structure_verified = True
    deformed = mesh._verts.copy()
    deformed[target_verts, 2] = 0.08
    mesh.vertices.foreach_set("co", deformed.ravel())
    mesh.update()
    r1 = adapter.apply_display(mesh, display_revision=1, accepted_solver_seq=1, scene_gen_id=1)
    assert r1["applied"] is True and adapter._setter_structure_verified is True

    # Tamper UV layer name -> caught by O(1) _structure_meta before any write
    mesh.uv_layers[0].name = "UVMap_Renamed"
    with pytest.raises(ValueError, match="topology/material/UV/seams changed"):
        adapter.apply_display(mesh, display_revision=2, accepted_solver_seq=2, scene_gen_id=1)
    mesh.uv_layers[0].name = "UVMap"

    # Tamper material pointer -> caught by O(1) _structure_meta
    orig_mat = mesh.materials[0]
    mesh.materials[0] = _FakeMaterial(99999)
    with pytest.raises(ValueError, match="topology/material/UV/seams changed"):
        adapter.apply_display(mesh, display_revision=3, accepted_solver_seq=3, scene_gen_id=1)
    mesh.materials[0] = orig_mat

    # Tamper scratch material pointer -> caught inside try block with exact rollback
    adapter.scratch.materials[0] = _FakeMaterial(88888)
    before_enc = mesh._encoded.copy()
    r4 = adapter.apply_display(mesh, display_revision=4, accepted_solver_seq=4, scene_gen_id=1)
    assert r4["applied"] is False
    assert r4["exactRollback"] is True
    assert "scratch identity or structure changed" in r4["error"]
    assert np.array_equal(mesh._encoded, before_enc)

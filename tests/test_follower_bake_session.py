# SPDX-License-Identifier: Apache-2.0
"""Regression tests for FollowerBakeSession, shared body BVH cache, and bind_refs single-BVH."""
from __future__ import annotations

import importlib
import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_PKG_DIR = Path(__file__).resolve().parents[1] / "blender_nedo"


def _load_blender_nedo_submodules():
    """Import blender_nedo submodules cleanly even in pure-Python CI without bpy."""
    if "blender_nedo" not in sys.modules:
        try:
            import bpy  # noqa: F401
        except ModuleNotFoundError:
            pkg = types.ModuleType("blender_nedo")
            pkg.__path__ = [str(_PKG_DIR)]
            pkg.__package__ = "blender_nedo"
            sys.modules["blender_nedo"] = pkg
    return (
        importlib.import_module("blender_nedo.cloth_proxy"),
        importlib.import_module("blender_nedo.cloth_proxy_effects"),
        importlib.import_module("blender_nedo.garment_transfer"),
        importlib.import_module("blender_nedo.soft_tie_transport"),
        importlib.import_module("blender_nedo.ring_centerline"),
    )


(
    cloth_proxy,
    cloth_proxy_effects,
    garment_transfer,
    soft_tie_transport,
    ring_centerline,
) = _load_blender_nedo_submodules()
write_pc2 = garment_transfer.write_pc2
_bary = ring_centerline._bary


def _read_pc2_header(filepath):
    import struct
    raw = Path(filepath).read_bytes()
    magic, version, num_points, start_frame, sample_rate, num_samples = struct.unpack("<12siiffi", raw[:32])
    assert magic == b"POINTCACHE2\x00"
    return {
        "file_version": version,
        "num_points": num_points,
        "start_frame": start_frame,
        "sample_rate": sample_rate,
        "num_samples": num_samples,
    }


def read_pc2(filepath):
    hdr = _read_pc2_header(filepath)
    raw = Path(filepath).read_bytes()[32:]
    frames = np.frombuffer(raw, dtype="<f4").reshape(hdr["num_samples"], hdr["num_points"], 3).copy()
    return hdr, frames


# ---------------------------------------------------------------------------
# Minimal deterministic fake Blender + BVHTree harness (no bpy binary needed)
# ---------------------------------------------------------------------------


class _ArrayProp:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def __len__(self):
        return len(self._arr)

    def foreach_get(self, _attr, out):
        out[:] = self._arr.ravel()


class _TrackedFacesArray(np.ndarray):
    """np.ndarray subclass that counts `.tolist()` invocations."""

    tolist_calls = 0

    def __new__(cls, input_array):
        obj = np.asarray(input_array, dtype=np.int32).view(cls)
        return obj

    def tolist(self):
        type(self).tolist_calls += 1
        return super().tolist()


class _FakeModifier:
    def __init__(self, name, mtype, *, show_viewport=True, show_render=True, **extra):
        self.name = name
        self.type = mtype
        self._show_viewport = show_viewport
        self._show_render = show_render
        self.viewport_toggles = 0
        self.render_toggles = 0
        for k, v in extra.items():
            setattr(self, k, v)

    @property
    def show_viewport(self):
        return self._show_viewport

    @show_viewport.setter
    def show_viewport(self, value):
        value = bool(value)
        if value != self._show_viewport:
            self.viewport_toggles += 1
        self._show_viewport = value

    @property
    def show_render(self):
        return self._show_render

    @show_render.setter
    def show_render(self, value):
        value = bool(value)
        if value != self._show_render:
            self.render_toggles += 1
        self._show_render = value

    def as_pointer(self):
        return id(self)


class _FakeModifiers:
    def __init__(self, items=()):
        self._items = list(items)

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, name):
        for m in self._items:
            if m.name == name:
                return m
        raise KeyError(name)

    def get(self, name, default=None):
        for m in self._items:
            if m.name == name:
                return m
        return default

    def new(self, name, mtype):
        m = _FakeModifier(name, mtype)
        self._items.append(m)
        return m

    def remove(self, mod):
        self._items.remove(mod)


class _FakeEdge:
    def __init__(self, v0, v1):
        self.vertices = (int(v0), int(v1))
        self.use_seam = False
        self.use_edge_sharp = False


class _FakePoly:
    def __init__(self, verts, loop_start=0):
        self.vertices = tuple(int(v) for v in verts)
        self.loop_start = int(loop_start)
        self.material_index = 0


class _FakeLoopTri:
    def __init__(self, verts, poly_idx=0):
        self.vertices = tuple(int(v) for v in verts)
        self.polygon_index = int(poly_idx)
        self.loops = (0, 1, 2)


class _FakeLoops(_ArrayProp):
    pass


class _FakePolys:
    def __init__(self, polys):
        self._polys = polys
        self._starts = np.array([p.loop_start for p in polys], dtype=np.int32)

    def __len__(self):
        return len(self._polys)

    def __iter__(self):
        return iter(self._polys)

    def __getitem__(self, idx):
        return self._polys[idx]

    def foreach_get(self, attr, out):
        assert attr == "loop_start"
        out[:] = self._starts


class _FakeEdges:
    def __init__(self, edges):
        self._arr = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        self._objs = [_FakeEdge(a, b) for a, b in self._arr]

    def __len__(self):
        return len(self._arr)

    def __iter__(self):
        return iter(self._objs)

    def __getitem__(self, idx):
        return self._objs[idx]

    def foreach_get(self, attr, out):
        assert attr == "vertices"
        out[:] = self._arr.ravel()


class _FakeLoopTris:
    def __init__(self, tris, poly_indices=None):
        self._arr = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        if poly_indices is None:
            poly_indices = np.zeros(len(self._arr), dtype=np.int32)
        self._objs = [_FakeLoopTri(t, p) for t, p in zip(self._arr, poly_indices)]

    def __len__(self):
        return len(self._arr)

    def __iter__(self):
        return iter(self._objs)

    def foreach_get(self, attr, out):
        assert attr == "vertices"
        out[:] = self._arr.ravel()


class _FakeMesh:
    def __init__(self, verts, tris, edges=None, polys=None, *, ring_ids=None):
        self._verts = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
        self.vertices = _ArrayProp(self._verts)
        self._tris = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
        if edges is None:
            edge_set = set()
            for a, b, c in self._tris:
                for u, v in ((a, b), (b, c), (c, a)):
                    edge_set.add((min(int(u), int(v)), max(int(u), int(v))))
            edges = sorted(edge_set)
        self.edges = _FakeEdges(edges)
        if polys is None:
            polys = [_FakePoly(t, 3 * i) for i, t in enumerate(self._tris)]
            loop_verts = self._tris.ravel()
            poly_indices = np.arange(len(self._tris), dtype=np.int32)
        else:
            loop_verts = []
            poly_list = []
            for p in polys:
                poly_list.append(_FakePoly(p, len(loop_verts)))
                loop_verts.extend(p)
            polys = poly_list
            loop_verts = np.asarray(loop_verts, dtype=np.int32)
            poly_indices = np.zeros(len(self._tris), dtype=np.int32)
        self.polygons = _FakePolys(polys)
        self.loops = _FakeLoops(np.asarray(loop_verts, dtype=np.int32))
        self.loop_triangles = _FakeLoopTris(self._tris, poly_indices)
        self.shape_keys = None
        self.uv_layers = types.SimpleNamespace(active=None)
        self.attributes = {}
        if ring_ids is not None:
            self.attributes["nedo_ring_id"] = types.SimpleNamespace(
                domain="POINT",
                data_type="INT",
                data=_ArrayProp(np.asarray(ring_ids, dtype=np.int32)),
            )

    def calc_loop_triangles(self):
        pass


class _FakeObject:
    def __init__(self, name, mesh, *, modifiers=(), eval_fn=None, matrix_world=None):
        self.name = name
        self.type = "MESH"
        self.data = mesh
        self.modifiers = _FakeModifiers(modifiers)
        self.matrix_world = np.eye(4, dtype=float) if matrix_world is None else np.asarray(matrix_world, dtype=float)
        self._eval_fn = eval_fn
        self.vertex_groups = {}

    def evaluated_get(self, dg):
        # If an enabled MESH_CACHE with a filepath exists on this object (non-body), play it back!
        for m in self.modifiers:
            if m.type == "MESH_CACHE" and m.show_viewport and getattr(m, "filepath", None) and not m.name.startswith("NeDO_SoftBody"):
                return self._eval_pc2_modifier(m, dg)
        if self._eval_fn is not None:
            verts, mat = self._eval_fn(self, dg)
            ev_mesh = _FakeMesh(verts, self.data._tris)
            ev_mesh.loops = self.data.loops
            ev_mesh.polygons = self.data.polygons
            return types.SimpleNamespace(data=ev_mesh, matrix_world=mat)
        return types.SimpleNamespace(data=self.data, matrix_world=self.matrix_world)

    def _eval_pc2_modifier(self, mod, dg):
        hdr, frames = read_pc2(mod.filepath)
        t = dg.time
        # Blender FRAME mode: sample_index = t * frame_scale - frame_start
        idx_f = t * float(mod.frame_scale) - float(mod.frame_start)
        idx_f = max(0.0, min(float(len(frames) - 1), idx_f))
        i0 = int(np.floor(idx_f))
        i1 = min(len(frames) - 1, i0 + 1)
        alpha = idx_f - i0
        if alpha == 0.0:
            co = frames[i0].astype(np.float32)
        else:
            co = ((1.0 - alpha) * frames[i0].astype(np.float64) + alpha * frames[i1].astype(np.float64)).astype(np.float64)
        ev_mesh = types.SimpleNamespace(
            vertices=_ArrayProp(co.astype(np.float32)),
            loops=self.data.loops,
            polygons=self.data.polygons,
        )
        return types.SimpleNamespace(data=ev_mesh, matrix_world=self.matrix_world)


class _FakeScene:
    def __init__(self, frame_start=1, frame_end=5):
        self.frame_start = frame_start
        self.frame_end = frame_end
        self.frame_current = frame_start
        self.frame_subframe = 0.0
        self.unit_settings = types.SimpleNamespace(scale_length=1.0)

    def frame_set(self, frame, subframe=0.0):
        self.frame_current = int(frame)
        self.frame_subframe = float(subframe)


class _FakeViewLayer:
    def __init__(self):
        self.update_calls = 0

    def update(self):
        self.update_calls += 1


class _FakeContext:
    def __init__(self, scene):
        self.scene = scene
        self.view_layer = _FakeViewLayer()

    def evaluated_depsgraph_get(self):
        return types.SimpleNamespace(time=float(self.scene.frame_current) + float(self.scene.frame_subframe))


class _FakeBVHTree:
    """Pure-NumPy exact triangle BVH stand-in that records construction counts."""

    build_count = 0
    body_build_count = 0
    body_poly_count = None

    def __init__(self, verts, polys):
        self.verts = np.asarray(verts, dtype=float)
        self.polys = np.asarray(polys, dtype=np.int32)
        self.tris = self.verts[self.polys]
        n = np.cross(self.tris[:, 1] - self.tris[:, 0], self.tris[:, 2] - self.tris[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        self.normals = n / np.maximum(ln, 1.0e-30)

    @classmethod
    def FromPolygons(cls, verts, polys, all_triangles=True):
        cls.build_count += 1
        if cls.body_poly_count is not None and len(polys) == cls.body_poly_count:
            cls.body_build_count += 1
        return cls(verts, polys)

    def find_nearest(self, point):
        p = np.asarray(point, dtype=float)
        if not len(self.tris):
            return (None, None, None, None)
        # Exact closest point on each triangle using _bary.
        pts_rep = np.broadcast_to(p, (len(self.tris), 3))
        w = _bary(self.tris, pts_rep)
        closest = np.einsum("ni,nij->nj", w, self.tris)
        d2 = np.sum((closest - p) ** 2, axis=1)
        idx = int(np.argmin(d2))
        return (tuple(closest[idx]), tuple(self.normals[idx]), idx, float(np.sqrt(d2[idx])))

    def overlap(self, other):
        # Fast AABB broadphase check (disjoint meshes return [] immediately).
        a_min, a_max = self.verts.min(axis=0), self.verts.max(axis=0)
        b_min, b_max = other.verts.min(axis=0), other.verts.max(axis=0)
        if np.any(a_max < b_min) or np.any(b_max < a_min):
            return []
        t0_min = self.tris.min(axis=1)
        t0_max = self.tris.max(axis=1)
        t1_min = other.tris.min(axis=1)
        t1_max = other.tris.max(axis=1)
        pairs = []
        for i in range(len(self.tris)):
            hit = np.all(t0_max[i] >= t1_min, axis=1) & np.all(t1_max >= t0_min[i], axis=1)
            for j in np.flatnonzero(hit):
                pairs.append((i, int(j)))
        return pairs


# ---------------------------------------------------------------------------
# Geometry builders for synthetic body, high sheet, ring tubes, and tie tubes
# ---------------------------------------------------------------------------


def _make_plane_mesh(x0, x1, y0, y1, z, nx=4, ny=4):
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack((gx.ravel(), gy.ravel(), np.full(nx * ny, z)))
    tris = []
    polys = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            polys.append((a, b, c, d))
            tris.append((a, b, c))
            tris.append((a, c, d))
    return verts, np.asarray(tris, dtype=np.int32), polys


def _make_tube_mesh(x0, x1, y_off, z_off, nr=6, k=6, radius=0.0005, *, closed_caps=False):
    angles = np.arange(k) * (2.0 * np.pi / k)
    xs = np.linspace(x0, x1, nr)
    verts = []
    for x in xs:
        for a in angles:
            verts.append([x, y_off + radius * np.cos(a), z_off + radius * np.sin(a)])
    verts = np.asarray(verts, dtype=float)
    edges = []
    tris = []
    polys = []
    for r in range(nr):
        for j in range(k):
            jn = (j + 1) % k
            a = r * k + j
            b = r * k + jn
            edges.append((a, b))
            if r + 1 < nr:
                c = (r + 1) * k + j
                d = (r + 1) * k + jn
                edges.append((a, c))
                polys.append((a, b, d, c))
                tris.append((a, b, c))
                tris.append((b, d, c))
    if closed_caps:
        polys.append(tuple(range(k)))
        polys.append(tuple(range((nr - 1) * k, nr * k)))
    ring_ids = np.repeat(np.arange(nr, dtype=np.int32), k)
    return _FakeMesh(verts, np.asarray(tris, dtype=np.int32), edges=edges, polys=polys, ring_ids=ring_ids)


def _install_fake_bpy(monkeypatch, tmp_path):
    """Install lightweight fake bpy + mathutils.bvhtree into sys.modules."""
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.path = types.SimpleNamespace(abspath=lambda p: str(p))
    fake_mathutils = types.ModuleType("mathutils")
    fake_bvhtree = types.ModuleType("mathutils.bvhtree")
    fake_bvhtree.BVHTree = _FakeBVHTree
    fake_mathutils.bvhtree = fake_bvhtree

    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    monkeypatch.setitem(sys.modules, "mathutils", fake_mathutils)
    monkeypatch.setitem(sys.modules, "mathutils.bvhtree", fake_bvhtree)

    def _fake_attach(context, obj, filepath, *, mod_name="NeDO_Cache", frame_start=1.0, **_kw):
        m = obj.modifiers.new(mod_name, "MESH_CACHE")
        m.filepath = str(filepath)
        m.frame_start = float(frame_start)
        m.frame_scale = 1.0
        m.time_mode = "FRAME"
        m.play_mode = "SCENE"
        m.show_viewport = True
        m.show_render = True
        return m

    fake_importer = types.ModuleType("blender_nedo.importer")
    fake_importer.attach_pc2_mesh_cache = _fake_attach
    fake_importer.read_pc2_header = _read_pc2_header
    monkeypatch.setitem(sys.modules, "blender_nedo.importer", fake_importer)

    fake_proxy_collider = types.ModuleType("blender_nedo.proxy_collider")
    fake_proxy_collider.disable_export_modifiers = lambda _objs: []
    fake_proxy_collider.restore_modifiers = lambda _saved: None
    monkeypatch.setitem(sys.modules, "blender_nedo.proxy_collider", fake_proxy_collider)

    monkeypatch.setattr(garment_transfer, "bpy", fake_bpy)
    monkeypatch.setattr(cloth_proxy, "resolve_visual_cache_root", lambda _settings: tmp_path)


def _build_four_follower_scene(tmp_path, frame_start=1, frame_end=5):
    """Build a synthetic 4-follower scene: body + high + 2 rings + 2 anchored ties."""
    scene = _FakeScene(frame_start=frame_start, frame_end=frame_end)
    ctx = _FakeContext(scene)
    n_frames = frame_end - frame_start + 1

    # Body plane at z = 0.0 (outward normal +Z); 3x3 grid -> 8 triangles (distinct count for tracking).
    body_v0, body_tris, body_polys = _make_plane_mesh(-0.05, 0.25, -0.10, 0.10, z=0.0, nx=3, ny=3)
    # High garment plane at z = 0.02 (above body).
    high_v0, high_tris, high_polys = _make_plane_mesh(-0.02, 0.22, -0.08, 0.08, z=0.02, nx=4, ny=4)

    # Write a dummy proxy cloth PC2 so bake_ring_pc2 header validation passes.
    proxy_pc2 = tmp_path / "proxy_cloth.pc2"
    write_pc2(proxy_pc2, np.broadcast_to(high_v0.astype(np.float32), (n_frames, len(high_v0), 3)), start_frame=float(frame_start))
    proxy_cache_mod = _FakeModifier(
        "NeDO_Cloth_Cache", "MESH_CACHE",
        filepath=str(proxy_pc2), frame_start=float(frame_start), frame_scale=1.0,
        time_mode="FRAME", play_mode="SCENE",
    )
    proxy_obj = _FakeObject("ProxyCloth", _FakeMesh(high_v0, high_tris, polys=high_polys), modifiers=[proxy_cache_mod])

    # Soft body cache modifier on body.
    soft_mod = _FakeModifier("NeDO_SoftBody_Cache", "MESH_CACHE", show_viewport=True, show_render=True)
    # Rigid motion: smooth small translation in +Z and +X over time.
    def _body_eval(ob, dg):
        dt = (dg.time - frame_start) / max(1.0, float(frame_end - frame_start))
        kin_shift = np.array([0.002 * dt, 0.0, 0.001 * dt])
        soft_shift = np.array([0.0, 0.0, 0.0005 * dt]) if soft_mod.show_viewport else np.zeros(3)
        return body_v0 + kin_shift + soft_shift, ob.matrix_world

    body_mesh = _FakeMesh(body_v0, body_tris, polys=body_polys)
    body_obj = _FakeObject("Body", body_mesh, modifiers=[soft_mod], eval_fn=_body_eval)

    def _high_eval(ob, dg):
        dt = (dg.time - frame_start) / max(1.0, float(frame_end - frame_start))
        shift = np.array([0.002 * dt, 0.0, 0.0015 * dt])
        return high_v0 + shift, ob.matrix_world

    high_sdef = _FakeModifier("NeDO_SurfaceDeform", "SURFACE_DEFORM", is_bound=True, target=proxy_obj)
    high_solid = _FakeModifier("Solidify", "SOLIDIFY", show_viewport=True)
    high_wn = _FakeModifier("WeightedNormal", "WEIGHTED_NORMAL", show_viewport=True)
    high_obj = _FakeObject(
        "HighCloth", _FakeMesh(high_v0, high_tris, polys=high_polys),
        modifiers=[high_sdef, high_solid, high_wn], eval_fn=_high_eval,
    )

    # 2 ring followers sitting on high_obj (z = 0.022).
    ring1_mesh = _make_tube_mesh(0.01, 0.08, y_off=-0.03, z_off=0.022, nr=5, k=6, radius=0.0004)
    ring2_mesh = _make_tube_mesh(0.01, 0.08, y_off=0.03, z_off=0.022, nr=5, k=6, radius=0.0004)
    ring1_arm = _FakeModifier("Armature", "ARMATURE")
    ring2_arm = _FakeModifier("Armature", "ARMATURE")
    ring1 = _FakeObject("Ring1", ring1_mesh, modifiers=[ring1_arm])
    ring2 = _FakeObject("Ring2", ring2_mesh, modifiers=[ring2_arm])

    # 2 anchored tie followers whose endpoints touch high_obj (z = 0.0205 -> within limit of high_obj at z=0.02).
    tie1_mesh = _make_tube_mesh(0.10, 0.18, y_off=-0.03, z_off=0.0205, nr=6, k=6, radius=0.0004, closed_caps=True)
    tie2_mesh = _make_tube_mesh(0.10, 0.18, y_off=0.03, z_off=0.0205, nr=6, k=6, radius=0.0004, closed_caps=True)

    def _tie_eval(ob, dg):
        dt = (dg.time - frame_start) / max(1.0, float(frame_end - frame_start))
        shift = np.array([0.002 * dt, 0.0, 0.0015 * dt])
        return ob.data._verts.astype(float) + shift, ob.matrix_world

    tie1_arm = _FakeModifier("Armature", "ARMATURE")
    tie2_arm = _FakeModifier("Armature", "ARMATURE")
    tie1 = _FakeObject("Tie1", tie1_mesh, modifiers=[tie1_arm], eval_fn=_tie_eval)
    tie2 = _FakeObject("Tie2", tie2_mesh, modifiers=[tie2_arm], eval_fn=_tie_eval)

    settings = types.SimpleNamespace()
    return {
        "scene": scene,
        "context": ctx,
        "settings": settings,
        "body": body_obj,
        "soft_mod": soft_mod,
        "high": high_obj,
        "high_solid": high_solid,
        "high_wn": high_wn,
        "rings": [ring1, ring2],
        "ties": [tie1, tie2],
        "body_poly_count": len(body_tris),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_public_signatures_backward_compatible():
    for fn in (
        cloth_proxy_effects.bake_ring_pc2,
        soft_tie_transport.bake_anchored,
        garment_transfer.attach_thin_follower_pc2,
        garment_transfer.bake_triangle_frame_pc2,
    ):
        sig = inspect.signature(fn)
        assert "session" in sig.parameters
        param = sig.parameters["session"]
        assert param.kind == inspect.Parameter.KEYWORD_ONLY
        assert param.default is None


def test_bind_refs_builds_single_bvh_per_sheet_patch_and_matches_tri_anchor(monkeypatch, tmp_path):
    _install_fake_bpy(monkeypatch, tmp_path)
    sheet_v, sheet_tris, sheet_polys = _make_plane_mesh(0.0, 0.20, -0.05, 0.05, z=0.0, nx=5, ny=5)
    sheet_obj = _FakeObject("Sheet", _FakeMesh(sheet_v, sheet_tris, polys=sheet_polys))
    tube_mesh = _make_tube_mesh(0.02, 0.16, y_off=0.0, z_off=0.0004, nr=6, k=6, radius=0.0003, closed_caps=True)
    X = tube_mesh._verts.astype(float)
    rings, edges, inv = cloth_proxy_effects._ring_map(tube_mesh)
    paths = soft_tie_transport.section_paths(inv, edges)
    C = X[rings].mean(1)
    geo = soft_tie_transport.paths_setup(C, paths, 1.0)

    _FakeBVHTree.build_count = 0
    _FakeBVHTree.body_poly_count = None
    objects, pairs = soft_tie_transport.bind_refs([{"object": sheet_obj, "vertex_group": ""}], X, rings, geo, 1.0)

    # Only ONE BVHTree.FromPolygons for the entire sheet patch across BOTH endpoints!
    assert _FakeBVHTree.build_count == 1
    assert set(pairs.keys()) == {0, len(rings) - 1}

    # Verify exact numerical equivalence with _tri_anchor for each endpoint.
    A_world = objects[0][1]
    for ep in (0, len(rings) - 1):
        _dist, _k, tri_ids, w, off = pairs[ep]
        ref_ids, ref_w = soft_tie_transport._tri_anchor(A_world, sheet_tris, [C[ep]])
        np.testing.assert_array_equal(tri_ids, ref_ids[0])
        np.testing.assert_allclose(w, ref_w[0], rtol=0, atol=1e-15)
        ref_base = (A_world[ref_ids[0]] * ref_w[0][:, None]).sum(0)
        np.testing.assert_allclose(off, C[ep] - ref_base, rtol=0, atol=1e-15)


def test_four_followers_121_frames_counters_and_memory_budget(monkeypatch, tmp_path):
    """Acceptance test: 4 followers (2 rings + 2 anchored ties), 121 frames, 4x subsampling."""
    _install_fake_bpy(monkeypatch, tmp_path)
    env = _build_four_follower_scene(tmp_path, frame_start=1, frame_end=121)

    orig_triangles = cloth_proxy_effects._triangles

    def _tracked_triangles(mesh):
        arr = orig_triangles(mesh)
        if mesh is env["body"].data:
            return _TrackedFacesArray(arr)
        return arr

    monkeypatch.setattr(cloth_proxy_effects, "_triangles", _tracked_triangles)
    _TrackedFacesArray.tolist_calls = 0
    _FakeBVHTree.build_count = 0
    _FakeBVHTree.body_build_count = 0
    _FakeBVHTree.body_poly_count = env["body_poly_count"]

    scene = env["scene"]
    ctx = env["context"]
    high = env["high"]
    body = env["body"]
    rings = env["rings"]
    ties = env["ties"]
    anchor_refs = [{"object": high, "vertex_group": ""}]

    with cloth_proxy.FollowerBakeSession(
        ctx, scene, high, body, 1, 121,
        ring_objects=rings,
        tie_objects=ties,
        anchored_tie_objects=ties,
        anchor_ref_objects=[high],
    ) as session:
        session.sample_timeline()
        ring_recs = [
            cloth_proxy_effects.bake_ring_pc2(ctx, env["settings"], high, r, owner="test1234", body=body, session=session)
            for r in rings
        ]
        tie_recs = [
            garment_transfer.attach_thin_follower_pc2(
                scene, body, t_ob, tmp_path / f"{t_ob.name}.pc2",
                context=ctx, frame_start=1, frame_end=121,
                mod_name=f"NeDO_Tie_{t_ob.name}", anchor_refs=anchor_refs, session=session,
            )
            for t_ob in ties
        ]
        session.verify_playback()
        # Memory budget check: only n=481 sample BVHs cached, never the 480 midpoint BVHs.
        assert len(session._sample_body_bvhs) <= 481

    # Verify strict acceptance criteria from specification:
    assert ctx.view_layer.update_calls <= 2000, f"Too many view_layer.update() calls: {ctx.view_layer.update_calls}"
    assert _FakeBVHTree.body_build_count <= 961, f"Too many body BVH builds: {_FakeBVHTree.body_build_count}"
    assert env["soft_mod"].viewport_toggles == 2, f"Expected 2 soft-body toggles, got {env['soft_mod'].viewport_toggles}"
    assert _TrackedFacesArray.tolist_calls == 1, f"Expected 1 skin_faces.tolist() call, got {_TrackedFacesArray.tolist_calls}"

    # Verify all 4 followers produced complete playback-verified outputs.
    for rec in ring_recs:
        assert rec["visual_samples"] == 481
        assert rec["playback_checked_times"] == 961
        assert len(rec["interpolated_quality"]) == 480
    for rec in tie_recs:
        assert rec["visual_samples"] == 481
        assert rec["playback_checked_times"] == 961
        assert len(rec["interpolated_quality"]) == 480

    # Verify modifiers restored cleanly.
    assert env["high_solid"].show_viewport is True
    assert env["high_wn"].show_viewport is True
    assert env["soft_mod"].show_viewport is True


def test_session_matches_standalone_numerically(monkeypatch, tmp_path):
    """Unified session must produce identical PC2 coordinates and quality reports to standalone calls."""
    _install_fake_bpy(monkeypatch, tmp_path)

    # Run 1: Unified FollowerBakeSession
    dir_sess = tmp_path / "sess"
    dir_sess.mkdir()
    monkeypatch.setattr(cloth_proxy, "resolve_visual_cache_root", lambda _s: dir_sess)
    env_s = _build_four_follower_scene(dir_sess, frame_start=1, frame_end=5)
    anchor_s = [{"object": env_s["high"], "vertex_group": ""}]
    with cloth_proxy.FollowerBakeSession(
        env_s["context"], env_s["scene"], env_s["high"], env_s["body"], 1, 5,
        ring_objects=env_s["rings"], tie_objects=env_s["ties"],
        anchored_tie_objects=env_s["ties"], anchor_ref_objects=[env_s["high"]],
    ) as session:
        session.sample_timeline()
        s_rings = [
            cloth_proxy_effects.bake_ring_pc2(
                env_s["context"], env_s["settings"], env_s["high"], r,
                owner="equiv01", body=env_s["body"], session=session,
            )
            for r in env_s["rings"]
        ]
        s_ties = [
            garment_transfer.attach_thin_follower_pc2(
                env_s["scene"], env_s["body"], t_ob, dir_sess / f"{t_ob.name}.pc2",
                context=env_s["context"], frame_start=1, frame_end=5,
                mod_name=f"NeDO_Tie_{t_ob.name}", anchor_refs=anchor_s, session=session,
            )
            for t_ob in env_s["ties"]
        ]
        session.verify_playback()

    # Run 2: Standalone (session=None)
    dir_ind = tmp_path / "ind"
    dir_ind.mkdir()
    monkeypatch.setattr(cloth_proxy, "resolve_visual_cache_root", lambda _s: dir_ind)
    env_i = _build_four_follower_scene(dir_ind, frame_start=1, frame_end=5)
    anchor_i = [{"object": env_i["high"], "vertex_group": ""}]
    i_rings = [
        cloth_proxy_effects.bake_ring_pc2(
            env_i["context"], env_i["settings"], env_i["high"], r,
            owner="equiv01", body=env_i["body"],
        )
        for r in env_i["rings"]
    ]
    i_ties = [
        garment_transfer.attach_thin_follower_pc2(
            env_i["scene"], env_i["body"], t_ob, dir_ind / f"{t_ob.name}.pc2",
            context=env_i["context"], frame_start=1, frame_end=5,
            mod_name=f"NeDO_Tie_{t_ob.name}", anchor_refs=anchor_i,
        )
        for t_ob in env_i["ties"]
    ]

    for sr, ir in zip(s_rings, i_rings):
        assert Path(sr["file"]).read_bytes() == Path(ir["file"]).read_bytes()
        assert sr["playback_checked_times"] == ir["playback_checked_times"]
        assert sr["short_edge_ratio_min"] == pytest.approx(ir["short_edge_ratio_min"], abs=0)
        assert sr["short_edge_ratio_max"] == pytest.approx(ir["short_edge_ratio_max"], abs=0)
        assert sr["attachment_max_mm"] == pytest.approx(ir["attachment_max_mm"], abs=0)
        assert sr["frame_quality"] == ir["frame_quality"]
        assert sr["interpolated_quality"] == ir["interpolated_quality"]

    for st, it in zip(s_ties, i_ties):
        assert Path(st["pc2_path"]).read_bytes() == Path(it["pc2_path"]).read_bytes()
        assert st["playback_checked_times"] == it["playback_checked_times"]
        assert st["frame_quality"] == it["frame_quality"]
        assert st["interpolated_quality"] == it["interpolated_quality"]


def test_same_batch_ring_to_tie_anchor_dependency(monkeypatch, tmp_path):
    """Anchored tie referencing a same-batch ring must follow the ring's solved PC2 motion."""
    _install_fake_bpy(monkeypatch, tmp_path)
    env = _build_four_follower_scene(tmp_path, frame_start=1, frame_end=4)
    ring1 = env["rings"][0]
    # Build a tie whose start cap sits right on ring1's end (x=0.08, y=-0.03, z=0.022).
    tie_mesh = _make_tube_mesh(0.08, 0.16, y_off=-0.03, z_off=0.022, nr=6, k=6, radius=0.0004, closed_caps=True)

    def _tie_eval(ob, dg):
        dt = (dg.time - 1.0) / 3.0
        shift = np.array([0.002 * dt, 0.0, 0.0015 * dt])
        return ob.data._verts.astype(float) + shift, ob.matrix_world

    tie_ob = _FakeObject("TieOnRing", tie_mesh, modifiers=[_FakeModifier("Armature", "ARMATURE")], eval_fn=_tie_eval)
    refs = [{"object": ring1, "vertex_group": ""}]

    with cloth_proxy.FollowerBakeSession(
        env["context"], env["scene"], env["high"], env["body"], 1, 4,
        ring_objects=[ring1], tie_objects=[tie_ob],
        anchored_tie_objects=[tie_ob], anchor_ref_objects=[ring1],
    ) as session:
        session.sample_timeline()
        r_rec = cloth_proxy_effects.bake_ring_pc2(
            env["context"], env["settings"], env["high"], ring1,
            owner="dep12345", body=env["body"], session=session,
        )
        t_rec = garment_transfer.attach_thin_follower_pc2(
            env["scene"], env["body"], tie_ob, tmp_path / "tie_on_ring.pc2",
            context=env["context"], frame_start=1, frame_end=4,
            mod_name="NeDO_Tie_OnRing", anchor_refs=refs, session=session,
        )
        session.verify_playback()

    assert r_rec["playback_checked_times"] == 25
    assert t_rec["playback_checked_times"] == 25
    assert t_rec["anchors"][0]["object"] == "Ring1"
    assert max(row["cap_error_max_mm"] for row in t_rec["frame_quality"]) < 0.05
    assert max(row["cap_error_max_mm"] for row in t_rec["interpolated_quality"]) < 0.05


def test_session_restores_modifiers_and_clears_cache_on_playback_failure(monkeypatch, tmp_path):
    """Failure during unified playback verification must restore all modifiers and release caches."""
    _install_fake_bpy(monkeypatch, tmp_path)
    env = _build_four_follower_scene(tmp_path, frame_start=1, frame_end=3)
    anchor_refs = [{"object": env["high"], "vertex_group": ""}]

    with pytest.raises(ValueError, match="injected playback failure"):
        with cloth_proxy.FollowerBakeSession(
            env["context"], env["scene"], env["high"], env["body"], 1, 3,
            ring_objects=env["rings"][:1], tie_objects=env["ties"][:1],
            anchored_tie_objects=env["ties"][:1], anchor_ref_objects=[env["high"]],
        ) as session:
            session.sample_timeline()
            cloth_proxy_effects.bake_ring_pc2(
                env["context"], env["settings"], env["high"], env["rings"][0],
                owner="fail1234", body=env["body"], session=session,
            )
            garment_transfer.attach_thin_follower_pc2(
                env["scene"], env["body"], env["ties"][0], tmp_path / "t1.pc2",
                context=env["context"], frame_start=1, frame_end=3,
                mod_name="NeDO_Tie_Fail", anchor_refs=anchor_refs, session=session,
            )
            session.register_playback_verifier(
                lambda k, t, dg, step_ctx=None: (_ for _ in ()).throw(ValueError("injected playback failure")) if k == 2 else None,
                lambda: None,
            )
            session.verify_playback()

    # Modifiers must be unconditionally restored and caches cleared.
    assert env["high_solid"].show_viewport is True
    assert env["high_wn"].show_viewport is True
    assert env["soft_mod"].show_viewport is True
    assert env["soft_mod"].show_render is True
    assert len(session._sample_body_bvhs) == 0
    assert len(session.soft_body) == 0
    assert len(session.kinematic_body) == 0


def test_legacy_attach_thin_follower_hoists_soft_cache_toggle(monkeypatch, tmp_path):
    """Standalone legacy attach_thin_follower_pc2 must toggle body cache only twice across all frames."""
    _install_fake_bpy(monkeypatch, tmp_path)
    env = _build_four_follower_scene(tmp_path, frame_start=1, frame_end=11)
    monkeypatch.setattr(
        garment_transfer, "_eval_world_points",
        lambda ob, dg: (cloth_proxy_effects._world_points(ob, True, dg), np.eye(4, dtype=float)),
    )

    env["soft_mod"].viewport_toggles = 0
    info = garment_transfer.attach_thin_follower_pc2(
        env["scene"], env["body"], env["ties"][0], tmp_path / "legacy.pc2",
        context=env["context"], frame_start=1, frame_end=11,
        mod_name="NeDO_LegacyTie", k=4, side_split=False,
    )
    assert Path(info["pc2_path"]).is_file()
    # 11 frames -> soft_mod started True, set True (0 toggle), set False (1 toggle), restored True (2 toggles).
    assert env["soft_mod"].viewport_toggles == 2

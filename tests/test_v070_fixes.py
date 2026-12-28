# SPDX-License-Identifier: Apache-2.0
"""Regression tests for v0.7.0 real-hardware fixes (AMD broadphase budget, live protocol & worker)."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from nedo_hybrid.broadphase_budget import (
    AMD_PAIR_CAPACITY,
    count_broadphase_candidates,
    estimate_amd_broadphase_margin,
)
from nedo_hybrid.live_protocol import (
    PreparedLiveCage,
    build_prepared_live_model,
)


def _make_grid_tet_box(origin: tuple[float, float, float], nx: int = 4, ny: int = 4, nz: int = 4, step: float = 0.008):
    """Build a small positively-oriented tetrahedralized grid block."""
    ox, oy, oz = origin
    xs = ox + np.arange(nx, dtype=np.float32) * step
    ys = oy + np.arange(ny, dtype=np.float32) * step
    zs = oz + np.arange(nz, dtype=np.float32) * step
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    def vid(i, j, k):
        return i * ny * nz + j * nz + k

    tets = []
    # Standard 5-tet decomposition of each cube with consistent positive volume
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                v000 = vid(i, j, k)
                v100 = vid(i + 1, j, k)
                v010 = vid(i, j + 1, k)
                v110 = vid(i + 1, j + 1, k)
                v001 = vid(i, j, k + 1)
                v101 = vid(i + 1, j, k + 1)
                v011 = vid(i, j + 1, k + 1)
                v111 = vid(i + 1, j + 1, k + 1)
                cube_tets = (
                    (v000, v100, v110, v101),
                    (v000, v110, v010, v011),
                    (v000, v001, v101, v011),
                    (v111, v110, v101, v011),
                    (v000, v110, v101, v011),
                )
                for a, b, c, d in cube_tets:
                    det = float(np.linalg.det(np.stack([grid[b] - grid[a], grid[c] - grid[a], grid[d] - grid[a]], axis=1)))
                    tets.append((a, b, c, d) if det > 0 else (a, c, b, d))
    return grid.astype(np.float32), np.asarray(tets, dtype=np.int64)


def test_tet_self_filter_rings_strictly_preserves_cloth_and_inter_cage_pairs():
    """Same-cage tet filter MUST NEVER exclude cloth-cloth, cloth-cage, or inter-cage pairs."""
    import torch
    from nedo_hybrid.hybrid_model import (
        HybridModelBuilder,
        HybridModelBundle,
        Material,
        PhysicsConfig,
        TetMaterial,
        _local_tet_cage_filter_keys,
        reorder_hybrid,
    )

    # 1 cloth quad (2 triangles) sitting near 2 distinct tet cages separated by 6 mm
    cloth_v = np.array(
        [
            [0.00, 0.040, 0.00],
            [0.06, 0.040, 0.00],
            [0.06, 0.040, 0.04],
            [0.00, 0.040, 0.04],
        ],
        dtype=np.float32,
    )
    cloth_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

    v0, t0 = _make_grid_tet_box((0.0, 0.0, 0.0), nx=4, ny=4, nz=4, step=0.008)
    v1, t1 = _make_grid_tet_box((0.030, 0.0, 0.0), nx=4, ny=4, nz=4, step=0.008)
    tet_v = np.concatenate([v0, v1], axis=0)
    tets = np.concatenate([t0, t1 + len(v0)], axis=0)
    cage_ids = np.concatenate(
        [np.zeros(len(v0), dtype=np.int64), np.ones(len(v1), dtype=np.int64)]
    )
    pin_mask = np.zeros(len(cloth_v) + len(tet_v), dtype=bool)
    pin_mask[len(cloth_v)] = True

    bundle = HybridModelBundle(
        cloth_rest=torch.from_numpy(cloth_v),
        cloth_faces=torch.from_numpy(cloth_f),
        tet_rest=torch.from_numpy(tet_v),
        tets=torch.from_numpy(tets),
        tet_cage_ids=torch.from_numpy(cage_ids),
        pin_mask=torch.from_numpy(pin_mask),
    )
    reorder_hybrid(bundle)

    phys = PhysicsConfig(dt=1.0 / 120.0, cloth_contact_radius=0.0015)
    builder = HybridModelBuilder(bundle)
    m_base, info_base = builder.build_with_info(
        cloth_material=Material(friction=0.6),
        tet_material=TetMaterial(young_modulus=8000.0, poisson_ratio=0.42, friction=0.6),
        config=phys,
        filter_rings=2,
        global_friction=0.6,
    )
    m_ring4, info_ring4 = builder.build_with_info(
        cloth_material=Material(friction=0.6),
        tet_material=TetMaterial(young_modulus=8000.0, poisson_ratio=0.42, friction=0.6),
        config=phys,
        filter_rings=2,
        tet_self_filter_rings=4,
        global_friction=0.6,
    )

    margin = estimate_amd_broadphase_margin(0.020, 0.85, 0.0015)
    bp_base = count_broadphase_candidates(
        m_base.rest,
        m_base.faces,
        m_base.edges,
        m_base.vertex_triangle_filter,
        m_base.edge_edge_filter,
        margin,
        domain_info=info_base,
    )
    bp_r4 = count_broadphase_candidates(
        m_ring4.rest,
        m_ring4.faces,
        m_ring4.edges,
        m_ring4.vertex_triangle_filter,
        m_ring4.edge_edge_filter,
        margin,
        domain_info=info_ring4,
    )

    # Hard invariants: ZERO loss of inter-cage, cloth-cage, or cloth-cloth pairs!
    assert bp_r4.ee_inter_cage == bp_base.ee_inter_cage
    assert bp_r4.ee_cloth_cage == bp_base.ee_cloth_cage
    assert bp_r4.ee_cloth_cloth == bp_base.ee_cloth_cloth
    assert bp_base.ee_inter_cage > 0
    assert bp_base.ee_cloth_cage > 0
    # Substantial reduction in same-cage EE candidates
    assert bp_r4.ee_same_cage < bp_base.ee_same_cage
    assert bp_r4.vt_total < bp_base.vt_total
    assert bp_r4.capacity == AMD_PAIR_CAPACITY

    # Also directly inspect keys emitted by _local_tet_cage_filter_keys
    geom = builder._geometry[0]
    vt_k, ee_k = _local_tet_cage_filter_keys(geom, info_base, surface_rings=4)
    nc = info_base.num_cloth_verts
    ncf = info_base.num_cloth_faces
    nce = info_base.num_cloth_edges
    nf = len(m_base.faces)
    ne = len(m_base.edges)
    cages_np = info_base.tet_cage_ids.numpy()
    faces_np = m_base.faces.numpy()
    edges_np = m_base.edges.numpy()

    vt_np = vt_k.numpy()
    vt_v = vt_np // nf
    vt_f = vt_np % nf
    assert np.all(vt_v >= nc)
    assert np.all(vt_f >= ncf)
    assert np.all(cages_np[vt_v - nc] == cages_np[faces_np[vt_f, 0] - nc])

    ee_np = ee_k.numpy()
    ea = ee_np // ne
    eb = ee_np % ne
    assert np.all(ea >= nce)
    assert np.all(eb >= nce)
    assert np.all(cages_np[edges_np[ea, 0] - nc] == cages_np[edges_np[eb, 0] - nc])


def test_live_protocol_validates_iterations_and_substeps():
    v, t = _make_grid_tet_box((0.0, 0.0, 0.0), nx=2, ny=2, nz=2, step=0.02)
    pin = np.zeros(len(v), dtype=bool)
    pin[0] = True
    cage = PreparedLiveCage(
        name="UnitCage",
        vertices=v,
        tets=t,
        pin_mask=pin,
        young_modulus_pa=8000.0,
    )
    ok_model = build_prepared_live_model([cage], iterations=6, substeps_per_frame=4, physics_dt=1.0 / 96.0)
    assert ok_model.iterations == 6
    assert ok_model.substeps_per_frame == 4

    with pytest.raises(ValueError, match="iterations"):
        build_prepared_live_model([cage], iterations=0)
    with pytest.raises(ValueError, match="iterations"):
        build_prepared_live_model([cage], iterations=31)
    with pytest.raises(ValueError, match="substeps_per_frame"):
        build_prepared_live_model([cage], substeps_per_frame=0)


def test_snap_propagates_to_free_neighbors_without_flipping_indices():
    from nedo_hybrid.tet_builder import _signed_tet_volumes, _untangle_pin_snap

    x = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [0, 0, .001]], np.float32)
    t = np.array([[0, 1, 2, 3]])
    pin = np.array([True, False, False, False])
    y = x.copy()
    y[0, 2] = .0012
    assert _signed_tet_volumes(y, t)[0] < 0
    out, tet = _untangle_pin_snap(x, y, t, pin, 1e-16)
    np.testing.assert_array_equal(out[pin], y[pin])
    np.testing.assert_array_equal(tet, t)
    assert _signed_tet_volumes(out, tet)[0] > 1e-16
    assert out[3, 2] > y[0, 2]


def test_tiny_boundary_ear_is_peeled_without_opening_the_shell():
    from nedo_hybrid.tet_builder import _peel_boundary_slivers, extract_tet_boundary_faces

    v, t = _make_grid_tet_box((0, 0, 0), 2, 2, 2, .01)
    f = extract_tet_boundary_faces(t)[0]
    a, b, c = v[f]
    n = np.cross(b - a, c - a)
    v = np.vstack((v, (a + b + c) / 3 + n / np.linalg.norm(n) * .00001))
    with_ear = np.vstack((t, np.append(f, len(v) - 1)))
    cleaned = _peel_boundary_slivers(v, with_ear, peel_dihedral_deg=0, peel_radius_edge=np.inf,
                                     min_volume_ratio=.005)
    np.testing.assert_array_equal(cleaned, t)
    boundary = extract_tet_boundary_faces(cleaned)
    edges = np.sort(boundary[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


def _two_cages():
    cages = []
    for i in range(2):
        x, t = _make_grid_tet_box((.1 * i, 0, 0), 2, 2, 2, .02)
        cages.append(PreparedLiveCage(name=str(i), vertices=x, tets=t, pin_mask=x[:, 1] == 0,
                                      young_modulus_pa=8000.0))
    return build_prepared_live_model(cages, physics_dt=1/96, substeps_per_frame=4, iterations=3)


def _pose(model):
    from nedo_hybrid.live_protocol import LivePoseInput, DT_MODE_TIMELINE_STEP

    return LivePoseInput(seq=1, frame=1, param_rev=0, dt_mode=DT_MODE_TIMELINE_STEP,
                         num_capsules=0, flags=0, sim_time=1/24, dt_frame=1/24,
                         grab_vertex=-1, grab_stiffness=0., grab_radius=0., in_checksum=0,
                         grab_target=(0., 0., 0.), pin_targets=model.rest_pin_positions(),
                         capsules=np.zeros((0, 10), np.float32))


def test_mock_recovery_preserves_healthy_cage_velocity_and_reports_actual_j():
    from nedo_hybrid.live_protocol import OUT_FLAG_INVERSION_RECOVERED, compute_tet_min_j
    from worker.live_preview_worker import MockTetLiveSolver

    m = _two_cages()
    control, solver = MockTetLiveSolver(m), MockTetLiveSolver(m)
    split = m.cage_vert_slices[1][0]
    solver._vel[split + 2, 1] = np.nan
    ok = control.step(_pose(m))
    out = solver.step(_pose(m))
    assert out["flags"] & OUT_FLAG_INVERSION_RECOVERED
    np.testing.assert_array_equal(out["cage_positions"][:split], ok["cage_positions"][:split])
    np.testing.assert_array_equal(solver._vel[:split], control._vel[:split])
    assert np.any(solver._vel[:split]) and not np.any(solver._vel[split:])
    np.testing.assert_array_equal(out["cage_positions"], solver.last_safe_pos)
    assert compute_tet_min_j(solver.last_safe_pos, m.tets, m.tet_volume) == (out["min_j"], 0)


@pytest.mark.parametrize("fault", ["inversion", "position", "gradient"])
def test_gpu_partial_recovery_writes_only_failed_slice(fault):
    from nedo_hybrid.live_protocol import OUT_FLAG_INVERSION_RECOVERED, compute_kinematic_cages, validate_cage_state
    from worker.live_preview_worker import TinyNedoGpuSolver

    m = _two_cages()
    solver = TinyNedoGpuSolver.__new__(TinyNedoGpuSolver)
    solver.model, solver._np = m, np
    solver.n, solver.p_count, solver.num_cages = m.num_verts, m.num_pins, m.num_cages
    solver._validate_cage_state = validate_cage_state
    solver._compute_kinematic_cages = compute_kinematic_cages
    solver.last_safe_pos, solver.last_safe_pins = m.rest_positions.copy(), m.rest_pin_positions()
    solver._pin_template = solver._vel_zero = solver._zeros_n4 = np.zeros((m.num_verts, 4), np.float32)
    solver.queue, solver.warnings, solver.recoveries_total = MagicMock(), [], 0
    for name in ("pos_curr", "inertial", "candidate", "vel_curr", "last_grad", "last_update", "raw_grad", "pin_targets"):
        setattr(solver, name + "_buf", name)
    split = m.cage_vert_slices[1][0]
    x = m.rest_positions.copy()
    x[:split, 1] *= .8
    grad = np.ones((m.num_verts, 4), np.float32)
    if fault == "inversion":
        x[split:, 1] *= -1
    elif fault == "gradient":
        grad[split + 2] = np.nan
    else:
        x[split + 2] = np.nan
    res = solver._postprocess_readback(x, grad, m.rest_pin_positions(), m.rest_positions, 0)
    assert res[7] & OUT_FLAG_INVERSION_RECOVERED and res[3] == pytest.approx(.8) and res[4] == 0
    np.testing.assert_array_equal(solver.last_safe_pos[:split], x[:split])
    np.testing.assert_array_equal(solver.last_safe_pos[split:], m.rest_positions[split:])
    writes = solver.queue.write_buffer.call_args_list
    assert {w.args[0] for w in writes} >= {"pos_curr", "inertial", "candidate", "vel_curr"}
    assert all(w.args[1] == 16 * split and len(w.args[2]) == 16 * (m.num_verts - split) for w in writes)


@pytest.fixture
def addon(monkeypatch):
    import types

    pkg = types.ModuleType("_nedo_skydive_tests")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "blender_nedo")]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    bpy = MagicMock()
    bpy.types = SimpleNamespace(**{name: type(name, (), {}) for name in
                                  ("Operator", "PropertyGroup", "AddonPreferences", "UIList", "Panel")})
    bpy.app.background = False
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    for name in ("bpy.props", "bmesh", "mathutils", "mathutils.bvhtree", "gpu"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    try:
        for name in ("ui", "operators", "express_tools", "soft_cage_builder", "i18n", "properties"):
            importlib.import_module(f"{pkg.__name__}.{name}")
        yield pkg
    finally:
        for name in list(sys.modules):
            if name.startswith(pkg.__name__ + "."):
                sys.modules.pop(name)


def test_all_recess_modes_require_world_space_pin_clearance(addon):
    sc = addon.soft_cage_builder
    for mode in ("MONOTONIC_REMESH", "FOOTPRINT_REMESH", "RADIAL_NORMAL"):
        for radius in (.002, .007):
            actual = sc._pin_clearance_local(.0045, radius, .01, mode)
            expected = max(.0045, radius + .0018)
            if mode == "RADIAL_NORMAL":
                expected = max(expected, sc.RADIAL_BACK_WALL_MIN_CLEARANCE_M)
            assert actual * .01 == pytest.approx(expected)


def test_proxy_and_cage_overlay_layers(addon, monkeypatch):
    et, gpu = addon.express_tools, sys.modules["gpu"]
    proxy, cage = MagicMock(), MagicMock()
    for i, obj in enumerate((proxy, cage), 1):
        obj.as_pointer.return_value = i
        obj.type = "MESH"
    et.bpy.context.scene.nedo_settings = SimpleNamespace(
        proxy_collider=proxy, soft_items=[SimpleNamespace(cage_obj=cage)])
    monkeypatch.setattr(et, "is_helper_visible", lambda ctx, obj: True)
    draws = []

    def batches(obj, dg, shader, *, with_tris):
        assert with_tris
        def draw(_shader):
            draws.append((obj, gpu.state.depth_test_set.call_args.args[0],
                          shader.uniform_float.call_args.args[1], gpu.state.line_width_set.call_args.args[0]))
        return SimpleNamespace(draw=draw), SimpleNamespace(draw=draw)

    monkeypatch.setattr(et, "_build_overlay_batches", batches)
    et._draw_helper_overlay()
    assert [(o, depth, rgba) for o, depth, rgba, width in draws] == [
        (proxy, "GREATER", (0.06, 0.88, 1.0, 0.35)), (proxy, "LESS_EQUAL", (0.04, 0.82, 1.0, 0.14)),
        (proxy, "LESS_EQUAL", (0.04, 0.92, 1.0, 0.96)), (cage, "GREATER", (0.76, 0.42, 1.00, 0.16)),
        (cage, "LESS_EQUAL", (0.60, 0.20, 1.00, 0.16)), (cage, "LESS_EQUAL", (0.76, 0.42, 1.00, 0.94)),
    ]
    assert draws[0][-1] == 1.2 and draws[2][-1] == 1.8 and draws[5][-1] == 2.

    # Auto-hide overlay completely while body_object is in Edit Mode
    draws.clear()
    et.bpy.context.scene.nedo_settings = SimpleNamespace(
        body_object=SimpleNamespace(mode="EDIT"),
        proxy_collider=proxy,
        soft_items=[SimpleNamespace(cage_obj=cage)],
    )
    et._draw_helper_overlay()
    assert draws == []


def test_manual_selection_stale_hint_clear_and_defaults(addon):
    body = MagicMock(type="MESH", mode="OBJECT")
    body.data.vertices = [SimpleNamespace(select=True)] * 100
    settings = SimpleNamespace(body_object=body, ui_language="ZH", is_running=False)
    ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=settings))
    layout, op = MagicMock(), SimpleNamespace()
    box = layout.box.return_value
    box.row.return_value.operator.side_effect = lambda name, **kw: op if name == "nedo.toggle_body_edit_mode" else None
    addon.ui._draw_manual_selection_guide(layout, ctx, settings)
    assert op.clear_selection is True
    assert op.purpose == "SOFT_NEW"
    assert "nedo.clear_body_selection" in [c.args[0] for c in box.row.return_value.operator.call_args_list]
    assert "旧选区" in "".join(c.kwargs["text"] for c in box.column.return_value.label.call_args_list)
    assert "default=False" in addon.operators.NEDO_OT_toggle_body_edit_mode.__annotations__["clear_selection"]
    props = addon.properties.NedoSceneSettings.__annotations__
    assert "default=1" in props["auto_cage_preset"] and "default=8.0" in props["auto_cage_young_kpa"]
    assert "default=False" in props["show_collider_scope_advanced"]
    assert any(tok in props["body_edit_purpose"] for tok in ("default='NONE'", 'default="NONE"'))
    assert [item[0] for item in addon.i18n.get_enum_items("auto_cage_preset", ctx)][:2] == [
        "FIRM_13KPA", "MEDIUM_8KPA"]


def test_cleavage_symmetry_and_manual_brush_ergonomics(addon):
    import inspect

    sc = addon.soft_cage_builder
    sig = inspect.signature(sc.build_soft_cage_from_weights)
    assert sig.parameters["midline_gap_m"].default == pytest.approx(0.0018)

    # Symmetric vs asymmetric L/R seed cloud detection (pure numpy + lightweight vector)
    class _Vec:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = float(x), float(y), float(z)
        def normalized(self):
            n = (self.x**2 + self.y**2 + self.z**2) ** 0.5 or 1.0
            return _Vec(self.x / n, self.y / n, self.z / n)
        def normalize(self):
            n = (self.x**2 + self.y**2 + self.z**2) ** 0.5 or 1.0
            self.x /= n; self.y /= n; self.z /= n
            return self
        @property
        def length(self):
            return (self.x**2 + self.y**2 + self.z**2) ** 0.5
        def cross(self, o):
            return _Vec(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
        def dot(self, o):
            return self.x * o.x + self.y * o.y + self.z * o.z
        def __sub__(self, o):
            return _Vec(self.x - o.x, self.y - o.y, self.z - o.z)
        def __mul__(self, s):
            return _Vec(self.x * s, self.y * s, self.z * s)

    xs = np.linspace(0.01, 0.09, 16)
    pts_l = np.column_stack([xs, np.full_like(xs, -0.08), np.linspace(1.08, 1.18, 16)])
    pts_r = pts_l.copy()
    pts_r[:, 0] = -pts_r[:, 0]
    coords = np.vstack([pts_l, pts_r]).astype(np.float32)
    wl = np.concatenate([np.ones(16, np.float32), np.zeros(16, np.float32)])
    wr = np.concatenate([np.zeros(16, np.float32), np.ones(16, np.float32)])
    reg_l = SimpleNamespace(side="L", seed_weights=wl)
    reg_r = SimpleNamespace(side="R", seed_weights=wr)
    up, fwd = _Vec(0, 0, 1), _Vec(0, -1, 0)
    sym = sc._detect_symmetric_lr_pair(coords, [reg_l, reg_r], 1.0, up, fwd, [fwd, fwd])
    assert sym is not None and abs(abs(sym[0].x) - 1.0) < 1e-6 and abs(sym[1]) < 1e-6

    coords_asym = coords.copy()
    coords_asym[16:, 0] -= 0.025  # 25 mm asymmetric shift
    assert sc._detect_symmetric_lr_pair(coords_asym, [reg_l, reg_r], 1.0, up, fwd, [fwd, fwd]) is None

    # Circle Select additive paint / eraser brush configuration + Edit Mode UI controls
    props_circle = SimpleNamespace(mode="SET", radius=20)
    tool_circle = SimpleNamespace(idname="builtin.select_circle", operator_properties=lambda _op: props_circle)
    ws = SimpleNamespace(tools=SimpleNamespace(from_space_view3d_mode=lambda _m, create=False: tool_circle))
    ctx_edit = SimpleNamespace(
        workspace=ws,
        space_data=SimpleNamespace(type="VIEW_3D"),
        scene=SimpleNamespace(nedo_settings=SimpleNamespace(ui_language="ZH")),
    )
    assert addon.operators._configure_circle_select_brush(ctx_edit, mode="ADD", min_radius=35) is True
    assert props_circle.mode == "ADD" and props_circle.radius == 35
    assert addon.ui._get_circle_brush_props(ctx_edit) is props_circle

    assert addon.operators._configure_circle_select_brush(ctx_edit, mode="SUB", min_radius=35) is True
    assert props_circle.mode == "SUB"

    tool_box = SimpleNamespace(
        idname="builtin.select_box",
        operator_properties=lambda _op: SimpleNamespace(mode="SET", radius=20),
    )
    ctx_box = SimpleNamespace(
        workspace=SimpleNamespace(tools=SimpleNamespace(from_space_view3d_mode=lambda _m, create=False: tool_box))
    )
    assert addon.ui._get_circle_brush_props(ctx_box) is None
    assert addon.operators._configure_circle_select_brush(ctx_box, mode="ADD", min_radius=35) is False

    # UI guide in Edit Mode exposes Paint (+), Eraser (-), radius slider, Clear, Mirror L/R, Cancel
    body_edit = MagicMock(type="MESH", mode="EDIT")
    body_edit.data.is_editmode = False
    body_edit.data.vertices = [SimpleNamespace(select=(i < 24)) for i in range(60)]
    body_edit.data.polygons = []
    settings_edit = SimpleNamespace(
        body_object=body_edit,
        ui_language="ZH",
        is_running=False,
        soft_items=[],
        auto_cage_region="AUTO_ALL",
        body_edit_purpose="SOFT_REFINE",
        selection_region_name="Bust",
    )
    ctx_edit.scene.nedo_settings = settings_edit
    layout = MagicMock()
    box = layout.box.return_value
    box.row.return_value.operator.side_effect = lambda _name, **kw: SimpleNamespace()
    addon.ui._draw_manual_selection_guide(layout, ctx_edit, settings_edit)
    op_ids = [c.args[0] for c in box.row.return_value.operator.call_args_list]
    assert "nedo.set_selection_brush" in op_ids
    assert "nedo.clear_body_selection" in op_ids
    assert "nedo.mirror_body_selection" in op_ids
    assert "nedo.cancel_body_edit" in op_ids
    prop_names = [c.args[1] for c in box.row.return_value.prop.call_args_list]
    assert "selection_brush_radius" in prop_names
    sub_calls = [c for c in box.row.return_value.operator.call_args_list if c.args[0] == "nedo.set_selection_brush"]
    assert len(sub_calls) == 2 and sub_calls[0].kwargs["depress"] is False and sub_calls[1].kwargs["depress"] is True

    # Global toolbar renders full-selection warning even when auto_cage_region == "AUTO_ALL",
    # and depresses NEITHER Paint (+) nor Eraser (-) when Circle Select is inactive (e.g. Box Select after Tab)
    body_all = MagicMock(type="MESH", mode="EDIT")
    body_all.data.is_editmode = False
    body_all.data.vertices = [SimpleNamespace(select=True) for _ in range(100)]
    body_all.data.polygons = [SimpleNamespace(select=True) for _ in range(50)]
    settings_all = SimpleNamespace(
        body_object=body_all,
        ui_language="ZH",
        is_running=False,
        soft_items=[],
        auto_cage_region="AUTO_ALL",
        body_edit_purpose="NONE",
        selection_region_name="Custom",
    )
    ctx_box.scene = SimpleNamespace(nedo_settings=settings_all)
    layout_box = MagicMock()
    box_b = layout_box.box.return_value
    box_b.row.return_value.operator.side_effect = lambda _name, **kw: SimpleNamespace()
    addon.ui._draw_body_selection_toolbar(layout_box, ctx_box, settings_all)
    op_ids_b = [c.args[0] for c in box_b.row.return_value.operator.call_args_list]
    assert {
        "nedo.set_selection_brush",
        "nedo.clear_body_selection",
        "nedo.mirror_body_selection",
        "nedo.cancel_body_edit",
    } <= set(op_ids_b)
    prop_names_b = [c.args[1] for c in box_b.row.return_value.prop.call_args_list]
    assert "selection_brush_radius" in prop_names_b
    brush_calls_b = [c for c in box_b.row.return_value.operator.call_args_list if c.args[0] == "nedo.set_selection_brush"]
    assert len(brush_calls_b) == 2
    assert brush_calls_b[0].kwargs["depress"] is False and brush_calls_b[1].kwargs["depress"] is False
    warn_labels = "".join(
        c.kwargs.get("text", "") for c in box_b.box.return_value.column.return_value.label.call_args_list
    )
    assert "全选" in warn_labels and "清空选区" in warn_labels

    # Active family key & superseded soft-slot pruning (refining Bust preserves Glutes)
    assert addon.operators._soft_region_family_key("NeDO_Soft_Bust_L") == "Bust"
    assert addon.operators._soft_region_family_key("NeDO_Cage_NeDO_Sel_Glutes_R") == "Glutes"

    class _VGroups(dict):
        def __contains__(self, k):
            return super().__contains__(k)

    vgs = _VGroups({
        "NeDO_Soft_Bust_L": SimpleNamespace(index=0),
        "NeDO_Soft_Glutes_L": SimpleNamespace(index=1),
    })
    verts = (
        [SimpleNamespace(index=i, groups=[SimpleNamespace(group=0, weight=0.9)]) for i in range(20)]
        + [SimpleNamespace(index=20 + i, groups=[SimpleNamespace(group=1, weight=0.9)]) for i in range(20)]
    )
    body_prune = SimpleNamespace(type="MESH", vertex_groups=vgs, data=SimpleNamespace(vertices=verts))
    cage_old_bust = SimpleNamespace(name="NeDO_Cage_Bust_L", data=None)
    cage_glute = SimpleNamespace(name="NeDO_Cage_Glutes_L", data=None)
    cage_new_bust = SimpleNamespace(name="NeDO_Cage_NeDO_Sel_Bust_L", data=None)

    class _SlotList(list):
        def remove(self, idx):
            del self[idx]

    slots = _SlotList([
        SimpleNamespace(cage_obj=cage_old_bust, target_body_obj=body_prune, target_vgroup="NeDO_Soft_Bust_L"),
        SimpleNamespace(cage_obj=cage_glute, target_body_obj=body_prune, target_vgroup="NeDO_Soft_Glutes_L"),
        SimpleNamespace(cage_obj=cage_new_bust, target_body_obj=body_prune, target_vgroup="NeDO_Soft_NeDO_Sel_Bust_L"),
    ])
    s_prune = SimpleNamespace(soft_items=slots, soft_active_index=2)
    removed = addon.operators._prune_superseded_soft_slots(
        s_prune, body_prune, list(range(18)), {"NeDO_Cage_NeDO_Sel_Bust_L"}
    )
    assert removed == 1
    assert [it.cage_obj.name for it in s_prune.soft_items] == ["NeDO_Cage_Glutes_L", "NeDO_Cage_NeDO_Sel_Bust_L"]


def test_amd_status_localized_and_wrapped_without_losing_error_detail(addon):
    ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=SimpleNamespace(ui_language="ZH")))
    for msg, word in (
        ("Check AMD OpenCL Preview before submitting.", "提交前"),
        ("Checking real AMD hardware and runtime…", "正在检测"),
        ("Preview probe passed: AMD Radeon RX 6650 XT (OpenCL). No solve submitted.", "检测通过"),
        ("AMD OpenCL Preview check failed: AMD OpenCL Preview check timed out. No simulation was submitted.", "超时"),
    ):
        assert word in addon.i18n.localize_runtime_text(ctx, msg)
    text = "P0-3 pin clearance snap inverts 9 tetrahedra (max jump=3.11 mm, min volume=-3.503e-09)"
    layout = MagicMock()
    addon.ui._draw_wrapped_label(layout, text, icon="ERROR")
    lines = layout.column.return_value.label.call_args_list
    assert 2 <= len(lines) <= 4 and lines[0].kwargs["icon"] == "ERROR"
    assert " ".join(c.kwargs["text"] for c in lines) == text
    ctx.scene.nedo_settings.show_status_details = False
    layout.reset_mock()
    addon.ui._draw_wrapped_label(layout, text * 3, context=ctx)
    assert layout.column.return_value.label.call_count == 4
    ctx.scene.nedo_settings.show_status_details = True
    layout.reset_mock()
    addon.ui._draw_wrapped_label(layout, text * 3, context=ctx)
    assert layout.column.return_value.label.call_count > 4


def test_gpu_partial_recovery_retains_device_velocity():
    pytest.importorskip("wgpu")
    from worker.live_preview_worker import TinyNedoGpuSolver
    from nedo_hybrid.live_protocol import OUT_FLAG_INVERSION_RECOVERED

    m = _two_cages()
    solver = TinyNedoGpuSolver(m, backend="auto")
    try:
        def read(buf):
            return np.frombuffer(solver.queue.read_buffer(buf), np.float32).reshape(-1, 4).copy()

        split = m.cage_vert_slices[1][0]
        out = solver.step(_pose(m))
        vel = read(solver.vel_curr_buf)
        assert np.any(vel[:split, :3])
        pos = out["cage_positions"].copy()
        pos[split + 1] = np.nan
        result = solver._postprocess_readback(
            pos, np.zeros_like(vel), m.rest_pin_positions(), m.rest_positions, 0
        )
        assert result[7] & OUT_FLAG_INVERSION_RECOVERED and result[3] > 0
        after = read(solver.vel_curr_buf)
        np.testing.assert_array_equal(after[:split], vel[:split])
        assert not np.any(after[split:, :3])
        np.testing.assert_array_equal(read(solver.pos_curr_buf)[:, :3], solver.last_safe_pos)
    finally:
        solver.destroy()


@pytest.mark.skipif(not os.getenv("NEDO_SKYDIVE_JOB"), reason="Requires the local four-cage Skydive export")
def test_skydive_strict_build_and_d3d12_bounce():
    """Opt-in hardware regression. Point NEDO_SKYDIVE_JOB at the unchanged job.npz."""
    import math
    from dataclasses import replace
    from nedo_hybrid.live_protocol import DT_MODE_INTERACTIVE_CLOCK, compute_tet_min_j
    from nedo_hybrid.tet_builder import build_soft_body_tets, evaluate_attachment_targets
    from worker.live_preview_worker import TinyNedoGpuSolver

    results, base = [], []
    with np.load(os.environ["NEDO_SKYDIVE_JOB"], allow_pickle=False) as z:
        body, faces, target = z["body_frames"][0], z["body_faces"], z["soft_0_target_frames"][0]
        for i in range(4):
            prefix = f"soft_{i}_"
            w = z[prefix + "target_weights"]
            for edge in (.05, .065):
                result = build_soft_body_tets(
                    z[prefix + "cage_rest"], z[prefix + "cage_faces"], z[prefix + "pin_mask"],
                    body, faces, target, w > 0, edge_length_r=edge, min_normal_offset=.0035,
                    strict_quality=True,
                )
                pins = evaluate_attachment_targets(
                    body, result.attachment_body_ids, result.attachment_barycentric, result.attachment_offsets
                )
                np.testing.assert_allclose(result.vertices[result.pin_mask], pins, atol=1e-7, rtol=0)
                assert result.quality_stats["passed"] and result.quality_stats["min_volume"] > 1e-10
                assert len(np.unique(result.tets)) == len(result.vertices)
                bf = result.boundary_faces
                edges = np.sort(bf[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
                assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
            results.append(result)
            base.append(pins)
        blend = z["soft_0_target_weights"]
        blend = blend[blend > 0]

    for preset in ("ANATOMICAL_LAYERED", "UNIFORM"):
        cages = [PreparedLiveCage(name=f"soft_{i}", vertices=r.vertices, tets=r.tets, pin_mask=r.pin_mask,
                                 young_modulus_pa=8000., poisson_ratio=.42, density=950., soft_damping=6.,
                                 gravity_scale=1., tissue_preset=preset) for i, r in enumerate(results)]
        model = build_prepared_live_model(cages, physics_dt=1/96, substeps_per_frame=4, iterations=3)
        solver = TinyNedoGpuSolver(model, backend="d3d12")
        try:
            amplitudes = []
            for rev, kpa in enumerate((8, 6)):
                if rev:
                    solver.update_params({"young_modulus_pa": 6000.}, param_rev=rev)
                times, minima, skin = [], [], []
                for i in range(60):
                    pins = np.concatenate(base)
                    pins[:, 1] += .06 * max(0., math.sin(2 * math.pi * i / 20))
                    seq = rev * 60 + i + 1
                    pose = replace(_pose(model), frame=i+1, seq=seq, param_rev=rev,
                                   sim_time=seq/24, dt_mode=DT_MODE_INTERACTIVE_CLOCK, pin_targets=pins)
                    out = solver.step(pose)
                    times.append(out["worker_ms"])
                    pos = out["cage_positions"]
                    minima.append([compute_tet_min_j(pos, model.tets[a:b], model.tet_volume[a:b])[0]
                                   for a, b in model.cage_tet_slices])
                    assert out["min_j"] == pytest.approx(min(minima[-1]))
                    dy = pos[:, 1] - out["kin_cage_positions"][:, 1]
                    r = results[0]
                    skin.append((dy[r.skin_tets] * r.skin_weights).sum(1) * blend * 1000)
                # Maximum vertical peak-to-peak excursion of the skinned bust
                # after the first cycle, with rigid body motion subtracted.
                amplitudes.append(np.ptp(skin[20:], axis=0).max())
                print(preset, kpa, "ms", np.median(times), "minJ", np.min(minima, axis=0),
                      "recoveries", solver.recoveries_total, "mm", amplitudes[-1])
                assert solver.recoveries_total == 0 and np.min(minima) >= .20
                assert np.median(times) <= 16.
            assert amplitudes[1] > amplitudes[0] * 1.10
        finally:
            solver.destroy()


def test_per_region_refine_buttons_and_orange_hint(addon, monkeypatch):
    # 1. _collect_soft_families returns ordered unique body-eligible family keys (no cage_obj fallback)
    body_stub = SimpleNamespace(
        type="MESH",
        mode="OBJECT",
        vertex_groups={
            "NeDO_Soft_Bust_L": SimpleNamespace(index=0),
            "NeDO_Soft_Bust_R": SimpleNamespace(index=1),
            "NeDO_Soft_Glutes_L": SimpleNamespace(index=2),
            "NeDO_Soft_Glutes_R": SimpleNamespace(index=3),
            "NeDO_Soft_UpperArm_L": SimpleNamespace(index=4),
        },
    )
    other_body = SimpleNamespace(
        type="MESH",
        mode="OBJECT",
        vertex_groups={
            "NeDO_Soft_Bust_L": SimpleNamespace(index=0),
            "NeDO_Soft_Glutes_L": SimpleNamespace(index=1),
        },
    )
    settings_empty = SimpleNamespace(body_object=body_stub, soft_items=[])
    assert addon.ui._collect_soft_families(settings_empty) == []
    assert addon.ui._collect_soft_families(SimpleNamespace(body_object=None, soft_items=[])) == []

    bust_items = [
        SimpleNamespace(
            target_body_obj=body_stub,
            target_vgroup="NeDO_Soft_Bust_L",
            cage_obj=SimpleNamespace(name="NeDO_Cage_Bust_L"),
        ),
        SimpleNamespace(
            target_body_obj=body_stub,
            target_vgroup="NeDO_Soft_Bust_R",
            cage_obj=SimpleNamespace(name="NeDO_Cage_Bust_R"),
        ),
    ]
    assert addon.ui._collect_soft_families(SimpleNamespace(body_object=body_stub, soft_items=bust_items)) == ["Bust"]

    multi_items = bust_items + [
        SimpleNamespace(
            target_body_obj=body_stub,
            target_vgroup="NeDO_Soft_Glutes_L",
            cage_obj=SimpleNamespace(name="NeDO_Cage_Glutes_L"),
        ),
        SimpleNamespace(
            target_body_obj=body_stub,
            target_vgroup="NeDO_Soft_Glutes_R",
            cage_obj=SimpleNamespace(name="NeDO_Cage_Glutes_R"),
        ),
        SimpleNamespace(
            target_body_obj=body_stub,
            target_vgroup="NeDO_Soft_UpperArm_L",
            cage_obj=SimpleNamespace(name="NeDO_Cage_UpperArm_L"),
        ),
    ]
    assert addon.ui._collect_soft_families(SimpleNamespace(body_object=body_stub, soft_items=multi_items)) == [
        "Bust",
        "Glutes",
        "UpperArm",
    ]

    # B6: missing/empty or deleted target_vgroup is excluded even if cage_obj.name looks valid
    stale_items = [
        SimpleNamespace(
            target_body_obj=body_stub,
            target_vgroup="",
            cage_obj=SimpleNamespace(name="NeDO_Cage_UpperArm_L"),
        ),
        SimpleNamespace(
            target_body_obj=body_stub,
            target_vgroup="NeDO_Soft_DeletedThigh_L",
            cage_obj=SimpleNamespace(name="NeDO_Cage_Thigh_L"),
        ),
        SimpleNamespace(
            target_body_obj=other_body,
            target_vgroup="NeDO_Soft_Glutes_L",
            cage_obj=SimpleNamespace(name="NeDO_Cage_Glutes_L"),
        ),
    ]
    assert addon.ui._collect_soft_families(SimpleNamespace(body_object=body_stub, soft_items=stale_items)) == []

    # 2. _localized_family_label ZH / EN coverage + fallback
    ctx_zh = SimpleNamespace(scene=SimpleNamespace(nedo_settings=SimpleNamespace(ui_language="ZH")))
    ctx_en = SimpleNamespace(scene=SimpleNamespace(nedo_settings=SimpleNamespace(ui_language="EN")))
    for fam, zh, en in (
        ("Bust", "胸部", "Bust"),
        ("Glutes", "臀部", "Glutes"),
        ("Thigh", "大腿", "Thigh"),
        ("UpperArm", "上臂", "Upper Arm"),
        ("Abdomen", "腹部", "Abdomen"),
        ("HipPad", "HipPad", "HipPad"),
    ):
        assert addon.ui._localized_family_label(ctx_zh, fam) == zh
        assert addon.ui._localized_family_label(ctx_en, fam) == en

    # 3. _draw_refine_soft_buttons: single family, multi-family (max 2 per row), and 0 rows when ineligible
    def _capture_refine_rows(items, lang="ZH", body_obj=body_stub):
        rows: list[list[tuple[str, str, SimpleNamespace]]] = []

        class _Row:
            def __init__(self):
                self.enabled = True
                self.ops: list[tuple[str, str, SimpleNamespace]] = []

            def operator(self, op_id, text="", icon="NONE", **_kw):
                op = SimpleNamespace(region_family="")
                self.ops.append((op_id, text, op))
                return op

        class _Layout:
            def row(self, align=True):
                r = _Row()
                rows.append(r.ops)
                return r

        s = SimpleNamespace(body_object=body_obj, is_running=False, soft_items=items, ui_language=lang)
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=s))
        addon.ui._draw_refine_soft_buttons(_Layout(), ctx, s)
        return rows

    assert _capture_refine_rows(stale_items, "ZH") == []
    assert _capture_refine_rows(bust_items, "ZH", body_obj=None) == []

    rows_1 = _capture_refine_rows(bust_items, "ZH")
    assert len(rows_1) == 1 and len(rows_1[0]) == 1
    assert rows_1[0][0][0] == "nedo.load_soft_selection"
    assert rows_1[0][0][1] == "微调：胸部范围"
    assert rows_1[0][0][2].region_family == "Bust"

    rows_2_zh = _capture_refine_rows(multi_items[:4], "ZH")
    assert len(rows_2_zh) == 1 and len(rows_2_zh[0]) == 2
    assert [(text, op.region_family) for _id, text, op in rows_2_zh[0]] == [
        ("微调：胸部", "Bust"),
        ("微调：臀部", "Glutes"),
    ]

    rows_3_en = _capture_refine_rows(multi_items, "EN")
    assert [len(r) for r in rows_3_en] == [2, 1]
    assert [op.region_family for r in rows_3_en for _id, _txt, op in r] == ["Bust", "Glutes", "UpperArm"]
    assert rows_3_en[1][0][1] == "Refine: Upper Arm"

    # 4. NEDO_OT_load_soft_selection(region_family="Bust") overrides soft_active_index == 3 (Glutes_R)
    assert "region_family" in addon.operators.NEDO_OT_load_soft_selection.__annotations__

    class _VertList(list):
        def foreach_set(self, attr, vals):
            for elem, val in zip(self, vals):
                setattr(elem, attr, val)

    vgroups = {
        "NeDO_Soft_Bust_L": SimpleNamespace(index=0, name="NeDO_Soft_Bust_L"),
        "NeDO_Soft_Bust_R": SimpleNamespace(index=1, name="NeDO_Soft_Bust_R"),
        "NeDO_Soft_Glutes_L": SimpleNamespace(index=2, name="NeDO_Soft_Glutes_L"),
        "NeDO_Soft_Glutes_R": SimpleNamespace(index=3, name="NeDO_Soft_Glutes_R"),
    }
    verts = _VertList(
        [SimpleNamespace(index=i, select=False, groups=[SimpleNamespace(group=0, weight=0.8)]) for i in range(4)]
        + [SimpleNamespace(index=4 + i, select=False, groups=[SimpleNamespace(group=1, weight=0.8)]) for i in range(4)]
        + [SimpleNamespace(index=8 + i, select=False, groups=[SimpleNamespace(group=2, weight=0.8)]) for i in range(4)]
        + [SimpleNamespace(index=12 + i, select=False, groups=[SimpleNamespace(group=3, weight=0.8)]) for i in range(4)]
    )
    polys = _VertList(
        [
            SimpleNamespace(vertices=(0, 1, 2, 3), select=False),
            SimpleNamespace(vertices=(4, 5, 6, 7), select=False),
            SimpleNamespace(vertices=(8, 9, 10, 11), select=False),
            SimpleNamespace(vertices=(12, 13, 14, 15), select=False),
        ]
    )
    mesh = SimpleNamespace(vertices=verts, edges=_VertList(), polygons=polys, update=lambda: None)
    body = SimpleNamespace(
        name="BodyA",
        type="MESH",
        mode="OBJECT",
        vertex_groups=vgroups,
        data=mesh,
        hide_viewport=False,
        hide_set=lambda _v: None,
        select_set=lambda _v: None,
    )
    s_load = SimpleNamespace(
        body_object=body,
        soft_items=[
            SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L"),
            SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Bust_R"),
            SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Glutes_L"),
            SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Glutes_R"),
        ],
        soft_active_index=3,
        selection_region_name="Glutes",
        body_edit_purpose="NONE",
    )
    ctx_load = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=None)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=s_load),
    )
    monkeypatch.setattr(addon.operators, "_configure_circle_select_brush", lambda *_a, **_kw: True)
    monkeypatch.setattr(addon.operators, "suspend_helpers_for_body_edit", lambda *_a, **_kw: None)
    monkeypatch.setattr(addon.operators, "_tag_view3d_redraw", lambda: None)

    reports: list[tuple[set[str], str]] = []
    op_inst = SimpleNamespace(region_family="Bust", report=lambda lvl, msg: reports.append((lvl, msg)))
    res = addon.operators.NEDO_OT_load_soft_selection.execute(op_inst, ctx_load)
    assert res == {"FINISHED"}
    assert s_load.soft_active_index == 0
    assert s_load.selection_region_name == "Bust"
    assert s_load.body_edit_purpose == "SOFT_REFINE"
    assert [v.select for v in verts[:8]] == [True] * 8
    assert [v.select for v in verts[8:]] == [False] * 8
    assert [p.select for p in polys] == [True, True, False, False]
    assert reports and reports[-1][0] == {"INFO"}
    assert "Bust" in reports[-1][1] and "2 faces" in reports[-1][1]

    # Missing explicit region_family cancels cleanly instead of loading another region
    reports.clear()
    op_miss = SimpleNamespace(region_family="Thigh", report=lambda lvl, msg: reports.append((lvl, msg)))
    assert addon.operators.NEDO_OT_load_soft_selection.execute(op_miss, ctx_load) == {"CANCELLED"}
    assert reports and reports[-1][0] == {"WARNING"}

    # B5: two-body identical-vgroup isolation — slots owned by BodyB must never match BodyA
    body_b = SimpleNamespace(name="BodyB", type="MESH", mode="OBJECT", vertex_groups=dict(vgroups))
    s_two = SimpleNamespace(
        body_object=body,
        soft_items=[
            SimpleNamespace(target_body_obj=body_b, target_vgroup="NeDO_Soft_Bust_L"),
            SimpleNamespace(target_body_obj=body_b, target_vgroup="NeDO_Soft_Glutes_L"),
            SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L"),
        ],
        soft_active_index=1,
        selection_region_name="Keep",
        body_edit_purpose="NONE",
    )
    assert addon.ui._collect_soft_families(s_two) == ["Bust"]
    ctx_two = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=None)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=s_two),
    )
    reports.clear()
    op_glutes = SimpleNamespace(region_family="Glutes", report=lambda lvl, msg: reports.append((lvl, msg)))
    assert addon.operators.NEDO_OT_load_soft_selection.execute(op_glutes, ctx_two) == {"CANCELLED"}
    assert s_two.soft_active_index == 1 and s_two.selection_region_name == "Keep"

    op_bust = SimpleNamespace(region_family="Bust", report=lambda lvl, msg: reports.append((lvl, msg)))
    assert addon.operators.NEDO_OT_load_soft_selection.execute(op_bust, ctx_two) == {"FINISHED"}
    assert s_two.soft_active_index == 2  # BodyA's Bust slot, NOT BodyB's slot 0!

    # D2: empty/zero-weight target_vgroup cancels BEFORE mutating soft_active_index/purpose/region_name
    zero_verts = _VertList(
        [SimpleNamespace(index=i, select=False, groups=[SimpleNamespace(group=0, weight=0.05)]) for i in range(4)]
    )
    zero_mesh = SimpleNamespace(vertices=zero_verts, edges=_VertList(), polygons=_VertList(), update=lambda: None)
    zero_body = SimpleNamespace(
        name="ZeroBody",
        type="MESH",
        mode="OBJECT",
        vertex_groups={"NeDO_Soft_Bust_L": SimpleNamespace(index=0, name="NeDO_Soft_Bust_L")},
        data=zero_mesh,
        hide_viewport=False,
        hide_set=lambda _v: None,
        select_set=lambda _v: None,
    )
    s_zero = SimpleNamespace(
        body_object=zero_body,
        soft_items=[
            SimpleNamespace(target_body_obj=zero_body, target_vgroup="NeDO_Soft_Bust_L"),
            SimpleNamespace(target_body_obj=zero_body, target_vgroup="NeDO_Soft_Bust_L"),
        ],
        soft_active_index=1,
        selection_region_name="Original",
        body_edit_purpose="NONE",
    )
    ctx_zero = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=None)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=s_zero),
    )
    reports.clear()
    op_zero = SimpleNamespace(region_family="Bust", report=lambda lvl, msg: reports.append((lvl, msg)))
    assert addon.operators.NEDO_OT_load_soft_selection.execute(op_zero, ctx_zero) == {"CANCELLED"}
    assert s_zero.soft_active_index == 1
    assert s_zero.selection_region_name == "Original"
    assert s_zero.body_edit_purpose == "NONE"
    assert reports and reports[-1][0] == {"WARNING"}

    # 5. SOFT_REFINE toolbar shows orange-face explanation hint in ZH and EN; SOFT_NEW does not
    def _toolbar_labels(purpose: str, lang: str) -> str:
        body_e = MagicMock(type="MESH", mode="EDIT")
        body_e.data.is_editmode = False
        body_e.data.vertices = [SimpleNamespace(select=(i < 20)) for i in range(60)]
        body_e.data.polygons = [SimpleNamespace(select=(i < 10)) for i in range(30)]
        st = SimpleNamespace(
            body_object=body_e,
            ui_language=lang,
            is_running=False,
            soft_items=[],
            auto_cage_region="AUTO_ALL",
            body_edit_purpose=purpose,
            selection_region_name="Bust",
        )
        ctx = SimpleNamespace(
            workspace=None,
            scene=SimpleNamespace(nedo_settings=st),
        )
        layout = MagicMock()
        box = layout.box.return_value
        box.row.return_value.operator.side_effect = lambda _n, **_kw: SimpleNamespace()
        addon.ui._draw_body_selection_toolbar(layout, ctx, st)
        direct = [c.kwargs.get("text", "") for c in box.label.call_args_list]
        wrapped = [c.kwargs.get("text", "") for c in box.column.return_value.label.call_args_list]
        return " ".join(direct + wrapped)

    zh_refine = _toolbar_labels("SOFT_REFINE", "ZH")
    assert "橙色选中面" in zh_refine and "胸部" in zh_refine
    en_refine = _toolbar_labels("SOFT_REFINE", "EN")
    assert "Orange faces" in en_refine and "Bust" in en_refine
    zh_new = _toolbar_labels("SOFT_NEW", "ZH")
    assert "橙色选中面" not in zh_new


def test_softer_kpa_slider_bounds_and_presets(addon):
    import ast

    props_path = Path(__file__).resolve().parents[1] / "blender_nedo" / "properties.py"
    tree = ast.parse(props_path.read_text(encoding="utf-8"))

    def _kw_value(cls_name: str, field_name: str, kw_name: str):
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and getattr(stmt.target, "id", None) == field_name:
                        assert isinstance(stmt.annotation, ast.Call)
                        for kw in stmt.annotation.keywords:
                            if kw.arg == kw_name:
                                return ast.literal_eval(kw.value)
        raise AssertionError(f"Missing {cls_name}.{field_name}({kw_name}=...)")

    assert addon.properties._SOFT_KPA_MIN == pytest.approx(1.0)
    assert _kw_value("NedoSoftItem", "young_modulus_kpa", "soft_min") == pytest.approx(1.0)
    assert _kw_value("NedoSoftItem", "young_modulus_kpa", "step") == 20
    assert _kw_value("NedoSceneSettings", "auto_cage_young_kpa", "soft_min") == pytest.approx(1.0)
    assert _kw_value("NedoSceneSettings", "auto_cage_young_kpa", "step") == 20
    assert _kw_value("NedoSceneSettings", "auto_cage_young_kpa", "default") == pytest.approx(8.0)
    assert _kw_value("NedoSceneSettings", "global_poisson", "default") == pytest.approx(0.42)

    assert addon.properties.SOFT_PRESETS["SOFT_2KPA"]["young_modulus"] == pytest.approx(2000.0)
    assert addon.properties.SOFT_PRESETS["SOFT_4KPA"]["young_modulus"] == pytest.approx(4000.0)
    assert addon.properties.SOFT_PRESETS["MEDIUM_8KPA"]["young_modulus"] == pytest.approx(8000.0)

    expected_order = ["FIRM_13KPA", "MEDIUM_8KPA", "SOFT_4KPA", "FIRM_15KPA", "CUSTOM", "SOFT_2KPA"]
    for lang in ("ZH", "EN"):
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=SimpleNamespace(ui_language=lang)))
        assert [it[0] for it in addon.i18n.get_enum_items("auto_cage_preset", ctx)] == expected_order
        assert [it[0] for it in addon.i18n.get_enum_items("soft_preset", ctx)] == expected_order
        assert "2-4 kPa" in addon.i18n.tr(ctx, "soft_kpa_hint")


def test_motion_sample_twist_and_jog_accelerations_and_loop_continuity(addon):
    import math

    sample_fn = addon.express_tools._motion_sample
    dt = 1.0 / 24.0
    g = 9.80665
    n_frames = 120

    def _eval(preset: str) -> np.ndarray:
        return np.asarray([sample_fn(preset, i / float(n_frames - 1)) for i in range(n_frames)], dtype=np.float64)

    for preset in ("BOUNCE", "TWIST", "JOG"):
        arr = _eval(preset)
        assert arr.shape == (n_frames, 4)
        np.testing.assert_allclose(arr[0], 0.0, atol=1e-9)
        np.testing.assert_allclose(arr[-1], 0.0, atol=1e-9)
        # Seamless loop boundary (zero/tiny teleport impulse between frame 120 -> frame 2)
        seam_acc = np.abs(arr[1] - 2.0 * arr[0] + arr[-2]) / (dt * dt)
        assert seam_acc[0] / g < 0.05 and seam_acc[1] / g < 0.05 and (0.12 * seam_acc[3]) / g < 0.05

    bounce = _eval("BOUNCE")
    bounce_ddz = np.diff(bounce[:, 1], n=2) / (dt * dt) / g
    assert float(bounce[:, 1].max()) >= 0.10
    assert 0.90 <= float(bounce_ddz.max()) <= 1.80

    twist = _eval("TWIST")
    twist_ddyaw = np.diff(twist[:, 3], n=2) / (dt * dt)
    chest_tangential_g = float(np.max(np.abs(0.12 * twist_ddyaw)) / g)
    assert float(np.max(np.abs(twist[:, 3]))) >= math.radians(34.0)
    assert float(np.max(np.abs(twist[:, 0]))) >= 0.020
    assert 0.55 <= chest_tangential_g <= 1.35

    jog = _eval("JOG")
    jog_ddz = np.diff(jog[:, 1], n=2) / (dt * dt) / g
    assert float(jog[:, 1].max() - jog[:, 1].min()) >= 0.070
    assert float(np.max(np.abs(jog[:, 0]))) >= 0.015
    assert float(np.max(np.abs(jog[:, 2]))) >= math.radians(3.5)
    assert 0.95 <= float(jog_ddz.max()) <= 1.75
    assert float(jog_ddz.max()) > float(-jog_ddz.min())

    # B4: duration-aware scaling keeps peak accelerations bounded (<= 1.65 g) across shorter/higher-FPS ranges
    for nf, fps in ((60, 24.0), (60, 30.0), (60, 60.0), (120, 30.0)):
        dt_c = 1.0 / fps
        dur_s = (nf - 1) / fps
        for preset in ("BOUNCE", "TWIST", "JOG"):
            arr_c = np.asarray(
                [sample_fn(preset, i / float(nf - 1), duration_s=dur_s) for i in range(nf)],
                dtype=np.float64,
            )
            np.testing.assert_allclose(arr_c[0], 0.0, atol=1e-9)
            np.testing.assert_allclose(arr_c[-1], 0.0, atol=1e-9)
            dd = np.diff(arr_c, n=2, axis=0) / (dt_c * dt_c) / g
            peak_lin_g = float(np.max(np.abs(dd[:, :2])))
            peak_tan_g = float(np.max(np.abs(0.12 * dd[:, 3])))
            assert max(peak_lin_g, peak_tan_g) <= 1.65, f"{preset} {nf}f@{fps}fps exceeded 1.65g"
            assert max(peak_lin_g, peak_tan_g) >= 0.25, f"{preset} {nf}f@{fps}fps too weak"


def test_preflight_issues_wrapped_no_truncation_and_express_recess_and_feather_default(addon, monkeypatch):
    """Regression checks for wrapped preflight warnings, BUST_AUTO recess preservation, and feather_rings==4."""
    import ast
    import inspect
    import json

    # 1. _draw_preflight_issues MUST use _draw_wrapped_label (never single-line truncating warnings/errors)
    issues_payload = [
        {
            "code": "MMD_AUTOEXEC_DISABLED",
            "severity": "warning",
            "message": "MMD autoexec disabled",
            "target": "Body xiaoyu",
            "can_auto_fix": False,
        },
        {
            "code": "BODY_SHAPE_KEYS_OVERRIDE",
            "severity": "warning",
            "message": "Shape keys override active",
            "target": "Body xiaoyu",
            "can_auto_fix": False,
        },
        {
            "code": "PROXY_MISSING",
            "severity": "error",
            "message": "Proxy collider missing",
            "target": "Body xiaoyu",
            "can_auto_fix": True,
            "fix_op": "nedo.fix_preflight_issue",
            "fix_label_key": "fix_rebuild_proxy",
        },
    ]
    orig_wrapped = addon.ui._draw_wrapped_label
    for lang in ("ZH", "EN"):
        wrapped_calls = []

        def _spy_wrapped(layout_arg, text, width=38, icon="NONE", *, context=None):
            wrapped_calls.append((text, width, icon))
            return orig_wrapped(layout_arg, text, width=width, icon=icon, context=context)

        monkeypatch.setattr(addon.ui, "_draw_wrapped_label", _spy_wrapped)
        st = SimpleNamespace(
            ui_language=lang,
            last_preflight_issues_json=json.dumps(issues_payload),
        )
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st))
        layout = MagicMock()
        box = layout.box.return_value
        col_i = box.column.return_value
        col_i.row.return_value.operator.side_effect = lambda _n, **_kw: SimpleNamespace()

        addon.ui._draw_preflight_issues(layout, ctx, st)

        # Header + all 3 issues must flow through _draw_wrapped_label(width=34); zero direct box.label calls!
        assert len(wrapped_calls) == 4
        assert all(w == 34 for _txt, w, _ic in wrapped_calls)
        assert box.label.call_count == 0
        # Full localized text for both warnings + target must appear without ellipsis truncation
        all_wrapped_texts = [t for t, _w, _ic in wrapped_calls]
        assert any("(Body xiaoyu)" in t and addon.i18n.tr(ctx, "issue_MMD_AUTOEXEC_DISABLED") in t for t in all_wrapped_texts)
        assert any("(Body xiaoyu)" in t and addon.i18n.tr(ctx, "issue_BODY_SHAPE_KEYS_OVERRIDE") in t for t in all_wrapped_texts)
        # Fix button placed on its own row under the wrapped issue label (not sharing row with label)
        fix_ops = [c.args[0] for c in col_i.row.return_value.operator.call_args_list]
        assert fix_ops == ["nedo.fix_preflight_issue"]
        assert col_i.row.return_value.label.call_count == 0
    monkeypatch.setattr(addon.ui, "_draw_wrapped_label", orig_wrapped)

    # 2. NEDO_OT_express_prepare temporarily uses FOOTPRINT_REMESH for BUST_AUTO (avoiding sternum
    #    spillover) and restores settings.recess_mode in finally:, while keeping MONOTONIC_REMESH for AUTO_ALL
    body_obj = SimpleNamespace(
        name="TestBody",
        type="MESH",
        mode="OBJECT",
        data=SimpleNamespace(vertices=[SimpleNamespace(index=i) for i in range(24)]),
    )
    for region_mode, init_mode, expected_during in (
        ("BUST_AUTO", "MONOTONIC_REMESH", "FOOTPRINT_REMESH"),
        ("AUTO_ALL", "MONOTONIC_REMESH", "MONOTONIC_REMESH"),
        ("BUST_AUTO", "RADIAL_NORMAL", "RADIAL_NORMAL"),
    ):
        seen_recess = []
        st_exp = SimpleNamespace(
            body_object=body_obj,
            proxy_collider=None,
            cloth_items=[],
            soft_items=[],
            auto_cage_region=region_mode,
            auto_cage_rebuild_proxy=True,
            auto_cage_tissue_preset="UNIFORM",
            recess_mode=init_mode,
            execution_mode="LOCAL_SOLVE",
            normalization_mode="DUAL_DOMAIN",
            last_preflight_ok=False,
            last_preflight_summary="",
            last_report_json="",
            status_text="",
        )
        ctx_exp = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st_exp))
        monkeypatch.setattr(addon.operators, "ensure_object_mode", lambda _c, _objs: None)
        monkeypatch.setattr(
            addon.operators,
            "auto_build_soft_cages",
            lambda _c, s: (seen_recess.append(str(s.recess_mode)), {"cages": [{"name": "NeDO_Cage_Bust_L"}]})[1],
        )
        monkeypatch.setattr(addon.operators, "get_addon_preferences", lambda _c: None)
        monkeypatch.setattr(addon.operators, "run_preflight_structured", lambda _c, _s, deep=False: [])
        monkeypatch.setattr(addon.operators, "_tag_view3d_redraw", lambda: None)

        op = SimpleNamespace(bl_idname="nedo.express_prepare", report=lambda _lvl, _msg: None)
        ret = addon.operators.NEDO_OT_express_prepare.execute(op, ctx_exp)
        assert ret == {"FINISHED"}
        assert seen_recess == [expected_during]
        assert st_exp.recess_mode == init_mode

    # 3. build_soft_region_from_vertices default feather_rings MUST be 4
    sig_sel = inspect.signature(addon.soft_cage_builder.build_soft_region_from_vertices)
    assert sig_sel.parameters["feather_rings"].default == 4


def test_soft_cage_diagnostics_p1_rotated_overlap_shapekeys_and_feather_bounds(addon, monkeypatch):
    """Regression checks for Astra Round-1 P1-05, P1-06, P1-07, and P1-13 in soft_cage_builder."""
    sc = addon.soft_cage_builder

    # P1-13: build_soft_region_from_vertices rejects feather_rings outside [0, 16] or non-int/bool
    body_fr = SimpleNamespace(
        name="Body",
        type="MESH",
        mode="OBJECT",
        data=SimpleNamespace(vertices=[SimpleNamespace(index=i) for i in range(20)]),
    )
    st_fr = SimpleNamespace(body_object=body_fr)
    monkeypatch.setattr(sc, "ensure_object_mode", lambda _c, _o: None)
    for bad_fr in (-1, 17, 100, True, False, 2.5):
        with pytest.raises(ValueError, match="feather_rings"):
            sc.build_soft_region_from_vertices(None, st_fr, list(range(16)), feather_rings=bad_fr)

    # P1-06 + B05: _eval_mesh_coords_readonly rejects absolute shape keys EVEN when show_only_shape_key=True
    for show_only in (False, True):
        abs_sk = SimpleNamespace(use_relative=False, key_blocks=[SimpleNamespace(data=SimpleNamespace())])
        abs_body = SimpleNamespace(
            type="MESH",
            show_only_shape_key=show_only,
            active_shape_key_index=0,
            data=SimpleNamespace(vertices=[SimpleNamespace()] * 4, shape_keys=abs_sk),
        )
        with pytest.raises(ValueError, match="Absolute shape-key"):
            sc._eval_mesh_coords_readonly(abs_body)

    # P1-05 + P1-07: rotated centroid fallback without double-rotation & inter_cage_intersecting + 0-vert None
    class _V3:
        def __init__(self, xyz):
            self.x, self.y, self.z = float(xyz[0]), float(xyz[1]), float(xyz[2])

        def __iter__(self):
            return iter((self.x, self.y, self.z))

        @property
        def length(self):
            return (self.x * self.x + self.y * self.y + self.z * self.z) ** 0.5

        def normalized(self):
            n = self.length or 1.0
            return _V3((self.x / n, self.y / n, self.z / n))

        def normalize(self):
            n = self.length or 1.0
            self.x /= n
            self.y /= n
            self.z /= n
            return self

        def dot(self, o):
            return self.x * o.x + self.y * o.y + self.z * o.z

        def cross(self, o):
            return _V3((self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x))

        def __add__(self, o):
            return _V3((self.x + o.x, self.y + o.y, self.z + o.z))

        def __sub__(self, o):
            return _V3((self.x - o.x, self.y - o.y, self.z - o.z))

        def __mul__(self, s):
            return _V3((self.x * s, self.y * s, self.z * s))

    class _Mat:
        def __init__(self, arr):
            self._m = np.asarray(arr, dtype=np.float64)

        def inverted(self):
            return _Mat(np.linalg.inv(self._m))

        def to_3x3(self):
            return _Mat(self._m[:3, :3])

        def __matmul__(self, other):
            if isinstance(other, _Mat):
                return _Mat(self._m @ other._m)
            if self._m.shape == (4, 4):
                v = self._m[:3, :3] @ np.array([other.x, other.y, other.z]) + self._m[:3, 3]
                return _V3(v)
            return _V3(self._m @ np.array([other.x, other.y, other.z]))

    class _FakeBMVert:
        def __init__(self, idx, co, normal):
            self.index = idx
            self.co = _V3(co)
            self.normal = _V3(normal)
            self.link_edges = []

    class _FakeBMVerts(list):
        def ensure_lookup_table(self):
            pass

        def index_update(self):
            pass

    class _FakeBMesh:
        def __init__(self):
            self.verts = _FakeBMVerts()

        def from_mesh(self, mesh):
            self.verts = _FakeBMVerts([_FakeBMVert(i, co, n) for i, (co, n) in enumerate(mesh.spec)])

        def normal_update(self):
            pass

        def free(self):
            pass

    # Cage rotated 90 deg around Z: cage-local X becomes body-local +Y;
    # pin verts sit at cage-local (-1, 0, 0) -> body-local (0, -1, 0) with outward normal (0, -1, 0);
    # free verts sit at cage-local (+1, 0, 0) -> body-local (0, +1, 0).
    # True body-local outward dir from pins->free is (0, +1, 0), so pin normal (0, -1, 0) has dot=-1.0 (0 front pins!).
    # If centroid fallback were double-rotated by 90 deg Z, outward dir would become (-1, 0, 0) instead!
    rot90 = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ident4 = np.eye(4, dtype=np.float64)
    cage_mesh = SimpleNamespace(
        spec=[((-0.05, 0.0, 0.0), (-0.4, -0.9, 0.0)), ((0.05, 0.0, 0.0), (0.0, 1.0, 0.0))],
    )
    partner_mesh = SimpleNamespace(
        spec=[((-0.05, 0.0, 0.0), (-0.4, -0.9, 0.0)), ((0.05, 0.0, 0.0), (0.0, 1.0, 0.0))],
    )
    empty_partner_mesh = SimpleNamespace(spec=[])

    class _FakeObj:
        def __init__(self, name, data, mw, meta=None):
            self.name = name
            self.type = "MESH"
            self.data = data
            self.matrix_world = _Mat(mw)
            self.vertex_groups = {}
            self._meta = meta or {}

        def get(self, k, default=None):
            return self._meta.get(k, default)

    body_diag = _FakeObj(
        "Body",
        SimpleNamespace(vertices=[], edges=[]),
        ident4,
    )
    # Scalar invalid metadata (42) exercises try/except TypeError guard on len(raw)
    cage_diag = _FakeObj("Cage_L", cage_mesh, rot90, meta={"nedo_outward_dir": 42})
    partner_diag = _FakeObj("Cage_R", partner_mesh, rot90)
    empty_partner = _FakeObj("Cage_Empty", empty_partner_mesh, ident4)

    monkeypatch.setattr(sc, "Vector", _V3)
    monkeypatch.setattr(sc, "_world_scale_and_up_local", lambda _b: (1.0, _V3((0.0, 0.0, 1.0))))
    monkeypatch.setattr(sc, "inspect_mesh_manifold", lambda _m: (0, 0, 4))
    monkeypatch.setattr(sc, "audit_closed_surface_quality", lambda _m, world_scale=1.0: {"min_interior_dihedral_deg": 60.0})
    monkeypatch.setattr(sc, "_is_nearly_identity", lambda m: bool(np.allclose(m._m, np.eye(4))))
    monkeypatch.setattr(sc, "ensure_outward_normals", lambda _bm: None)
    monkeypatch.setattr(sc, "_eval_mesh_coords_readonly", lambda _b: np.zeros((0, 3), dtype=np.float64))
    monkeypatch.setattr(sc, "get_vgroup_weights", lambda obj, vg: np.array([1.0, 0.0], dtype=np.float32) if vg == "Pin" and len(obj.data.spec) == 2 else np.zeros(0, dtype=np.float32))
    monkeypatch.setattr(sc.bmesh, "new", _FakeBMesh)
    # Fake BVH reporting non-empty overlap even though vertex bvh_signed_dist is +0.005 m (> 0)
    fake_bvh = SimpleNamespace(overlap=lambda _other: [(0, 0)])
    monkeypatch.setattr(sc.BVHTree, "FromBMesh", lambda _bm: fake_bvh)
    monkeypatch.setattr(sc, "bvh_signed_dist", lambda _bvh, _pt: (0.005, None, None))

    diag = sc.inspect_cage_geometry_diagnostics(body_diag, cage_diag, "NeDO_Soft_Bust_L", partner_cage=partner_diag)
    assert diag["outer_front_pin_count"] == 0
    assert diag["inter_cage_intersecting"] is True
    assert diag["min_inter_cage_gap_mm"] == pytest.approx(0.0)

    diag_empty = sc.inspect_cage_geometry_diagnostics(body_diag, cage_diag, "NeDO_Soft_Bust_L", partner_cage=empty_partner)
    assert diag_empty["inter_cage_intersecting"] is False
    assert diag_empty["mirror_symmetry_mean_mm"] is None
    assert diag_empty["mirror_symmetry_max_mm"] is None
    assert diag_empty["min_inter_cage_gap_mm"] is None

    # B06: Complete containment (empty surface overlap + negative signed distance on watertight cages)
    # MUST still report inter_cage_intersecting=True!
    contained_bvh = SimpleNamespace(overlap=lambda _other: [])
    monkeypatch.setattr(sc.BVHTree, "FromBMesh", lambda _bm: contained_bvh)
    monkeypatch.setattr(sc, "bvh_signed_dist", lambda _bvh, _pt: (-0.004, None, None))
    diag_contained = sc.inspect_cage_geometry_diagnostics(
        body_diag, cage_diag, "NeDO_Soft_Bust_L", partner_cage=partner_diag
    )
    assert diag_contained["inter_cage_intersecting"] is True
    assert diag_contained["min_inter_cage_gap_mm"] == pytest.approx(-4.0)


def test_operators_b04_b08_b09_redaction_and_rollback(addon, monkeypatch):
    """Regression checks for Astra Round-2 B04 (AMD redaction), B08 (load_soft_selection), and B09 (express_soft_only)."""
    import json

    ops = addon.operators

    # B04: NEDO_OT_check_local_env AMD branch redacts secret tokens/passwords/URL creds before reporting/storing
    st_amd = SimpleNamespace(is_running=False, last_report_json="")
    ctx_amd = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st_amd))
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _c: SimpleNamespace())
    monkeypatch.setattr(ops, "selected_local_device", lambda _p: ops.AMD_OPENCL_DEVICE)
    monkeypatch.setattr(
        ops,
        "begin_opencl_probe",
        lambda _p: (_ for _ in ()).throw(
            ValueError(
                'Auth fail https://bob:secretpw@host/x access_token=exampleCredential123 '
                'client_secret=exampleCredential123 {"password":"exampleCredential123"}'
            )
        ),
    )
    amd_reports = []
    op_amd = SimpleNamespace(
        bl_idname="nedo.check_local_env",
        report=lambda lvl, msg: amd_reports.append((lvl, msg)),
    )
    assert ops.NEDO_OT_check_local_env.execute(op_amd, ctx_amd) == {"CANCELLED"}
    amd_blob = st_amd.last_report_json + " " + " ".join(m for _, m in amd_reports)
    for leak in ("secretpw", "exampleCredential123"):
        assert leak not in amd_blob
    assert "[REDACTED]" in amd_blob

    # B08: NEDO_OT_load_soft_selection rolls back mode, visibility, selection & settings when brush config fails
    class _ElemList(list):
        def foreach_get(self, attr, out):
            for i, el in enumerate(self):
                out[i] = getattr(el, attr)

        def foreach_set(self, attr, vals):
            for el, val in zip(self, vals):
                setattr(el, attr, val)

    verts = _ElemList(
        [
            SimpleNamespace(
                index=i,
                select=(i == 0),
                groups=[SimpleNamespace(group=0, weight=0.9 if i < 4 else 0.0)],
            )
            for i in range(6)
        ]
    )
    mesh = SimpleNamespace(vertices=verts, edges=_ElemList(), polygons=_ElemList(), update=lambda: None)
    hide_state = {"val": True}
    body = SimpleNamespace(
        name="BodyB08",
        type="MESH",
        mode="OBJECT",
        data=mesh,
        vertex_groups={"NeDO_Soft_Bust_L": SimpleNamespace(index=0, name="NeDO_Soft_Bust_L")},
        hide_viewport=True,
        hide_get=lambda: hide_state["val"],
        hide_set=lambda v: hide_state.__setitem__("val", bool(v)),
        select_set=lambda _v: None,
    )
    st_b8 = SimpleNamespace(
        body_object=body,
        soft_items=[SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L")],
        soft_active_index=0,
        selection_region_name="OrigRegion",
        body_edit_purpose="NONE",
        last_report_json="",
    )
    prev_other = SimpleNamespace(name="Other", select_set=lambda _v: None)
    ctx_b8 = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[prev_other],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=prev_other)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=st_b8),
    )
    suspended_calls = []
    monkeypatch.setattr(ops, "_configure_circle_select_brush", lambda *_a, **_kw: False)
    monkeypatch.setattr(ops, "suspend_helpers_for_body_edit", lambda *_a, **_kw: suspended_calls.append(True))
    monkeypatch.setattr(ops, "restore_helpers_after_body_edit", lambda *_a, **_kw: 0)
    monkeypatch.setattr(ops, "_tag_view3d_redraw", lambda: None)
    ops.bpy.ops.object.mode_set.return_value = {"FINISHED"}

    op_b8 = SimpleNamespace(bl_idname="nedo.load_soft_selection", region_family="Bust", report=lambda _l, _m: None)
    assert ops.NEDO_OT_load_soft_selection.execute(op_b8, ctx_b8) == {"CANCELLED"}
    assert suspended_calls == []
    assert st_b8.selection_region_name == "OrigRegion"
    assert st_b8.body_edit_purpose == "NONE"
    assert body.hide_viewport is True and hide_state["val"] is True
    assert [v.select for v in verts] == [True, False, False, False, False, False]
    assert json.loads(st_b8.last_report_json)["ok"] is False

    # B09: NEDO_OT_express_soft_only restores cloth_items, cross_stitch_items & indices if preflight raises
    class _Coll(list):
        def add(self):
            item = SimpleNamespace(
                obj=None,
                preset="COTTON",
                density=0.18,
                stretch_scale=1.0,
                bending_ke=2.0e-4,
                pin_vgroup="",
                pin_release_frame=-1,
                pin_stiffness=0.0,
                pin_axes="XYZ",
                shrink_ratio=1.0,
                shrink_start_frame=1,
                shrink_end_frame=37,
                shrink_group="",
                seam_group_a="",
                seam_group_b="",
                seam_open_frame=-1,
                express_garment_type="TOP_STRAPS",
                express_pin_expand=1,
                cloth_a_index=0,
                cloth_b_index=1,
                vgroup_a="",
                vgroup_b="",
                break_frame=-1,
                stiffness=2000.0,
            )
            self.append(item)
            return item

    cloth_coll = _Coll()
    c0 = cloth_coll.add()
    c0.obj = SimpleNamespace(name="SilkDress")
    c0.preset = "SILK"
    c0.density = 0.09
    c0.pin_vgroup = "Pin"
    stitch_coll = _Coll()
    x0 = stitch_coll.add()
    x0.cloth_a_index = 0
    x0.cloth_b_index = 1
    x0.vgroup_a = "SeamA"
    x0.vgroup_b = "SeamB"
    x0.stiffness = 3500.0

    st_b9 = SimpleNamespace(
        cloth_items=cloth_coll,
        cross_stitch_items=stitch_coll,
        cloth_active_index=0,
        cross_stitch_active_index=0,
        last_report_json="",
    )
    ctx_b9 = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st_b9))
    monkeypatch.setattr(ops, "run_preflight_structured", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("pf boom")))

    op_b9 = SimpleNamespace(bl_idname="nedo.express_soft_only", report=lambda _l, _m: None)
    assert ops.NEDO_OT_express_soft_only.execute(op_b9, ctx_b9) == {"CANCELLED"}
    assert len(st_b9.cloth_items) == 1
    assert st_b9.cloth_items[0].obj.name == "SilkDress"
    assert st_b9.cloth_items[0].preset == "SILK" and st_b9.cloth_items[0].density == pytest.approx(0.09)
    assert len(st_b9.cross_stitch_items) == 1
    assert st_b9.cross_stitch_items[0].vgroup_a == "SeamA" and st_b9.cross_stitch_items[0].stiffness == pytest.approx(3500.0)
    rep_b9 = json.loads(st_b9.last_report_json)
    assert rep_b9["ok"] is False and rep_b9["restored_clothes"] == 1


def test_astra_round3_p1_03_p1_05_p2_02_operator_regressions(addon, monkeypatch):
    """Regression checks for Astra Round-3 P1-03 (5 secret cases), P1-05 (set_selection_brush), and P2-02."""
    import importlib
    import json

    ops = addon.operators
    api_mod = importlib.import_module(f"{addon.__name__}.api")

    # P1-03: shared sanitizer identity + all 5 exact Astra Round-3 credential cases in NEDO_OT_check_local_env
    assert api_mod._redact_secret_text is ops._redact_secret_text
    assert api_mod._sanitize_env_payload is ops._sanitize_env_payload

    for raw_val, forbidden in (
        ({"access_token": "sensitive-value"}, "sensitive-value"),
        ({"authorization": "Token sensitive-value"}, "sensitive-value"),
        ({"detail": '{"password":"sensitive-value"}'}, "sensitive-value"),
        ("Authorization: ApiKey sensitive-value", "sensitive-value"),
        ("Bearer abcde", "abcde"),
    ):
        sanitized = ops._sanitize_env_payload(raw_val)
        assert forbidden not in json.dumps(sanitized)

    # Exercise NEDO_OT_check_local_env on BOTH non-AMD probe_local_env AND AMD OpenCL error paths
    st_loc = SimpleNamespace(is_running=False, last_report_json="", status_text="", local_env_ready=False, local_status_text="")
    ctx_loc = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st_loc))
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _c: None)
    monkeypatch.setattr(ops, "selected_local_device", lambda _p: "CUDA")
    monkeypatch.setattr(
        ops,
        "probe_local_env",
        lambda _c: (
            False,
            "Err Authorization: ApiKey sensitive-value; Bearer abcde",
            {
                "access_token": "sensitive-value",
                "authorization": "Token sensitive-value",
                "detail": '{"password":"sensitive-value"}',
                "hdr": "Authorization: ApiKey sensitive-value",
                "tok": "Bearer abcde",
            },
        ),
    )
    loc_reports: list[tuple[set[str], str]] = []
    op_loc = SimpleNamespace(bl_idname="nedo.check_local_env", report=lambda lvl, msg: loc_reports.append((lvl, msg)))
    assert ops.NEDO_OT_check_local_env.execute(op_loc, ctx_loc) == {"CANCELLED"}
    loc_blob = st_loc.last_report_json + " " + st_loc.local_status_text + " " + " ".join(m for _, m in loc_reports)
    assert "sensitive-value" not in loc_blob
    assert "abcde" not in loc_blob

    st_amd = SimpleNamespace(is_running=False, last_report_json="", status_text="")
    ctx_amd = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st_amd))
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _c: SimpleNamespace())
    monkeypatch.setattr(ops, "selected_local_device", lambda _p: ops.AMD_OPENCL_DEVICE)
    monkeypatch.setattr(
        ops,
        "begin_opencl_probe",
        lambda _p: (_ for _ in ()).throw(
            RuntimeError(
                '{"access_token":"sensitive-value","authorization":"Token sensitive-value",'
                '"detail":"{\\"password\\":\\"sensitive-value\\"}"} Authorization: ApiKey sensitive-value Bearer abcde'
            )
        ),
    )
    amd_reports: list[tuple[set[str], str]] = []
    op_amd = SimpleNamespace(bl_idname="nedo.check_local_env", report=lambda lvl, msg: amd_reports.append((lvl, msg)))
    assert ops.NEDO_OT_check_local_env.execute(op_amd, ctx_amd) == {"CANCELLED"}
    amd_blob = st_amd.last_report_json + " " + " ".join(m for _, m in amd_reports)
    assert "sensitive-value" not in amd_blob
    assert "abcde" not in amd_blob

    # P1-05 Case A: NEDO_OT_set_selection_brush restores prior object selection & active object if mode_set(EDIT) returns CANCELLED
    class _ObjStub:
        def __init__(self, name, *, obj_type="MESH", mode="OBJECT", selected=False, data=None):
            self.name = name
            self.type = obj_type
            self.mode = mode
            self.selected = selected
            self.data = data

        def select_set(self, val):
            self.selected = bool(val)

    class _ElemList(list):
        def foreach_get(self, attr, out):
            for i, el in enumerate(self):
                out[i] = getattr(el, attr)

        def foreach_set(self, attr, vals):
            for el, val in zip(self, vals):
                setattr(el, attr, val)

    verts_a = _ElemList([SimpleNamespace(select=(i == 1)) for i in range(4)])
    mesh_a = SimpleNamespace(vertices=verts_a, edges=_ElemList(), polygons=_ElemList(), update=lambda: None)
    body_a = _ObjStub("BodyBrushA", mode="OBJECT", selected=False, data=mesh_a)
    other_a = _ObjStub("OtherSelected", mode="OBJECT", selected=True)
    st_a = SimpleNamespace(body_object=body_a, last_report_json="")
    ctx_a = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[other_a],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=other_a)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=st_a),
    )
    monkeypatch.setattr(ops, "_tag_view3d_redraw", lambda: None)
    monkeypatch.setattr(ops.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"CANCELLED"}, raising=False)

    op_brush_a = SimpleNamespace(bl_idname="nedo.set_selection_brush", mode="ADD", report=lambda _l, _m: None)
    assert ops.NEDO_OT_set_selection_brush.execute(op_brush_a, ctx_a) == {"CANCELLED"}
    assert ctx_a.view_layer.objects.active is other_a
    assert other_a.selected is True
    assert body_a.selected is False

    # P1-05 Case B: mid-suspension exception calls restore_helpers_after_body_edit and restores mode/selection/active
    verts_b = _ElemList([SimpleNamespace(select=(i == 0)) for i in range(4)])
    mesh_b = SimpleNamespace(vertices=verts_b, edges=_ElemList(), polygons=_ElemList(), update=lambda: None)
    body_b = _ObjStub("BodyBrushB", mode="OBJECT", selected=False, data=mesh_b)
    other_b = _ObjStub("OtherB", mode="OBJECT", selected=True)
    st_b = SimpleNamespace(body_object=body_b, last_report_json="")
    ctx_b = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[other_b],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=other_b)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=st_b),
    )
    helpers_restored: list[bool] = []

    def _mode_set_b(*, mode="OBJECT"):
        body_b.mode = mode
        return {"FINISHED"}

    monkeypatch.setattr(ops.bpy.ops.object, "mode_set", _mode_set_b, raising=False)
    monkeypatch.setattr(ops, "_configure_circle_select_brush", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        ops,
        "suspend_helpers_for_body_edit",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("mid-suspend boom")),
    )
    monkeypatch.setattr(ops, "restore_helpers_after_body_edit", lambda *_a, **_kw: helpers_restored.append(True))

    op_brush_b = SimpleNamespace(bl_idname="nedo.set_selection_brush", mode="SUB", report=lambda _l, _m: None)
    assert ops.NEDO_OT_set_selection_brush.execute(op_brush_b, ctx_b) == {"CANCELLED"}
    assert helpers_restored == [True]
    assert body_b.mode == "OBJECT"
    assert ctx_b.view_layer.objects.active is other_b
    assert other_b.selected is True
    assert body_b.selected is False
    assert [v.select for v in verts_b] == [True, False, False, False]

    # P2-02: _restore_collection_items keeps restoring remaining attributes, slots & active_index if one setattr fails
    class _PartialReadOnlyItem:
        def __init__(self):
            object.__setattr__(self, "good_a", "")
            object.__setattr__(self, "bad_attr", "locked")
            object.__setattr__(self, "good_b", 0.0)

        def __setattr__(self, name, value):
            if name == "bad_attr":
                raise RuntimeError("read-only RNA attr")
            object.__setattr__(self, name, value)

    class _PartialColl(list):
        def add(self):
            it = _PartialReadOnlyItem()
            self.append(it)
            return it

    coll = _PartialColl()
    ops._restore_collection_items(
        coll,
        [
            [("good_a", "first"), ("bad_attr", "ignored"), ("good_b", 1.5)],
            [("good_a", "second"), ("bad_attr", "ignored2"), ("good_b", 2.5)],
        ],
    )
    assert len(coll) == 2
    assert coll[0].good_a == "first" and coll[0].good_b == pytest.approx(1.5)
    assert coll[1].good_a == "second" and coll[1].good_b == pytest.approx(2.5)


def test_astra_round4_p1_03_secret_edge_cases_and_probe_exception(addon, monkeypatch):
    """Regression checks for Astra Round-4 P1-03: empty-user URL, full Cookie/Set-Cookie & quoted Auth headers, throwing probe."""
    import json

    ops = addon.operators

    for raw_text in (
        "redis://:sensitive-value@localhost:6379/0",
        "Cookie: theme=dark; sid=sensitive-value",
        "Set-Cookie: theme=dark; sid=sensitive-value; HttpOnly",
        'Authorization: ApiKey "sensitive-value"',
        'Proxy-Authorization: Token "sensitive-value"',
    ):
        redacted = ops._redact_secret_text(raw_text)
        assert "sensitive-value" not in redacted, f"Leaked in _redact_secret_text({raw_text!r}) -> {redacted!r}"
        assert "[REDACTED]" in redacted
        sanitized = ops._sanitize_env_payload({"msg": raw_text})
        assert "sensitive-value" not in json.dumps(sanitized)

    # Non-AMD NEDO_OT_check_local_env catches throwing probe_local_env, redacts error, stores report & returns CANCELLED
    st = SimpleNamespace(is_running=False, last_report_json="", status_text="", local_env_ready=True, local_status_text="")
    ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st))
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _c: None)
    monkeypatch.setattr(ops, "selected_local_device", lambda _p: "CUDA")
    monkeypatch.setattr(
        ops,
        "probe_local_env",
        lambda _c: (_ for _ in ()).throw(
            RuntimeError(
                'redis://:sensitive-value@localhost:6379/0\n'
                'Cookie: theme=dark; sid=sensitive-value\n'
                'Authorization: ApiKey "sensitive-value"'
            )
        ),
    )
    reports: list[tuple[set[str], str]] = []
    op = SimpleNamespace(bl_idname="nedo.check_local_env", report=lambda lvl, msg: reports.append((lvl, msg)))
    assert ops.NEDO_OT_check_local_env.execute(op, ctx) == {"CANCELLED"}
    parsed = json.loads(st.last_report_json)
    assert parsed["ok"] is False
    blob = st.last_report_json + " " + st.local_status_text + " " + " ".join(m for _, m in reports)
    assert "sensitive-value" not in blob
    assert "[REDACTED]" in blob


def test_astra_round5_p1_03_p1_05_quoted_redaction_idempotency_and_load_soft_flush(addon, monkeypatch):
    """Regression checks for Astra Round-5 P1-03 (quoted delimiter redaction + idempotency) and P1-05 (load_soft_selection flush)."""
    ops = addon.operators

    # P1-03: Apostrophes inside double-quoted JSON & dict-literal headers must redact cleanly without leaking
    r_apos = ops._redact_secret_text('Probe failed: {"password":"don\'t-share-this"}')
    assert "don't-share-this" not in r_apos and "[REDACTED]" in r_apos and r_apos.startswith("Probe failed: ")
    assert ops._redact_secret_text(r_apos) == r_apos
    r_dict = ops._redact_secret_text("headers={'Authorization': 'ApiKey \"sensitive-value\"'}")
    assert "sensitive-value" not in r_dict and "[REDACTED]" in r_dict
    assert ops._redact_secret_text(r_dict) == r_dict

    # Strict idempotency across repeated redaction passes for all Round-3/4/5 patterns
    for sample in (
        'Probe failed: {"password":"don\'t-share-this"}',
        "headers={'Authorization': 'ApiKey \"sensitive-value\"'}",
        "redis://:sensitive-value@localhost:6379/0",
        "Cookie: theme=dark; sid=sensitive-value",
        'Authorization: ApiKey "sensitive-value"',
        "Bearer abcde",
    ):
        once = ops._redact_secret_text(sample)
        twice = ops._redact_secret_text(once)
        assert "don't-share-this" not in once
        assert "sensitive-value" not in once
        assert "abcde" not in once
        assert once == twice, f"Non-idempotent redaction: {once!r} != {twice!r}"

    # P1-05: NEDO_OT_load_soft_selection flushes Edit Mode to Object Mode BEFORE scanning weights & restores mode on empty
    class _ElemList(list):
        def foreach_get(self, attr, out):
            for i, el in enumerate(self):
                out[i] = getattr(el, attr)

        def foreach_set(self, attr, vals):
            for el, val in zip(self, vals):
                setattr(el, attr, val)

    def _run_load_from_edit(*, flush_weights: bool):
        verts = _ElemList([SimpleNamespace(index=i, select=False, groups=[]) for i in range(6)])
        mesh = SimpleNamespace(vertices=verts, edges=_ElemList(), polygons=_ElemList(), update=lambda: None)
        body = SimpleNamespace(
            name="BodyFlush",
            type="MESH",
            mode="EDIT",
            data=mesh,
            vertex_groups={"NeDO_Soft_Bust_L": SimpleNamespace(index=0, name="NeDO_Soft_Bust_L")},
            hide_viewport=False,
            hide_get=lambda: False,
            hide_set=lambda _v: None,
            select_set=lambda _v: None,
        )
        st = SimpleNamespace(
            body_object=body,
            soft_items=[SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L")],
            soft_active_index=0,
            selection_region_name="Orig",
            body_edit_purpose="NONE",
            last_report_json="",
        )
        ctx = SimpleNamespace(
            mode="EDIT_MESH",
            selected_objects=[body],
            view_layer=SimpleNamespace(objects=SimpleNamespace(active=body)),
            tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
            scene=SimpleNamespace(nedo_settings=st),
        )

        def _mode_set(*, mode="OBJECT"):
            if mode == "OBJECT" and body.mode == "EDIT" and flush_weights:
                for i in range(4):
                    verts[i].groups = [SimpleNamespace(group=0, weight=0.9)]
            body.mode = mode
            ctx.mode = "EDIT_MESH" if mode == "EDIT" else mode
            return {"FINISHED"}

        monkeypatch.setattr(ops.bpy.ops.object, "mode_set", _mode_set, raising=False)
        monkeypatch.setattr(ops, "_configure_circle_select_brush", lambda *_a, **_kw: True)
        monkeypatch.setattr(ops, "suspend_helpers_for_body_edit", lambda *_a, **_kw: None)
        monkeypatch.setattr(ops, "_tag_view3d_redraw", lambda: None)

        op = SimpleNamespace(bl_idname="nedo.load_soft_selection", region_family="Bust", report=lambda _l, _m: None)
        ret = ops.NEDO_OT_load_soft_selection.execute(op, ctx)
        return ret, body, verts, st

    # When Edit->Object flush exposes weights on verts 0..3, load_soft_selection succeeds and selects them
    ret_ok, body_ok, verts_ok, st_ok = _run_load_from_edit(flush_weights=True)
    assert ret_ok == {"FINISHED"}
    assert [v.index for v in verts_ok if v.select] == [0, 1, 2, 3]
    assert body_ok.mode == "EDIT"

    # When flushed weights are still empty, load_soft_selection cancels AND restores EDIT mode cleanly
    ret_empty, body_empty, _verts_empty, st_empty = _run_load_from_edit(flush_weights=False)
    assert ret_empty == {"CANCELLED"}
    assert body_empty.mode == "EDIT"
    assert st_empty.selection_region_name == "Orig"


def test_astra_round6_p1_03_p2_01_structural_json_redaction_and_context_modes(addon):
    """Regression checks for Astra Round-6 P1-03, P2-01 (structural JSON decoding) and expanded _CONTEXT_MODE_TO_MODE_SET."""
    import json

    ops = addon.operators

    # 1. Whole-string JSON remains valid JSON after redaction (P2-01)
    raw_whole = '{"message":"Authorization: Bearer abc","ok":true}'
    red_whole = ops._redact_secret_text(raw_whole)
    parsed = json.loads(red_whole)
    assert parsed["ok"] is True
    assert "Bearer abc" not in parsed["message"]
    assert "[REDACTED]" in parsed["message"]
    assert ops._redact_secret_text(red_whole) == red_whole

    # 2. Embedded numeric JSON secret & escaped embedded JSON with escaped quote inside value (P1-03)
    raw_num = 'Probe failed: {"password":123456}'
    red_num = ops._redact_secret_text(raw_num)
    assert "123456" not in red_num
    assert ops._redact_secret_text(red_num) == red_num

    raw_esc = r'Probe failed: {\"password\":\"abc\\\"sensitive-tail\"}'
    red_esc = ops._redact_secret_text(raw_esc)
    assert "sensitive-tail" not in red_esc and "abc" not in red_esc
    assert ops._redact_secret_text(red_esc) == red_esc

    # 3. Full Round-3..6 regression matrix + strict 2x idempotency
    for raw, leaks in (
        (raw_esc, ("sensitive-tail", "abc")),
        (raw_num, ("123456",)),
        (raw_whole, ("Bearer abc",)),
        ('Probe failed: {"password":"don\'t-share-this"}', ("don't-share-this",)),
        ("headers={'Authorization': 'ApiKey \"sensitive-value\"'}", ("sensitive-value",)),
        ("redis://:sensitive-value@localhost:6379/0", ("sensitive-value",)),
        ("Cookie: theme=dark; sid=sensitive-value", ("sensitive-value",)),
        ('Authorization: ApiKey "sensitive-value"', ("sensitive-value",)),
        ("Bearer abcde", ("abcde",)),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in {once!r}"
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # 4. Expanded _CONTEXT_MODE_TO_MODE_SET covers curves & grease-pencil modes
    cmap = ops._CONTEXT_MODE_TO_MODE_SET
    for mode_key in ("SCULPT_CURVES", "EDIT_CURVES", "EDIT_ARMATURE", "POSE", "PARTICLE", "EDIT_GREASE_PENCIL"):
        assert mode_key in cmap


def test_astra_round7_p1_03_p1_06_p2_02_context_redaction_key_sanitization_and_redos(addon):
    """Regression checks for Astra Round-7 P1-03a, P1-03b, P1-06 (ReDoS), and P2-02 (2x idempotency)."""
    import json
    import time

    ops = addon.operators

    # 1. P1-03a: Sensitive key preceding JSON array/object + Cookie header with bracketed value
    for raw, leak in (
        ("password=[123456]", "123456"),
        ('password=["example-secret"]', "example-secret"),
        ("Cookie: prefs=[1]; sid=example-secret", "example-secret"),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        assert leak not in once, f"Leaked {leak!r} in {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # 2. P1-03b: Dict key sanitization + collision preservation
    san_single = ops._sanitize_env_payload({"https://alice:example-secret@example.test": "timeout"})
    assert "example-secret" not in json.dumps(san_single)
    assert list(san_single.keys()) == ["https://[REDACTED]@example.test"]
    assert list(san_single.values()) == ["timeout"]

    san_collide = ops._sanitize_env_payload(
        {
            "https://alice:secret1@example.test": "t1",
            "https://bob:secret2@example.test": "t2",
        }
    )
    assert "secret1" not in json.dumps(san_collide)
    assert "secret2" not in json.dumps(san_collide)
    assert len(san_collide) == 2
    assert set(san_collide.values()) == {"t1", "t2"}

    # Whole-string JSON with sensitive URL inside dict key also redacted cleanly
    json_key_raw = '{"https://alice:example-secret@example.test":"timeout"}'
    json_key_red = ops._redact_secret_text(json_key_raw)
    assert "example-secret" not in json_key_red
    assert json.loads(json_key_red) == {"https://[REDACTED]@example.test": "timeout"}

    # 3. P2-02: Malformed JSON becoming valid after pass 1 is still strictly 2x idempotent
    malformed = 'Probe failed: {"password": abc, "ok": true}'
    m1 = ops._redact_secret_text(malformed)
    m2 = ops._redact_secret_text(m1)
    assert "abc" not in m1
    assert m1 == m2, f"Non-idempotent malformed JSON: {m1!r} != {m2!r}"

    # 4. P1-06: ReDoS linear-time verification on 4000 trailing backslashes (< 50 ms typical, < 0.25 s ceiling)
    evil = '{\\"password\\":\\"' + "\\" * 4000
    t0 = time.perf_counter()
    res_evil = ops._redact_secret_text(evil)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"Potential ReDoS regression: {elapsed:.3f}s on 4000 backslashes"
    assert isinstance(res_evil, str)


def test_astra_round8_p1_03_brace_cookie_quoted_brackets_and_convergence_idempotency(addon):
    """Regression checks for Astra Round-8 P1-03a, P1-03b, P2-02, and P2-04."""
    import time

    ops = addon.operators

    for raw, leaks in (
        ("Cookie: prefs={}; sid=example-secret", ("example-secret",)),
        ('password="prefix[1]example-secret"', ("example-secret",)),
        ('{"api key": "demo", "token": "\\q password=[1]"}', ("demo",)),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in _redact_secret_text({raw!r}) -> {once!r}"
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # Linear-time scanning on repeated unmatched braces/brackets (P2-04)
    t0 = time.perf_counter()
    _ = ops._redact_secret_text("{" * 4000 + "[" * 4000)
    assert (time.perf_counter() - t0) < 0.25


def test_astra_round9_p1_03_cli_headers_flags_budget_fail_closed_and_url_speed(addon):
    """Regression checks for Astra Round-9 P1-03a, P1-03b, P1-03c (fail-closed budget), and P2-04 (URL O(N))."""
    import time

    ops = addon.operators

    # 1. P1-03a: Quoted CLI headers (single & double quotes) with braces inside Cookie value
    for raw in (
        "curl -H 'Cookie: prefs={}; sid=example-secret'",
        'curl -H "Cookie: prefs={}; sid=example-secret"',
        "curl -H 'Authorization: ApiKey \"example-secret\"'",
        'curl -H "Authorization: ApiKey example-secret"',
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        assert "example-secret" not in once, f"Leaked in {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # 2. P1-03b: CLI --flag prefixes with brackets inside quoted values
    for raw in (
        '--password="prefix[1]example-secret"',
        "--password='prefix[1]example-secret'",
        '--api-key="prefix[1]example-secret"',
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        assert "example-secret" not in once, f"Leaked in {once!r}"
        assert "[REDACTED]" in once
        assert once == twice

    # 3. P1-03c: [INFO] flood never burns JSON decode budget, AND forced budget exhaustion fails closed!
    info_flood = "[INFO] " * 64 + '{"token":{"value":"example-secret"}}'
    red_flood = ops._redact_secret_text(info_flood)
    assert "example-secret" not in red_flood
    assert ops._redact_secret_text(red_flood) == red_flood

    forced_exhaust = '{"bad":1' * 70 + ' {"token":{"value":"example-secret"}}'
    red_exhaust = ops._redact_secret_text(forced_exhaust)
    assert "example-secret" not in red_exhaust
    assert ops._redact_secret_text(red_exhaust) == red_exhaust

    # 4. P2-04: _URL_CRED_RE guaranteed O(N) on 100k alphanumeric chars
    t0 = time.perf_counter()
    res_100k = ops._redact_secret_text("a" * 100000)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"Non-linear runtime on 100k chars: {elapsed:.3f}s"
    assert len(res_100k) == 100000


def test_astra_round10_p1_03_linear_value_consumer_and_unterminated_header_speed(addon):
    """Regression checks for Astra Round-10 P1-03a/b/c and P2-04 (linear O(N) consumer + unterminated header speed)."""
    import time

    ops = addon.operators

    for raw, leaks in (
        ("[12ms] " * 64 + 'password=["alpha","beta"]', ("alpha", "beta")),
        ("curl -H 'Cookie: a=b; sid=XYZ", ("XYZ",)),
        ('docker login --password "alpha[1]beta"', ("alpha", "beta")),
        ("--password=prefix[1]suffix", ("prefix[1]suffix", "suffix")),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in _redact_secret_text({raw!r}) -> {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # Unterminated quoted header with 10,000 spaces must complete in < 50 ms (strictly O(N), zero backtracking)
    unterm = "curl -H 'Cookie:" + " " * 10000 + "sid=secret"
    t0 = time.perf_counter()
    red_unterm = ops._redact_secret_text(unterm)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, f"Backtracking regression on unterminated header with 10k spaces: {elapsed:.3f}s"
    assert "secret" not in red_unterm
    assert ops._redact_secret_text(red_unterm) == red_unterm


def test_astra_round11_p1_03_p1_07c_p2_04_tabs_multiline_unconditional_fail_closed_and_load_soft_rna(addon, monkeypatch):
    """Regression checks for Astra Round-11 P1-03b/c, P2-04 O(N) timings, and P1-07c load_soft_selection RNA rollback."""
    import json
    import time

    ops = addon.operators

    # 1. P1-03b + P1-03c: tab flags, container suffix, multiline container, auth scheme+cred, unconditional fail-closed
    for raw, leaks in (
        ("docker login\t--password hunter2", ("hunter2",)),
        ("--password=[prod]hunter2", ("hunter2",)),
        ("'Authorization': Bearer abc123", ("abc123",)),
        ('password=[\n  "alpha",\n  "beta"\n]', ("alpha", "beta")),
        ("[12ms] " * 64 + r'{"\u0070assword":"hunter2"}', ("hunter2",)),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in _redact_secret_text({raw!r}) -> {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # 2. P2-04: Strictly O(N) (< 50 ms) on r'\"' * 4000 and "--password x " * 2000
    for label, stress in (
        ("escaped_quotes_4k", r'\"' * 4000),
        ("cli_pw_2k", "--password x " * 2000),
    ):
        t0 = time.perf_counter()
        _ = ops._redact_secret_text(stress)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.05, f"Non-linear runtime on {label}: {elapsed:.3f}s"

    # 3. P1-07c: NEDO_OT_load_soft_selection failing RNA restore in except: does NOT abort remaining rollback
    class _ElemList(list):
        def foreach_get(self, attr, out):
            for i, el in enumerate(self):
                out[i] = getattr(el, attr)

        def foreach_set(self, attr, vals):
            for el, val in zip(self, vals):
                setattr(el, attr, val)

    class _FailIdxSettings:
        def __init__(self, body, soft_items):
            object.__setattr__(self, "_d", {
                "body_object": body,
                "soft_items": soft_items,
                "soft_active_index": 0,
                "selection_region_name": "OrigReg",
                "body_edit_purpose": "NONE",
                "last_report_json": "",
            })
            object.__setattr__(self, "_armed", False)

        def arm(self):
            object.__setattr__(self, "_armed", True)

        def __getattr__(self, name):
            d = object.__getattribute__(self, "_d")
            if name in d:
                return d[name]
            raise AttributeError(name)

        def __setattr__(self, name, value):
            if object.__getattribute__(self, "_armed") and name == "soft_active_index":
                raise RuntimeError("RNA soft_active_index locked")
            object.__getattribute__(self, "_d")[name] = value

    verts = _ElemList([SimpleNamespace(index=i, select=(i == 0), groups=[SimpleNamespace(group=0, weight=0.9)]) for i in range(4)])
    mesh = SimpleNamespace(vertices=verts, edges=_ElemList(), polygons=_ElemList(), update=lambda: None)
    hide_state = {"val": True}
    body = SimpleNamespace(
        name="BodyR11",
        type="MESH",
        mode="OBJECT",
        data=mesh,
        vertex_groups={"NeDO_Soft_Bust_L": SimpleNamespace(index=0, name="NeDO_Soft_Bust_L")},
        hide_viewport=True,
        hide_get=lambda: hide_state["val"],
        hide_set=lambda v: hide_state.__setitem__("val", bool(v)),
        select_set=lambda _v: None,
    )
    st = _FailIdxSettings(body, [SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L")])
    ctx = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=None)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=st),
    )

    def _fail_brush(*_a, **_kw):
        st.arm()
        return False

    monkeypatch.setattr(ops, "_configure_circle_select_brush", _fail_brush)
    monkeypatch.setattr(ops, "suspend_helpers_for_body_edit", lambda *_a, **_kw: None)
    monkeypatch.setattr(ops, "restore_helpers_after_body_edit", lambda *_a, **_kw: 0)
    monkeypatch.setattr(ops, "_tag_view3d_redraw", lambda: None)
    monkeypatch.setattr(ops.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": {"FINISHED"}, raising=False)

    op = SimpleNamespace(bl_idname="nedo.load_soft_selection", region_family="Bust", report=lambda _l, _m: None)
    assert ops.NEDO_OT_load_soft_selection.execute(op, ctx) == {"CANCELLED"}
    # Remaining rollbacks STILL completed (region_name, purpose, body visibility, mesh selection) + restore_warning stored!
    assert st.selection_region_name == "OrigReg"
    assert st.body_edit_purpose == "NONE"
    assert body.hide_viewport is True and hide_state["val"] is True
    assert [v.select for v in verts] == [True, False, False, False]
    rep = json.loads(st.last_report_json)
    assert rep["ok"] is False and "restore_warning" in rep


def test_astra_round12_p1_03_shell_cli_immediate_fail_closed_o_k_collisions_and_load_soft_mode_check(addon, monkeypatch):
    """Regression checks for Astra Round-12 P1-03b/c, P2-04 (O(k) collisions), and P1-07c."""
    import json
    import time

    ops = addon.operators

    # 1. P1-03b + P1-03c: auth scheme after =, shell CLI args with commas/concat quotes, immediate fail-closed
    for raw, leaks in (
        ("token=Token hunter2", ("hunter2",)),
        ("docker login --password a,hunter2", ("hunter2",)),
        ('docker login --password="prod"hunter2', ("hunter2", "prod")),
        ("[[" + "x" * 2048 + r'{\"\\u0070assword\":\"hunter2\"}', ("hunter2",)),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in _redact_secret_text({raw!r}) -> {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # 2. P2-04: 2,000 colliding sanitized dict keys must finish in O(k) (< 0.5s)
    colliding = {f"https://u{i}:s{i}@example.test": i for i in range(2000)}
    t0 = time.perf_counter()
    san = ops._sanitize_env_payload(colliding)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Quadratic dict-key collision regression: {elapsed:.3f}s"
    assert len(san) == 2000
    assert "s1999" not in json.dumps(san)

    # 3. P1-07c: isolated poly/edge/vert restore AND mode_set returning CANCELLED populates restore_warning
    class _FailingElemList(list):
        def foreach_get(self, attr, out):
            for i, el in enumerate(self):
                out[i] = getattr(el, attr)

        def foreach_set(self, attr, vals):
            raise RuntimeError("polygons.foreach_set failed")

    class _GoodElemList(list):
        def foreach_get(self, attr, out):
            for i, el in enumerate(self):
                out[i] = getattr(el, attr)

        def foreach_set(self, attr, vals):
            for el, val in zip(self, vals):
                setattr(el, attr, val)

    polys = _FailingElemList([SimpleNamespace(select=False)])
    edges = _GoodElemList([SimpleNamespace(select=(i == 0)) for i in range(2)])
    verts = _GoodElemList([SimpleNamespace(index=i, select=(i == 1), groups=[SimpleNamespace(group=0, weight=0.9)]) for i in range(4)])
    mesh = SimpleNamespace(vertices=verts, edges=edges, polygons=polys, update=lambda: None)
    body = SimpleNamespace(
        name="BodyR12",
        type="MESH",
        mode="OBJECT",
        data=mesh,
        vertex_groups={"NeDO_Soft_Bust_L": SimpleNamespace(index=0, name="NeDO_Soft_Bust_L")},
        hide_viewport=False,
        hide_get=lambda: False,
        hide_set=lambda _v: None,
        select_set=lambda _v: None,
    )
    st = SimpleNamespace(
        body_object=body,
        soft_items=[SimpleNamespace(target_body_obj=body, target_vgroup="NeDO_Soft_Bust_L")],
        soft_active_index=0,
        selection_region_name="Orig",
        body_edit_purpose="NONE",
        last_report_json="",
    )
    ctx = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[body],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=body)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=st),
    )

    mode_calls = {"n": 0}

    def _mode_set_cancel_on_rollback(*, mode="OBJECT"):
        mode_calls["n"] += 1
        if mode == "EDIT":
            body.mode = "EDIT"
            ctx.mode = "EDIT_MESH"
            return {"FINISHED"}
        # Rollback mode_set(OBJECT) returns CANCELLED!
        return {"CANCELLED"}

    monkeypatch.setattr(ops.bpy.ops.object, "mode_set", _mode_set_cancel_on_rollback, raising=False)
    monkeypatch.setattr(ops, "_configure_circle_select_brush", lambda *_a, **_kw: False)
    monkeypatch.setattr(ops, "suspend_helpers_for_body_edit", lambda *_a, **_kw: None)
    monkeypatch.setattr(ops, "restore_helpers_after_body_edit", lambda *_a, **_kw: 0)
    monkeypatch.setattr(ops, "_tag_view3d_redraw", lambda: None)

    op = SimpleNamespace(bl_idname="nedo.load_soft_selection", region_family="Bust", report=lambda _l, _m: None)
    assert ops.NEDO_OT_load_soft_selection.execute(op, ctx) == {"CANCELLED"}
    # Even though polygons.foreach_set failed, edges & verts STILL got restored AND restore_warning was stored!
    assert [e.select for e in edges] == [True, False]
    assert [v.select for v in verts] == [False, True, False, False]
    rep = json.loads(st.last_report_json)
    assert rep["ok"] is False and "restore_warning" in rep


def test_astra_round13_p1_03b2_concat_quotes_and_p1_07c2_snapshot_fail_abort(addon, monkeypatch):
    """Regression checks for Astra Round-13 P1-03b-2 (concatenated quotes) and P1-07c-2 (mesh snapshot fail/mismatch)."""
    import json

    ops = addon.operators

    # 1. P1-03b-2: Concatenated quotes inside CLI flag & KV assignments
    for raw, leaks in (
        ('docker login --password=prod" hunter2"', ("hunter2", "prod")),
        ('PASSWORD="prod"hunter2', ("hunter2", "prod")),
        ("PASSWORD='prod'hunter2", ("hunter2", "prod")),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in _redact_secret_text({raw!r}) -> {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # 2. P1-07c-2: _restore_body_mesh_selection returns False on None snapshot OR length mismatch
    class _ElemList(list):
        def foreach_get(self, attr, out):
            for i, el in enumerate(self):
                out[i] = getattr(el, attr)

        def foreach_set(self, attr, vals):
            for el, val in zip(self, vals):
                setattr(el, attr, val)

    mesh_ok = SimpleNamespace(
        vertices=_ElemList([SimpleNamespace(select=False) for _ in range(4)]),
        edges=_ElemList([SimpleNamespace(select=False) for _ in range(2)]),
        polygons=_ElemList([SimpleNamespace(select=False)]),
        update=lambda: None,
    )
    body_ok = SimpleNamespace(name="Body13", type="MESH", mode="OBJECT", data=mesh_ok)
    assert ops._restore_body_mesh_selection(body_ok, None) is False
    # Length mismatch on vertices (2 saved vs 4 present) MUST return False!
    assert ops._restore_body_mesh_selection(body_ok, ([False], [False, False], [False, False])) is False

    # 3. NEDO_OT_set_selection_brush aborts cleanly BEFORE mutating mesh_select_mode if snapshot returns None
    body_bad = SimpleNamespace(name="BodyNoData", type="MESH", mode="OBJECT", data=None, select_set=lambda _v: None)
    st_bad = SimpleNamespace(body_object=body_bad, last_report_json="")
    ts_bad = SimpleNamespace(mesh_select_mode=(True, False, False))
    ctx_bad = SimpleNamespace(
        mode="OBJECT",
        selected_objects=[],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=None)),
        tool_settings=ts_bad,
        scene=SimpleNamespace(nedo_settings=st_bad),
    )
    mode_called: list[str] = []
    monkeypatch.setattr(ops.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": (mode_called.append(mode), {"FINISHED"})[1], raising=False)
    op_brush = SimpleNamespace(bl_idname="nedo.set_selection_brush", mode="ADD", report=lambda _l, _m: None)
    assert ops.NEDO_OT_set_selection_brush.execute(op_brush, ctx_bad) == {"CANCELLED"}
    assert ts_bad.mesh_select_mode == (True, False, False)
    assert mode_called == []
    assert json.loads(st_bad.last_report_json)["ok"] is False


def test_astra_round14_p1_03_uniform_fragments_argv_flags_and_p1_07c3_pre_flush_snapshot(addon, monkeypatch):
    """Regression checks for Astra Round-14 P1-03b-3, P1-03b-4 (argv CLI flags), and P1-07c-3 (pre-flush snapshot)."""
    import json

    ops = addon.operators

    # 1. P1-03b-3: Uniform concatenated-fragment consumption across unquoted, quoted & container prefixes
    for raw, leaks in (
        ('PASSWORD=prod" hunter2"', ("hunter2", "prod")),
        ('PASSWORD=[prod]"hunter2"', ("hunter2", "prod")),
        ('PASSWORD="prod"hunter2', ("hunter2", "prod")),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in _redact_secret_text({raw!r}) -> {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # 2. P1-03b-4: List/tuple CLI flag pairs redacted in both _sanitize_env_payload AND decoded JSON strings
    argv_payload = {"argv": ["docker", "login", "--password", "hunter2", "--api-key", "sk-secret", "--user", "alice"]}
    san_argv = ops._sanitize_env_payload(argv_payload)
    assert san_argv["argv"] == ["docker", "login", "--password", "[REDACTED]", "--api-key", "[REDACTED]", "--user", "alice"]

    raw_json_argv = '{"argv":["docker","login","--password","hunter2"]}'
    red_json_argv = ops._redact_secret_text(raw_json_argv)
    assert "hunter2" not in red_json_argv
    assert json.loads(red_json_argv) == {"argv": ["docker", "login", "--password", "[REDACTED]"]}
    assert ops._redact_secret_text(red_json_argv) == red_json_argv

    # 3. P1-07c-3: NEDO_OT_load_soft_selection snapshots mesh selection BEFORE mode_set(OBJECT) flush;
    #    if snapshot fails, returns CANCELLED with ZERO mode_set calls!
    body_edit_bad = SimpleNamespace(
        name="BodyBadSnap",
        type="MESH",
        mode="EDIT",
        data=None,
        vertex_groups={"NeDO_Soft_Bust_L": SimpleNamespace(index=0, name="NeDO_Soft_Bust_L")},
        hide_viewport=False,
        hide_get=lambda: False,
        hide_set=lambda _v: None,
        select_set=lambda _v: None,
    )
    st_bad = SimpleNamespace(
        body_object=body_edit_bad,
        soft_items=[SimpleNamespace(target_body_obj=body_edit_bad, target_vgroup="NeDO_Soft_Bust_L")],
        soft_active_index=0,
        selection_region_name="Orig",
        body_edit_purpose="NONE",
        last_report_json="",
    )
    ctx_bad = SimpleNamespace(
        mode="EDIT_MESH",
        selected_objects=[body_edit_bad],
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=body_edit_bad)),
        tool_settings=SimpleNamespace(mesh_select_mode=(True, False, False)),
        scene=SimpleNamespace(nedo_settings=st_bad),
    )
    mode_calls: list[str] = []
    monkeypatch.setattr(ops.bpy.ops.object, "mode_set", lambda *, mode="OBJECT": (mode_calls.append(mode), {"FINISHED"})[1], raising=False)
    op = SimpleNamespace(bl_idname="nedo.load_soft_selection", region_family="Bust", report=lambda _l, _m: None)
    assert ops.NEDO_OT_load_soft_selection.execute(op, ctx_bad) == {"CANCELLED"}
    assert mode_calls == []
    assert body_edit_bad.mode == "EDIT"
    assert json.loads(st_bad.last_report_json)["ok"] is False


def test_astra_round15_p1_03_depth_preserving_fragments_argv_boundaries_and_subprocess_list_repr(addon):
    """Regression checks for Astra Round-15 P1-03b-3a, P1-03b-4a, and P1-03b-5."""
    ops = addon.operators

    # 1. P1-03b-3a: Preserve container depth across concatenated quotes & brackets
    raw_depth = 'PASSWORD=prod["tag"]hunter2'
    red_depth = ops._redact_secret_text(raw_depth)
    assert "hunter2" not in red_depth and "prod" not in red_depth and "tag" not in red_depth
    assert ops._redact_secret_text(red_depth) == red_depth

    # 2. P1-03b-4a: Inline argv flag with spaces AND standalone flag followed by auth-scheme word + next flag
    san_inline = ops._sanitize_env_payload({"argv": ["--password=correct horse", "--token:secret value"]})
    assert len(san_inline["argv"]) == 2
    assert "correct horse" not in str(san_inline) and "secret value" not in str(san_inline)
    assert all("[REDACTED]" in el for el in san_inline["argv"])

    san_flags = ops._sanitize_env_payload({"argv": ["--password", "basic", "--token", "hunter2"]})
    assert san_flags["argv"] == ["--password", "[REDACTED]", "--token", "[REDACTED]"]

    # 3. P1-03b-5: Python subprocess.CalledProcessError list repr
    cmd_err = "Command '['docker', 'login', '--password', 'hunter2']' returned non-zero exit status 1."
    red_cmd = ops._redact_secret_text(cmd_err)
    assert "hunter2" not in red_cmd
    assert "[REDACTED]" in red_cmd
    assert ops._redact_secret_text(red_cmd) == red_cmd


def test_astra_round16_p1_03_fail_closed_sanitizer_and_p2_10_collection_restore_bool(addon, monkeypatch):
    """Regression checks for Astra Round-16 fail-closed sanitizer (all 4 bypasses + clean status preservation) and P2-10."""
    import json
    import time

    ops = addon.operators

    # 1. All 4 Round-16 bypass classes fail closed cleanly + 2x idempotent
    for raw, leaks in (
        ("PASSWORD=correct,horse", ("correct", "horse")),
        ("docker login --password basic -token hunter2", ("basic", "hunter2")),
        ("PASSWORD=basic --token hunter2", ("basic", "hunter2")),
        ("Command '('docker', 'login', '--password', 'hunter2')' returned non-zero exit status 1.", ("hunter2",)),
        ("Command '['docker', 'login', '--password', b'hunter2']' returned non-zero exit status 1.", ("hunter2",)),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in _redact_secret_text({raw!r}) -> {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # Inline env-var arg in argv list
    san_docker = ops._sanitize_env_payload({"argv": ["docker", "run", "-e", "PASSWORD=correct horse", "image"]})
    assert "correct horse" not in json.dumps(san_docker)
    assert san_docker["argv"][0:3] == ["docker", "run", "-e"]
    assert san_docker["argv"][4] == "image"
    assert "[REDACTED]" in san_docker["argv"][3]

    # Clean GPU/CUDA/OpenCL/Blender status messages preserved VERBATIM (zero false positives)
    for clean_msg in (
        "CUDA ready: NVIDIA GeForce RTX 4090 (24 GB), Warp 1.7.1",
        "AMD OpenCL RX 7900 XTX verified on platform 0",
        "Blender 5.3.0 headless bake completed: 120 frames in 4.2s",
        "Local Python 3.11.9 ok; gpudock bridge reachable on localhost:8765",
    ):
        assert ops._redact_secret_text(clean_msg) == clean_msg

    # Valid whole-string JSON stays valid JSON + O(N) < 5 ms speed check
    valid_json_in = '{"status":"ok","gpu":"RTX 4090","argv":["docker","login","--password","hunter2"]}'
    valid_json_out = ops._redact_secret_text(valid_json_in)
    parsed_j = json.loads(valid_json_out)
    assert parsed_j == {"status": "ok", "gpu": "RTX 4090", "argv": ["docker", "login", "--password", "[REDACTED]"]}
    assert ops._redact_secret_text(valid_json_out) == valid_json_out

    big_clean = "CUDA device 0: RTX 4090; frame ok. " * 1000
    t0 = time.perf_counter()
    assert ops._redact_secret_text(big_clean) == big_clean
    assert (time.perf_counter() - t0) < 0.05

    # 2. P2-10: _restore_collection_items returns bool & NEDO_OT_express_soft_only surfaces restore_warning on RNA failure
    class _FailingAttrItem:
        def __setattr__(self, name, value):
            if name == "bad_attr":
                raise RuntimeError("RNA bad_attr read-only")
            object.__setattr__(self, name, value)

    class _Coll(list):
        def add(self):
            it = _FailingAttrItem()
            self.append(it)
            return it

    c_ok = _Coll()
    assert ops._restore_collection_items(c_ok, [[("preset", "SILK"), ("density", 0.1)]]) is True
    c_fail = _Coll()
    assert ops._restore_collection_items(c_fail, [[("preset", "SILK"), ("bad_attr", "boom"), ("density", 0.1)]]) is False
    assert c_fail[0].preset == "SILK" and c_fail[0].density == pytest.approx(0.1)

    cloth_coll = _Coll()
    c0 = cloth_coll.add()
    c0.obj = SimpleNamespace(name="SilkDress")
    c0.preset = "SILK"
    object.__setattr__(c0, "bad_attr", "x")
    stitch_coll = _Coll()
    st = SimpleNamespace(
        cloth_items=cloth_coll,
        cross_stitch_items=stitch_coll,
        cloth_active_index=0,
        cross_stitch_active_index=0,
        last_report_json="",
    )
    ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st))
    monkeypatch.setattr(ops, "_snapshot_collection_items", lambda coll, _props=None: [[("preset", "SILK"), ("bad_attr", "x")]] if coll is cloth_coll else [])
    monkeypatch.setattr(ops, "run_preflight_structured", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("pf fail")))
    op = SimpleNamespace(bl_idname="nedo.express_soft_only", report=lambda _l, _m: None)
    assert ops.NEDO_OT_express_soft_only.execute(op, ctx) == {"CANCELLED"}
    rep = json.loads(st.last_report_json)
    assert rep["ok"] is False and "restore_warning" in rep


def test_astra_round17_p1_01_02_p2_13_14_15_sanitizer_and_partial_restore(addon, monkeypatch):
    """Regression checks for Astra Round-17 P1-01, P1-02, P2-13, P2-14, and P2-15."""
    import json

    ops = addon.operators

    # 1. P1-01: Standalone sensitive CLI flags unconditionally redact next arg & chained sensitive flags
    san_dash = ops._sanitize_env_payload({"argv": ["--password", "-secret123", "--verbose"]})
    assert san_dash["argv"][0] == "--password" and san_dash["argv"][1] == "[REDACTED]"
    assert "-secret123" not in json.dumps(san_dash)

    san_dash_nonkw = ops._sanitize_env_payload({"argv": ["--password", "-x9k2m7", "--verbose"]})
    assert san_dash_nonkw["argv"] == ["--password", "[REDACTED]", "--verbose"]

    san_chain = ops._sanitize_env_payload({"argv": ["--password", "--token", "hunter2", "--verbose"]})
    assert "hunter2" not in json.dumps(san_chain)
    assert san_chain["argv"][-1] == "--verbose"

    san_basic_next = ops._sanitize_env_payload({"argv": ["--password", "basic", "--token", "hunter2"]})
    assert san_basic_next["argv"] == ["--password", "[REDACTED]", "--token", "[REDACTED]"]

    # 2. P1-02: Username-only & empty-password URLs + dotted compound keys (--api.key=...)
    for raw, leak in (
        ("https://ghp_Ab123XYZ@example.com/repo", "ghp_Ab123XYZ"),
        ("https://ghp_Ab123XYZ:@example.com/repo", "ghp_Ab123XYZ"),
        ("redis://:secret@localhost:6379/0", "secret"),
        ("--api.key=Ab123XYZ", "Ab123XYZ"),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        assert leak not in once, f"Leaked {leak!r} in {once!r}"
        assert "[REDACTED]" in once
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"

    # 3. P2-13: Strict 2x idempotency on `Command password=abc`
    cmd_pw = ops._redact_secret_text("Command password=abc")
    assert "abc" not in cmd_pw and "[REDACTED]" in cmd_pw
    assert ops._redact_secret_text(cmd_pw) == cmd_pw

    # 4. P2-14: Windows Basic GPU adapter names pass through verbatim, while Basic auth tokens still redact
    for win_gpu in (
        "GPU: Microsoft Basic Display Adapter",
        "Renderer: Microsoft Basic Render Driver",
    ):
        assert ops._redact_secret_text(win_gpu) == win_gpu
    for basic_auth, leak in (
        ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("Header Basic abcde", "abcde"),
    ):
        red = ops._redact_secret_text(basic_auth)
        assert leak not in red and "[REDACTED]" in red
        assert ops._redact_secret_text(red) == red

    # 5. P2-15: NEDO_OT_express_soft_only reports actual restored_clothes & removed_clothes on partial rollback failure
    class _PartialColl(list):
        def __init__(self):
            super().__init__()
            self._add_calls = 0

        def add(self):
            self._add_calls += 1
            if self._add_calls > 1:
                raise RuntimeError("RNA add() failed on 2nd item")
            it = SimpleNamespace(preset="COTTON")
            self.append(it)
            return it

    cloth_coll = _PartialColl()
    cloth_coll.extend([SimpleNamespace(preset="SILK"), SimpleNamespace(preset="DENIM")])
    stitch_coll = _PartialColl()
    st = SimpleNamespace(
        cloth_items=cloth_coll,
        cross_stitch_items=stitch_coll,
        cloth_active_index=0,
        cross_stitch_active_index=0,
        last_report_json="",
    )
    ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st))
    monkeypatch.setattr(
        ops,
        "_snapshot_collection_items",
        lambda coll, _props=None: [[("preset", "SILK")], [("preset", "DENIM")]] if coll is cloth_coll else [],
    )
    monkeypatch.setattr(ops, "run_preflight_structured", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("pf boom")))
    op = SimpleNamespace(bl_idname="nedo.express_soft_only", report=lambda _l, _m: None)
    assert ops.NEDO_OT_express_soft_only.execute(op, ctx) == {"CANCELLED"}
    rep = json.loads(st.last_report_json)
    assert rep["ok"] is False
    assert rep["restored_clothes"] == 1
    assert rep["removed_clothes"] == 1
    assert "restore_warning" in rep


def test_astra_round18_p1_01_02_attached_flag_bytes_argv_and_compact_url_creds(addon):
    """Regression checks for Astra Round-18 P1-01 (attached flags & bytes argv) and P1-02 (compact URL creds & @-in-password)."""
    import json

    ops = addon.operators

    # 1. P1-01: Attached credential flags fail standalone-flag match and redact cleanly
    for attached in ("-pMySecret123", "-p-secret"):
        san_mysql = ops._sanitize_env_payload({"argv": ["mysql", attached, "--verbose"]})
        assert attached not in json.dumps(san_mysql)
        assert san_mysql["argv"][0] == "mysql" and san_mysql["argv"][2] == "--verbose"
        assert "[REDACTED]" in san_mysql["argv"][1]

    # 1b. Double-dash numeric prefixes, compound suffixes, --bearer, and chained --secret-key
    for flag in ("--oauth2-token", "--s3-access-key", "--secret-key", "--bearer"):
        san_f = ops._sanitize_env_payload({"argv": [flag, "hunter2"]})
        assert "hunter2" not in json.dumps(san_f), f"Leaked for {flag}: {san_f!r}"
        assert san_f["argv"] == [flag, "[REDACTED]"]

    san_chain_sk = ops._sanitize_env_payload({"argv": ["--password", "--secret-key", "hunter2"]})
    assert "hunter2" not in json.dumps(san_chain_sk)

    # 2. P1-01: bytes / bytearray / memoryview CLI flag elements decoded before standalone-flag classification
    san_bytes = ops._sanitize_env_payload({"argv": [b"--password", "hunter2"]})
    assert "hunter2" not in json.dumps(san_bytes)
    assert san_bytes["argv"] == ["--password", "[REDACTED]"]

    san_ba = ops._sanitize_env_payload({"argv": [bytearray(b"--token"), b"hunter2"]})
    assert "hunter2" not in json.dumps(san_ba)
    assert san_ba["argv"] == ["--token", "[REDACTED]"]

    san_mv = ops._sanitize_env_payload({"argv": [memoryview(b"--password"), b"hunter2"]})
    assert "hunter2" not in json.dumps(san_mv)
    assert san_mv["argv"] == ["--password", "[REDACTED]"]

    # 3. P1-02: Compact CLI URL prefixes & @-in-password via O(N) str.find("://") scan + strict 2x idempotency
    for raw, leaks, expected_tail in (
        ("-ihttps://ghp_Ab123XYZ@example.com/simple", ("ghp_Ab123XYZ",), "[REDACTED]@example.com/simple"),
        ("-xhttp://alice:hunter2@proxy.example.com", ("alice", "hunter2"), "[REDACTED]@proxy.example.com"),
        ("https://alice:p@ssword@example.com/repo", ("alice", "p@ssword"), "[REDACTED]@example.com/repo"),
    ):
        once = ops._redact_secret_text(raw)
        twice = ops._redact_secret_text(once)
        for leak in leaks:
            assert leak not in once, f"Leaked {leak!r} in _redact_secret_text({raw!r}) -> {once!r}"
        assert expected_tail in once, f"Expected {expected_tail!r} in {once!r}"
        assert once == twice, f"Non-idempotent: {once!r} != {twice!r}"


def test_express_prepare_preserves_custom_region_and_validates_vgroups(addon, monkeypatch):
    """NEDO_OT_express_prepare preserves CUSTOM region, validates vgroups upfront, and cancels on CUSTOM ValueError."""
    import json

    ops = addon.operators
    body_obj = SimpleNamespace(
        name="TestBody",
        type="MESH",
        mode="OBJECT",
        vertex_groups={"Custom_L": object(), "Custom_R": object()},
        data=SimpleNamespace(vertices=[SimpleNamespace(index=i) for i in range(24)]),
    )

    def _make_settings(region: str, vg_l: str = "", vg_r: str = ""):
        return SimpleNamespace(
            body_object=body_obj,
            proxy_collider=None,
            cloth_items=[],
            soft_items=[],
            auto_cage_region=region,
            auto_cage_vgroup_l=vg_l,
            auto_cage_vgroup_r=vg_r,
            auto_cage_rebuild_proxy=False,
            auto_cage_tissue_preset="UNIFORM",
            recess_mode="MONOTONIC_REMESH",
            execution_mode="LOCAL_SOLVE",
            normalization_mode="DUAL_DOMAIN",
            last_preflight_ok=False,
            last_preflight_summary="",
            last_report_json="",
            status_text="",
        )

    monkeypatch.setattr(ops, "ensure_object_mode", lambda _c, _objs: None)
    monkeypatch.setattr(ops, "get_addon_preferences", lambda _c: None)
    monkeypatch.setattr(ops, "run_preflight_structured", lambda _c, _s, deep=False: [])
    monkeypatch.setattr(ops, "_tag_view3d_redraw", lambda: None)
    monkeypatch.setattr(ops, "_read_selected_vert_indices", lambda _obj: [0, 1, 2])

    # 1. Valid CUSTOM configurations (dual-sided, L-only, R-only) must NOT rewrite region to BUST_AUTO
    for vg_l, vg_r in (
        ("Custom_L", "Custom_R"),
        ("Custom_L", ""),
        ("", "Custom_R"),
    ):
        seen_regions = []
        seen_recess = []
        st = _make_settings("CUSTOM", vg_l=vg_l, vg_r=vg_r)
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st))
        monkeypatch.setattr(
            ops,
            "auto_build_soft_cages",
            lambda _c, s: (
                seen_regions.append(str(s.auto_cage_region)),
                seen_recess.append(str(s.recess_mode)),
                {"cages": [{"name": "NeDO_Cage_Custom"}]},
            )[2],
        )
        reports = []
        op = SimpleNamespace(bl_idname="nedo.express_prepare", report=lambda lvl, msg: reports.append((lvl, msg)))
        ret = ops.NEDO_OT_express_prepare.execute(op, ctx)
        assert ret == {"FINISHED"}
        assert seen_regions == ["CUSTOM"]
        assert seen_recess == ["MONOTONIC_REMESH"]
        assert st.auto_cage_region == "CUSTOM"
        assert st.auto_cage_rebuild_proxy is False

    # 2. Missing or non-existent CUSTOM vertex groups must immediately cancel with ERROR and never call auto_build
    for vg_l, vg_r in (
        ("", ""),
        ("   ", ""),
        ("Missing_L", ""),
        ("", "Missing_R"),
        ("Custom_L", "Missing_R"),
    ):
        auto_build_called = []
        st = _make_settings("CUSTOM", vg_l=vg_l, vg_r=vg_r)
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st))
        monkeypatch.setattr(
            ops,
            "auto_build_soft_cages",
            lambda _c, _s: (auto_build_called.append(True), {"cages": []})[1],
        )
        reports = []
        op = SimpleNamespace(bl_idname="nedo.express_prepare", report=lambda lvl, msg: reports.append((lvl, msg)))
        ret = ops.NEDO_OT_express_prepare.execute(op, ctx)
        assert ret == {"CANCELLED"}
        assert auto_build_called == []
        assert any("ERROR" in lvl and msg for lvl, msg in reports)
        rep = json.loads(st.last_report_json)
        assert rep["ok"] is False
        assert rep["error"]

    # 3. CUSTOM ValueError from auto_build_soft_cages (e.g. <12 weighted verts) cancels with ERROR without proxy fallback
    proxy_called = []
    st_low_w = _make_settings("CUSTOM", vg_l="Custom_L", vg_r="")
    ctx_low_w = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st_low_w))

    def _raise_low_verts(_c, _s):
        raise ValueError("Vertex group 'Custom_L' has too few weighted vertices (5).")

    monkeypatch.setattr(ops, "auto_build_soft_cages", _raise_low_verts)
    monkeypatch.setattr(
        ops,
        "create_watertight_proxy",
        lambda *_a, **_kw: (proxy_called.append(True), SimpleNamespace(name="Proxy"))[1],
    )
    reports = []
    op = SimpleNamespace(bl_idname="nedo.express_prepare", report=lambda lvl, msg: reports.append((lvl, msg)))
    ret = ops.NEDO_OT_express_prepare.execute(op, ctx_low_w)
    assert ret == {"CANCELLED"}
    assert proxy_called == []
    assert any("ERROR" in lvl and "too few weighted vertices" in msg for lvl, msg in reports)
    rep = json.loads(st_low_w.last_report_json)
    assert rep["ok"] is False
    assert "too few weighted vertices" in rep["error"]
    assert st_low_w.auto_cage_region == "CUSTOM"
    assert st_low_w.auto_cage_rebuild_proxy is False
    assert st_low_w.recess_mode == "MONOTONIC_REMESH"

    # 4. FROM_SELECTION (<12 selected verts) still falls back to BUST_AUTO and restores FROM_SELECTION; BUST_AUTO unchanged
    for init_region, expected_during_region, expected_recess in (
        ("FROM_SELECTION", "BUST_AUTO", "MONOTONIC_REMESH"),
        ("BUST_AUTO", "BUST_AUTO", "FOOTPRINT_REMESH"),
    ):
        seen_regions = []
        seen_recess = []
        st = _make_settings(init_region)
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st))
        monkeypatch.setattr(
            ops,
            "auto_build_soft_cages",
            lambda _c, s: (
                seen_regions.append(str(s.auto_cage_region)),
                seen_recess.append(str(s.recess_mode)),
                {"cages": [{"name": "NeDO_Cage_Bust_L"}]},
            )[2],
        )
        op = SimpleNamespace(bl_idname="nedo.express_prepare", report=lambda _lvl, _msg: None)
        ret = ops.NEDO_OT_express_prepare.execute(op, ctx)
        assert ret == {"FINISHED"}
        assert seen_regions == [expected_during_region]
        assert seen_recess == [expected_recess]
        assert st.auto_cage_region == init_region
        assert st.recess_mode == "MONOTONIC_REMESH"


def test_express_invalid_custom_is_rejected_before_preview_or_detection(addon, monkeypatch):
    """An invalid artist-defined region must not stop preview or inspect another body."""
    ops = addon.operators
    body = SimpleNamespace(type="MESH", vertex_groups={"Allowed": object()}, name="Body")
    attempts = []
    monkeypatch.setattr(ops, "ensure_live_preview_stopped", lambda *a, **k: attempts.append("stop"))
    api = importlib.import_module(f"{addon.__name__}.api")
    monkeypatch.setattr(api, "inspect_scene", lambda *a, **k: attempts.append("inspect"))
    for mesh, group in ((body, ""), (body, "Missing"), (None, "Allowed")):
        reports = []
        st = SimpleNamespace(body_object=mesh, cloth_items=[], soft_items=[],
                             auto_cage_region="CUSTOM", auto_cage_vgroup_l=group, auto_cage_vgroup_r="",
                             last_report_json="", live_preview_active=True)
        ctx = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st))
        op = SimpleNamespace(bl_idname="nedo.express_prepare", report=lambda lvl, msg: reports.append((lvl, msg)))
        assert ops.NEDO_OT_express_prepare.execute(op, ctx) == {"CANCELLED"}
        assert st.body_object is mesh and st.live_preview_active
        assert any("ERROR" in lvl for lvl, _ in reports)
    assert attempts == []


def test_express_panel_renders_custom_vgroup_selectors(addon, monkeypatch):
    """_draw_express_panel renders custom vgroup selectors via prop_search for MESH body and prop fallback when None."""
    ui = addon.ui

    # Stub unrelated card helpers so the test stays focused on Card 2's CUSTOM region branch
    for helper_name in (
        "_draw_cloth_proxy_tools",
        "_draw_cloth_triage",
        "_draw_helper_visibility_row",
        "_draw_live_preview_controls",
        "_draw_preflight_issues",
        "_draw_wrapped_label",
    ):
        monkeypatch.setattr(ui, helper_name, lambda *_a, **_kw: None)

    def _make_express_settings(body_obj):
        return SimpleNamespace(
            body_object=body_obj,
            express_test_motion="JUMP",
            is_running=False,
            auto_cage_region="CUSTOM",
            auto_cage_vgroup_l="",
            auto_cage_vgroup_r="",
            soft_items=[],
            soft_active_index=0,
            auto_cage_preset="MEDIUM_8KPA",
            auto_cage_young_kpa=8.0,
            auto_cage_tissue_preset="UNIFORM",
            global_soft_damping=0.05,
            cloth_items=[],
            cloth_active_index=-1,
            frame_start=1,
            frame_end=120,
            execution_mode="COLAB_SYNC",
            sync_dir="",
            draft_mode=False,
            last_preflight_summary="",
            last_preflight_ok=False,
            last_preflight_issues_json="",
            status_text="",
            progress=0.0,
            active_job_id="",
            last_bake_path="",
            last_solve_meta_json="",
            ui_mode="EXPRESS",
            ui_language="EN",
        )

    class _RecordingLayout:
        def __init__(self, log):
            self._log = log
            self.enabled = True
            self.scale_y = 1.0

        def box(self):
            return _RecordingLayout(self._log)

        def column(self, **_kw):
            return _RecordingLayout(self._log)

        def row(self, **_kw):
            return _RecordingLayout(self._log)

        def label(self, **_kw):
            return None

        def separator(self, **_kw):
            return None

        def operator(self, _op_id, **_kw):
            return SimpleNamespace()

        def template_list(self, *_a, **_kw):
            return None

        def prop(self, _data, prop_name, **kw):
            self._log.append(("prop", prop_name, kw))

        def prop_search(self, _data, prop_name, search_data, search_prop, **kw):
            self._log.append(("prop_search", prop_name, search_data, search_prop, kw))

    # 1. With valid MESH body_object -> uses prop_search bound to body_object.vertex_groups
    mesh_body = SimpleNamespace(name="Body", type="MESH", mode="OBJECT", vertex_groups={"VG_L": object()})
    st_mesh = _make_express_settings(mesh_body)
    ctx_mesh = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st_mesh))
    log_mesh = []
    ui._draw_express_panel(_RecordingLayout(log_mesh), ctx_mesh, st_mesh, prefs=None)

    search_calls = [entry for entry in log_mesh if entry[0] == "prop_search"]
    assert [(c[1], c[2], c[3]) for c in search_calls] == [
        ("auto_cage_vgroup_l", mesh_body, "vertex_groups"),
        ("auto_cage_vgroup_r", mesh_body, "vertex_groups"),
    ]

    # 2. With body_object=None -> safely falls back to prop inputs without raising
    st_none = _make_express_settings(None)
    ctx_none = SimpleNamespace(scene=SimpleNamespace(nedo_settings=st_none))
    log_none = []
    ui._draw_express_panel(_RecordingLayout(log_none), ctx_none, st_none, prefs=None)

    assert not any(entry[0] == "prop_search" for entry in log_none)
    prop_names = [entry[1] for entry in log_none if entry[0] == "prop"]
    assert "auto_cage_vgroup_l" in prop_names
    assert "auto_cage_vgroup_r" in prop_names




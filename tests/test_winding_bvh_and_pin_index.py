# SPDX-License-Identifier: Apache-2.0
"""Regression, reuse, and performance tests for WindingBVH, WindingIndex, and ProxySurfaceIndex."""

from __future__ import annotations

import builtins
import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nedo_hybrid import dynamic_pins as dyn
from nedo_hybrid import sanitizer, tet_builder
from nedo_hybrid.sanitizer import (
    WindingBVH,
    _solid_angle_winding,
    _solid_angle_winding_bruteforce,
    check_cloth_body_clearance,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_deep_preflight():
    path = _REPO_ROOT / "blender_nedo" / "deep_preflight.py"
    spec = importlib.util.spec_from_file_location("_test_deep_preflight_winding", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_uv_sphere(
    n_lat: int = 12,
    n_lon: int = 24,
    radius: float = 0.5,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    verts = [[cx, cy, cz + radius]]
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        st, ct = np.sin(theta), np.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append([
                cx + radius * st * np.cos(phi),
                cy + radius * st * np.sin(phi),
                cz + radius * ct,
            ])
    verts.append([cx, cy, cz - radius])
    south = len(verts) - 1

    faces = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + jn])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    last_ring = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([last_ring + j, south, last_ring + jn])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _test_geometries() -> list[tuple[str, np.ndarray, np.ndarray]]:
    v_sph, f_sph = _make_uv_sphere(12, 24, radius=0.5)
    # Thin shell (aspect ratio 50:1)
    v_thin = v_sph * np.array([1.0, 1.0, 0.02])
    # Concave deeply dented sphere
    v_conc = v_sph.copy()
    r_xy = np.hypot(v_conc[:, 0], v_conc[:, 1])
    v_conc[:, 2] -= 0.65 * np.exp(-(r_xy / 0.25) ** 2) * (v_conc[:, 2] > 0.0)
    # Folded/corrugated proxy mesh
    v_fold = v_sph.copy()
    ang = np.arctan2(v_fold[:, 1], v_fold[:, 0])
    v_fold[:, 0] *= 1.0 + 0.25 * np.sin(5.0 * ang)
    v_fold[:, 1] *= 1.0 + 0.25 * np.cos(5.0 * ang)
    return [
        ("sphere", v_sph, f_sph),
        ("thin_shell", v_thin, f_sph),
        ("concave", v_conc, f_sph),
        ("folded", v_fold, f_sph),
    ]


@pytest.mark.parametrize("name,verts,faces", _test_geometries())
def test_winding_bvh_and_blender_index_accuracy_against_bruteforce(name, verts, faces):
    dp = _load_deep_preflight()
    rng = np.random.default_rng(2027)
    lo = verts.min(axis=0) - 0.15
    hi = verts.max(axis=0) + 0.15
    pts_box = rng.uniform(lo, hi, size=(400, 3))
    # Add near-surface points offset from random triangle centroids.
    tri_cent = verts[faces].mean(axis=1)
    pick = rng.integers(0, len(faces), size=200)
    pts_near = tri_cent[pick] + rng.normal(scale=0.01, size=(200, 3))
    pts = np.vstack([pts_box, pts_near])

    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    exact = _solid_angle_winding_bruteforce(pts, a, b, c)

    bvh = WindingBVH(a, b, c)
    approx = bvh.query(pts)
    max_norm_err = float(np.max(np.abs(approx - exact))) / (4.0 * np.pi)
    assert max_norm_err < 1e-3, f"{name}: max normalized error {max_norm_err:.2e} >= 1e-3"
    np.testing.assert_array_equal(np.abs(approx) > (2.0 * np.pi), np.abs(exact) > (2.0 * np.pi))
    np.testing.assert_array_equal(np.abs(approx) > (2.5 * np.pi), np.abs(exact) > (2.5 * np.pi))

    # Standalone Blender WindingIndex must match identically.
    w_idx = dp.WindingIndex(verts, faces)
    dp_w = w_idx.winding(pts)
    dp_err = float(np.max(np.abs(dp_w - exact))) / (4.0 * np.pi)
    assert dp_err < 1e-3, f"{name}: Blender WindingIndex error {dp_err:.2e} >= 1e-3"
    np.testing.assert_array_equal(
        dp.winding_inside(pts, verts, faces, index=w_idx),
        np.abs(exact) > (2.0 * np.pi),
    )


def test_winding_bvh_refit_preserves_accuracy_after_deformation():
    verts, faces = _make_uv_sphere(12, 24, radius=0.5)
    a0, b0, c0 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    bvh = WindingBVH(a0, b0, c0)

    # Non-rigidly deform vertices while keeping topology fixed.
    deformed = verts.copy()
    deformed[:, 0] = deformed[:, 0] * 1.3 + 0.08 * np.sin(3.0 * deformed[:, 2])
    deformed[:, 1] = deformed[:, 1] * 0.8 + 0.05 * np.cos(2.0 * deformed[:, 0])
    deformed[:, 2] += 0.12
    a1, b1, c1 = deformed[faces[:, 0]], deformed[faces[:, 1]], deformed[faces[:, 2]]
    bvh.refit(a1, b1, c1)

    rng = np.random.default_rng(99)
    pts = rng.uniform(deformed.min(0) - 0.1, deformed.max(0) + 0.1, size=(500, 3))
    exact = _solid_angle_winding_bruteforce(pts, a1, b1, c1)
    approx = bvh.query(pts)
    max_norm_err = float(np.max(np.abs(approx - exact))) / (4.0 * np.pi)
    assert max_norm_err < 1e-3
    np.testing.assert_array_equal(np.abs(approx) > (2.0 * np.pi), np.abs(exact) > (2.0 * np.pi))


def test_winding_bvh_edge_cases_empty_degenerate_and_on_surface():
    # Empty triangles and empty points
    empty_bvh = WindingBVH(np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)))
    assert empty_bvh.query(np.zeros((5, 3))).shape == (5,)
    assert np.all(empty_bvh.query(np.zeros((5, 3))) == 0.0)
    assert empty_bvh.query(np.empty((0, 3))).shape == (0,)

    # Degenerate zero-area triangles + on-vertex/on-face queries
    verts, faces = _make_uv_sphere(8, 12, radius=0.4)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    # Append 40 collapsed triangles
    deg = np.zeros((40, 3), dtype=np.float64)
    a_all = np.vstack([a, deg])
    b_all = np.vstack([b, deg])
    c_all = np.vstack([c, deg])
    bvh = WindingBVH(a_all, b_all, c_all)
    pts = np.vstack([verts[:10], np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])])
    w = bvh.query(pts)
    assert np.all(np.isfinite(w))
    assert abs(w[-2]) > 3.5 * np.pi  # center is inside
    assert abs(w[-1]) < 0.1 * np.pi  # far point is outside


def test_sanitizer_cloth_clearance_matches_bruteforce_without_trimesh(monkeypatch):
    verts, faces = _make_uv_sphere(10, 20, radius=0.5)
    rng = np.random.default_rng(7)
    cloth = rng.uniform(-0.7, 0.7, size=(300, 3))

    # Block trimesh to force the numpy + _solid_angle_winding fallback path.
    monkeypatch.setitem(sys.modules, "trimesh", None)
    res_bvh = check_cloth_body_clearance(cloth, verts, faces, min_gap=0.01)

    monkeypatch.setattr(sanitizer, "_solid_angle_winding", _solid_angle_winding_bruteforce)
    res_exact = check_cloth_body_clearance(cloth, verts, faces, min_gap=0.01)

    assert res_bvh["passed"] == res_exact["passed"]
    assert res_bvh["penetrating_count"] == res_exact["penetrating_count"]
    assert res_bvh["below_min_gap_count"] == res_exact["below_min_gap_count"]
    assert res_bvh["min_clearance"] == pytest.approx(res_exact["min_clearance"], abs=1e-12)


def test_tet_builder_shares_single_winding_bvh_and_matches_bruteforce(monkeypatch):
    verts, faces = _make_uv_sphere(8, 16, radius=0.25)

    # Baseline with brute-force winding
    monkeypatch.setattr(
        tet_builder,
        "_solid_angle_winding",
        lambda pts, a, b, c, **kw: _solid_angle_winding_bruteforce(pts, a, b, c),
    )
    v_ref, t_ref, _ = tet_builder._tetrahedralize_delaunay_fallback(verts, faces, edge_length_r=0.2)
    monkeypatch.undo()

    # Count WindingBVH constructions during _tetrahedralize_delaunay_fallback
    build_count = 0
    orig_cls = tet_builder.WindingBVH

    class CountingBVH(orig_cls):
        def __init__(self, *args, **kwargs):
            nonlocal build_count
            build_count += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(tet_builder, "WindingBVH", CountingBVH)
    v_new, t_new, _ = tet_builder._tetrahedralize_delaunay_fallback(verts, faces, edge_length_r=0.2)

    assert build_count == 1
    np.testing.assert_allclose(v_new, v_ref)
    np.testing.assert_array_equal(t_new, t_ref)


def test_dynamic_pins_correct_mode_reuses_ckdtree_and_winding_bvh_per_substep(
    monkeypatch, tmp_path
):
    """Verify single cKDTree build per substep across both _surface calls in correct mode."""
    # Two closed UV spheres (192 faces each -> 384 faces total, closed, >= 128 for cKDTree).
    r = 0.1
    v_a, f_a = _make_uv_sphere(8, 16, radius=r, center=(0.0, 0.0, 0.0))
    v_b0, f_b0 = _make_uv_sphere(8, 16, radius=r, center=(0.0, 0.0, 0.0))
    faces = np.vstack([f_a, f_b0 + len(v_a)])

    # Support triangle at the +z north cap of sphere A.
    support_face = 0
    f_ids = faces[support_face]
    tri0 = v_a[f_ids]
    n0 = np.cross(tri0[1] - tri0[0], tri0[2] - tri0[0])
    n0 /= np.linalg.norm(n0)
    # Place 150 pins near the +z pole at clearance 0.004m above sphere A so
    # 150 * 384 = 57,600 pairs (> 50,000 threshold) exercises WindingBVH + refit too.
    z_off = 0.004
    n_pins = 150
    bary0 = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
    off0 = np.array([[0.0, 0.0, z_off]], dtype=np.float64)
    pin_world0 = tet_builder.evaluate_attachment_targets(
        v_a.astype(np.float32), f_ids[None, :], bary0, off0
    )[0]
    offsets = np.tile(off0, (n_pins, 1))
    # Position sphere B's south pole directly above pin_world0 at height pin_world0[2] + gap.
    gaps = (0.003, 0.0018, 0.003)
    frames = np.stack([
        np.vstack([v_a, v_b0 + np.array([pin_world0[0], pin_world0[1], pin_world0[2] + g + r])]).astype(np.float32)
        for g in gaps
    ], axis=0)

    config = {
        "frame_start": 1,
        "solver": {"body_contact_radius": 0.002, "pin_mode": "correct", "substeps": 2},
    }
    tr = SimpleNamespace(
        attachment_body_ids=np.tile(f_ids, (n_pins, 1)),
        attachment_barycentric=np.tile(np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]]), (n_pins, 1)),
        attachment_offsets=offsets,
    )
    softs = [SimpleNamespace(index=0, cage_name="torso", tet_result=tr)]

    # Compute baseline using exact brute-force winding.
    monkeypatch.setattr(dyn, "_solid_angle_winding", _solid_angle_winding_bruteforce)
    monkeypatch.setattr(dyn, "_WINDING_BVH_PAIR_THRESHOLD", 10**12)
    ref_motion = dyn.prepare_pin_motion(config, softs, frames, faces, tmp_path / "ref", None)
    assert ref_motion is not None, "Expected correction to trigger on frame 1"
    monkeypatch.undo()

    # Now instrument cKDTree, _surface, and WindingBVH to verify reuse and refit.
    orig_kdtree = dyn.cKDTree
    assert orig_kdtree is not None
    kdtree_builds = 0
    surface_calls = 0
    bvh_builds = 0
    bvh_refits = 0

    def counting_kdtree(*args, **kwargs):
        nonlocal kdtree_builds
        kdtree_builds += 1
        return orig_kdtree(*args, **kwargs)

    orig_surface = dyn._surface

    def counting_surface(*args, **kwargs):
        nonlocal surface_calls
        surface_calls += 1
        return orig_surface(*args, **kwargs)

    orig_bvh = dyn.WindingBVH

    class CountingWindingBVH(orig_bvh):
        def __init__(self, *args, **kwargs):
            nonlocal bvh_builds
            bvh_builds += 1
            super().__init__(*args, **kwargs)

        def refit(self, *args, **kwargs):
            nonlocal bvh_refits
            bvh_refits += 1
            return super().refit(*args, **kwargs)

    monkeypatch.setattr(dyn, "cKDTree", counting_kdtree)
    monkeypatch.setattr(dyn, "_surface", counting_surface)
    monkeypatch.setattr(dyn, "WindingBVH", CountingWindingBVH)

    motion = dyn.prepare_pin_motion(config, softs, frames, faces, tmp_path / "opt", None)
    assert motion is not None
    np.testing.assert_allclose(motion.samples, ref_motion.samples, atol=1e-7)

    # 1 + (3 - 1) * 2 = 5 substeps total; correction occurred so surface_calls > 5.
    n_substeps = 1 + (len(frames) - 1) * 2
    assert surface_calls > n_substeps, "Expected at least one recheck _surface call"

    # WindingBVH is constructed at most once across all substeps and refitted on subsequent ones.
    assert bvh_builds == 1
    assert bvh_refits >= 1

    # kdtree_builds must equal the sum of non-empty size groups over substeps (NOT surface_calls).
    expected_builds = 0
    for f_i, end in enumerate(frames):
        for sub in (range(1, 3) if f_i else (0,)):
            pose = end if sub in (0, 2) else frames[f_i - 1] + (end - frames[f_i - 1]) * (sub / 2)
            tri = np.asarray(pose, dtype=np.float64)[faces]
            low, high = tri.min(1), tri.max(1)
            rad = np.linalg.norm(high - 0.5 * (low + high), axis=1)
            small = rad <= 2 * np.median(rad)
            expected_builds += int(small.any()) + int((~small).any())

    assert kdtree_builds == expected_builds


def test_winding_bvh_performance_20k_3968_under_3s():
    """Verify O(Q log F) scaling and Q=20,000, F=3,968 runtime < 3 s (vs 20.43 s baseline)."""
    verts, faces = _make_uv_sphere(32, 64, radius=0.5)
    assert len(faces) == 3968
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]

    rng = np.random.default_rng(1234)
    pts = rng.uniform(-0.8, 0.8, size=(20_000, 3))

    t0 = time.perf_counter()
    winding = _solid_angle_winding(pts, a, b, c)
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0, f"WindingBVH took {elapsed:.2f}s on Q=20k, F=3968 (expected < 3.0s)"

    # Verify accuracy on a 200-point slice against exact brute-force.
    exact_sub = _solid_angle_winding_bruteforce(pts[:200], a, b, c)
    max_norm_err = float(np.max(np.abs(winding[:200] - exact_sub))) / (4.0 * np.pi)
    assert max_norm_err < 1e-3
    np.testing.assert_array_equal(
        np.abs(winding[:200]) > (2.0 * np.pi),
        np.abs(exact_sub) > (2.0 * np.pi),
    )


def test_blender_deep_preflight_winding_works_without_scipy_or_trimesh(monkeypatch):
    """Ensure standalone deep_preflight WindingIndex has zero scipy/trimesh dependency."""
    real_import = builtins.__import__

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in ("scipy", "trimesh"):
            raise ImportError(f"Blocked optional dependency: {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    dp = _load_deep_preflight()

    verts, faces = _make_uv_sphere(10, 20, radius=0.25)
    pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.6, 0.0, 0.0]], dtype=np.float64)
    idx = dp.WindingIndex(verts, faces)
    res = dp.winding_inside(pts, verts, faces, index=idx)
    np.testing.assert_array_equal(res, [True, True, False])

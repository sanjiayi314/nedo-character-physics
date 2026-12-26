"""CPU unit tests for mesh sanitizer, clearance checks, tetrahedralizer, skinning, and attachments."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from nedo_hybrid.sanitizer import (
    _get_ckdtree,
    _query_closest_mesh_numpy,
    _query_closest_mesh_numpy_bruteforce,
    _TriangleSpatialIndex,
    check_character_height,
    check_cloth_body_clearance,
    restore_orig_cloth_frames,
    sanitize_cloth_mesh,
)
from nedo_hybrid.tet_builder import (
    TetBuildResult,
    apply_barycentric_skinning,
    build_soft_body_tets,
    check_tet_quality,
    compute_barycentric_skinning,
    compute_body_attachments,
    ensure_positive_tet_volumes,
    evaluate_attachment_targets,
    extract_tet_boundary_faces,
    tetrahedralize_cage,
)


def _make_unit_cube_surface(
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    size: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = origin
    s = size
    verts = np.array(
        [
            [ox, oy, oz],
            [ox + s, oy, oz],
            [ox + s, oy + s, oz],
            [ox, oy + s, oz],
            [ox, oy, oz + s],
            [ox + s, oy, oz + s],
            [ox + s, oy + s, oz + s],
            [ox, oy + s, oz + s],
        ],
        dtype=np.float64,
    )
    # Outward-wound closed cube (12 triangles).
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_uv_sphere(
    radius: float = 0.5,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_lat: int = 8,
    n_lon: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    verts = [[cx, cy, cz + radius]]
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        st, ct = np.sin(theta), np.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append([cx + radius * st * np.cos(phi), cy + radius * st * np.sin(phi), cz + radius * ct])
    verts.append([cx, cy, cz - radius])
    south = len(verts) - 1

    faces = []
    # Top cap
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + jn])
    # Middle bands
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    # Bottom cap
    last_ring = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([last_ring + j, south, last_ring + jn])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_closed_hemisphere(
    radius: float = 0.08,
    base_y: float = 0.0,
    n_lat: int = 4,
    n_lon: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed hemisphere in Y-up (NeDO coords), flat base at y = base_y, dome at y >= base_y."""
    verts = [[0.0, base_y + radius, 0.0]]  # apex (idx 0)
    for i in range(1, n_lat + 1):
        theta = (0.5 * np.pi) * i / n_lat
        st, ct = np.sin(theta), np.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append([radius * st * np.cos(phi), base_y + radius * ct, radius * st * np.sin(phi)])
    base_center = len(verts)
    verts.append([0.0, base_y, 0.0])

    faces = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + jn, 1 + j])
    for i in range(n_lat - 1):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r0 + jn, r1 + jn])
            faces.append([r0 + j, r1 + jn, r1 + j])
    # Close flat bottom disk (outward normal -Y)
    rim = 1 + (n_lat - 1) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([base_center, rim + j, rim + jn])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


# ---------------------------------------------------------------------------
# Sanitizer tests
# ---------------------------------------------------------------------------


def test_sanitize_welds_duplicates_drops_degenerate_and_restores_losslessly():
    # Two valid triangles sharing edge (1, 2), plus:
    # - v4 duplicate of v1 within weld_eps (crossing grid cell boundary at 1.0!)
    # - v5, v6 forming a collinear zero-area degenerate triangle (orphaned after drop!)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],             # 0
            [1.0 - 2e-7, 0.0, 0.0],      # 1
            [0.0, 1.0, 0.0],             # 2
            [1.0, 1.0, 0.0],             # 3
            [1.0 + 2e-7, 0.0, 0.0],      # 4 (duplicate of 1 across 1.0 boundary)
            [5.0, 5.0, 0.0],             # 5 (used only by degenerate tri)
            [6.0, 5.0, 0.0],             # 6 (used only by degenerate tri)
            [7.0, 5.0, 0.0],             # 7 (used only by degenerate tri)
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [4, 3, 2],       # uses duplicate v4 instead of v1
            [0, 2, 1],       # duplicate overlapping face of [0, 1, 2]
            [5, 6, 7],       # collinear zero-area face
            [0, 0, 2],       # repeated vertex degenerate face
        ],
        dtype=np.int32,
    )

    res = sanitize_cloth_mesh(verts, faces, weld_eps=1e-6, min_area=1e-12)
    assert res.duplicate_verts_welded == 1
    assert res.dropped_degenerate_faces == 3
    assert res.non_manifold_edges == 0
    assert res.vertices.shape == (4, 3)
    assert res.faces.shape == (2, 3)
    assert res.sim_to_orig.shape == (8,)
    assert res.orig_to_sim.shape == (4,)
    assert res.sim_to_orig[1] == res.sim_to_orig[4]
    assert np.all(res.sim_to_orig[5:] == -1)

    # Simulate 3 frames of translation on sanitized mesh & restore losslessly
    t_frames = 3
    shifts = np.array([[[0.0, 0.0, 0.0]], [[0.1, -0.2, 0.3]], [[0.2, -0.4, 0.6]]], dtype=np.float32)
    sim_frames = res.vertices[None, :, :] + shifts
    fallback = verts[None, :, :] + shifts

    with pytest.raises(ValueError, match="fallback_orig_frames"):
        restore_orig_cloth_frames(sim_frames, res.sim_to_orig)

    restored = restore_orig_cloth_frames(sim_frames, res.sim_to_orig, fallback_orig_frames=fallback)
    assert restored.shape == (t_frames, len(verts), 3)
    np.testing.assert_allclose(restored[:, :5, :], fallback[:, :5, :], atol=1e-6)
    np.testing.assert_array_equal(restored[:, 5:, :], fallback[:, 5:, :])


def test_sanitize_non_manifold_edge_split_and_raise():
    # T-junction: 3 triangles sharing edge (0, 1)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [1.0, 0.0, 0.0],  # 1
            [0.5, 1.0, 0.0],  # 2
            [0.5, -1.0, 0.0], # 3
            [0.5, 0.0, 1.0],  # 4 (third fin attached to edge 0-1)
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 1, 4]], dtype=np.int32)

    with pytest.raises(ValueError, match="non-manifold"):
        sanitize_cloth_mesh(verts, faces, on_non_manifold="raise")

    res = sanitize_cloth_mesh(verts, faces, on_non_manifold="split")
    assert res.non_manifold_edges == 1
    assert len(res.faces) == 3
    assert len(res.vertices) == 7  # 5 original + 2 split seam verts for 3rd fin
    assert res.sim_to_orig.shape == (5,)
    assert res.orig_to_sim.shape == (7,)
    assert np.all(res.sim_to_orig >= 0)

    # Confirm EVERY edge in sanitized mesh has <= 2 incident faces
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in res.faces.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    assert max(edge_counts.values()) <= 2

    # Frame restoration back to original 5 vertices works without fallback
    sim_frames = np.stack([res.vertices, res.vertices + 0.25], axis=0)
    restored = restore_orig_cloth_frames(sim_frames, res.sim_to_orig)
    assert restored.shape == (2, 5, 3)
    np.testing.assert_allclose(restored[0], verts, atol=1e-6)
    np.testing.assert_allclose(restored[1], verts + 0.25, atol=1e-6)


def test_check_character_height_catches_mmd_scale_errors():
    ok_body = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 1.65]], dtype=np.float32)
    passed, h, msg = check_character_height(ok_body)
    assert passed is True
    assert h == pytest.approx(1.65, abs=1e-5)
    assert "OK" in msg

    mmd_unscaled = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 20.6]], dtype=np.float32)
    passed, h, msg = check_character_height(mmd_unscaled)
    assert passed is False
    assert h == pytest.approx(20.6, abs=1e-4)
    assert "0.08" in msg

    tiny_body = np.array([[0.0, 0.0, 0.0], [0.02, 0.02, 0.13]], dtype=np.float32)
    passed, h, _ = check_character_height(tiny_body)
    assert passed is False
    assert h == pytest.approx(0.13, abs=1e-5)


def test_check_cloth_body_clearance():
    body_v, body_f = _make_uv_sphere(radius=0.20, n_lat=8, n_lon=12)

    # Case 1: cloth outside by 6 mm (> min_gap=2.5 mm)
    cloth_ok, _ = _make_uv_sphere(radius=0.206, n_lat=6, n_lon=8)
    r_ok = check_cloth_body_clearance(cloth_ok, body_v, body_f, min_gap=0.0025)
    assert r_ok["passed"] is True
    assert r_ok["penetrating_count"] == 0
    assert r_ok["min_clearance"] >= 0.004

    # Case 2: cloth penetrating inside sphere
    cloth_pen = cloth_ok.copy()
    cloth_pen[0] = np.array([0.0, 0.0, 0.18])  # 20 mm inside body
    r_pen = check_cloth_body_clearance(cloth_pen, body_v, body_f, min_gap=0.0025)
    assert r_pen["passed"] is False
    assert r_pen["penetrating_count"] >= 1
    assert r_pen["max_penetration_mm"] > 10.0

    # Case 3: outside but tighter than min_gap=0.005
    cloth_tight = np.array([[0.0, 0.0, 0.201]], dtype=np.float64)
    r_tight = check_cloth_body_clearance(cloth_tight, body_v, body_f, min_gap=0.0025)
    assert r_tight["passed"] is False
    assert r_tight["penetrating_count"] == 0
    assert r_tight["below_min_gap_count"] == 1

    # Case 4: open (non-watertight) plane collider falls back to normal dot product
    plate_v = np.array([[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    plate_f = np.array([[3, 2, 1], [3, 1, 0]], dtype=np.int64)  # normal +Y
    r_open_ok = check_cloth_body_clearance(np.array([[0.0, 0.005, 0.0]]), plate_v, plate_f, min_gap=0.0025)
    assert r_open_ok["passed"] is True
    r_open_pen = check_cloth_body_clearance(np.array([[0.0, -0.002, 0.0]]), plate_v, plate_f, min_gap=0.0025)
    assert r_open_pen["passed"] is False
    assert r_open_pen["penetrating_count"] == 1


# ---------------------------------------------------------------------------
# Tetrahedralizer, quality, skinning & P0-3 attachment tests
# ---------------------------------------------------------------------------


def test_ensure_positive_tet_volumes_flips_inverted_and_rejects_degenerate():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 2.0, 0.0],  # coplanar with 0,1,2
        ],
        dtype=np.float32,
    )
    # First tet positive, second inverted (swapped 1 & 2)
    tets = np.array([[0, 1, 2, 3], [0, 2, 1, 3]], dtype=np.int64)
    fixed = ensure_positive_tet_volumes(verts, tets)
    assert fixed.dtype == np.int64
    assert tuple(fixed[0].tolist()) == (0, 1, 2, 3)
    assert tuple(fixed[1].tolist()) == (0, 1, 2, 3)

    # Zero-volume coplanar tet must raise ValueError
    degen = np.array([[0, 1, 2, 4]], dtype=np.int64)
    with pytest.raises(ValueError, match="degenerate"):
        ensure_positive_tet_volumes(verts, degen)


def test_check_tet_quality_regular_and_sliver():
    # Exact regular tetrahedron of edge length sqrt(2)
    reg_v = np.array(
        [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
        dtype=np.float64,
    )
    reg_t = ensure_positive_tet_volumes(reg_v, np.array([[0, 1, 2, 3]], dtype=np.int64))
    q = check_tet_quality(reg_v, reg_t)
    assert q["passed"] is True
    assert q["sliver_count"] == 0
    # Regular tet dihedral = arccos(1/3) ~= 70.5288 deg, R/L = sqrt(6)/4 ~= 0.61237
    assert q["min_dihedral_deg"] == pytest.approx(np.degrees(np.arccos(1.0 / 3.0)), abs=1e-4)
    assert q["max_radius_edge"] == pytest.approx(np.sqrt(6.0) / 4.0, abs=1e-4)

    # Flat sliver tet (4 vertices nearly coplanar)
    sliver_v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 1e-4]],
        dtype=np.float64,
    )
    sliver_t = ensure_positive_tet_volumes(sliver_v, np.array([[0, 1, 2, 3]], dtype=np.int64))
    qs = check_tet_quality(sliver_v, sliver_t, min_dihedral_deg=2.0, max_radius_edge=15.0)
    assert qs["passed"] is False
    assert qs["sliver_count"] == 1
    assert qs["min_dihedral_deg"] < 1.0


@pytest.mark.parametrize("backend", ["auto", "numpy"])
def test_tetrahedralize_cube_and_hemisphere(backend: str):
    # 1. Unit cube
    cube_v, cube_f = _make_unit_cube_surface(size=0.2)
    tet_v, tets = tetrahedralize_cage(cube_v, cube_f, edge_length_r=0.35, backend=backend)
    assert tet_v.dtype == np.float32
    assert tets.dtype == np.int64
    assert len(tets) >= 5

    # All strictly positive volume & sum matches cube volume 0.2^3 = 0.008
    v0 = tet_v[tets[:, 0]].astype(np.float64)
    vols = np.einsum(
        "ij,ij->i",
        np.cross(tet_v[tets[:, 1]] - v0, tet_v[tets[:, 2]] - v0),
        tet_v[tets[:, 3]] - v0,
    ) / 6.0
    assert np.all(vols > 0.0)
    assert vols.sum() == pytest.approx(0.2**3, rel=1e-3)

    bf = extract_tet_boundary_faces(tets)
    assert len(bf) >= 12
    qa = check_tet_quality(tet_v, tets)
    assert qa["passed"] is True
    assert qa["sliver_count"] == 0

    # 2. Closed soft hemisphere cage (M1a/M1b geometry)
    hemi_v, hemi_f = _make_closed_hemisphere(radius=0.08, base_y=0.004, n_lat=3, n_lon=10)
    h_tet_v, h_tets = tetrahedralize_cage(hemi_v, hemi_f, edge_length_r=0.30, backend=backend)
    assert len(h_tets) >= 10
    hv0 = h_tet_v[h_tets[:, 0]].astype(np.float64)
    h_vols = np.einsum(
        "ij,ij->i",
        np.cross(h_tet_v[h_tets[:, 1]] - hv0, h_tet_v[h_tets[:, 2]] - hv0),
        h_tet_v[h_tets[:, 3]] - hv0,
    ) / 6.0
    assert np.all(h_vols > 0.0)
    # Analytical hemisphere volume = 2/3 pi r^3 (faceted polyhedron is slightly smaller)
    exact_hemi = (2.0 / 3.0) * np.pi * (0.08**3)
    assert 0.65 * exact_hemi < h_vols.sum() <= 1.05 * exact_hemi


def test_barycentric_skinning_exact_and_rejects_outside_verts():
    cube_v, cube_f = _make_unit_cube_surface(origin=(0.0, 0.0, 0.0), size=0.2)
    tet_v, tets = tetrahedralize_cage(cube_v, cube_f, edge_length_r=0.35)

    # Target vertices: 3 inside/on boundary (masked True), 1 far outside (masked False)
    target_verts = np.array(
        [
            [0.10, 0.10, 0.10],    # interior
            [0.05, 0.15, 0.00],    # on boundary face
            [0.20, 0.10, 0.10],    # on +x face
            [5.00, 5.00, 5.00],    # outside, NOT in vgroup
        ],
        dtype=np.float32,
    )
    mask = np.array([True, True, True, False], dtype=bool)

    skin_tets, skin_weights = compute_barycentric_skinning(target_verts, tet_v, tets, mask)
    assert skin_tets.shape == (3, 4)
    assert skin_tets.dtype == np.int64
    assert skin_weights.shape == (3, 4)
    assert skin_weights.dtype == np.float32
    np.testing.assert_allclose(skin_weights.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(skin_weights >= -1e-6)

    reconstructed = apply_barycentric_skinning(tet_v, skin_tets, skin_weights)
    np.testing.assert_allclose(reconstructed, target_verts[mask], atol=1e-5)

    # Under affine deformation of tet mesh, skinned points follow exact affine map
    A = np.array([[1.1, 0.05, 0.0], [0.0, 0.95, 0.02], [-0.03, 0.0, 1.05]], dtype=np.float32)
    shift = np.array([0.3, -0.2, 0.1], dtype=np.float32)
    deformed_tet_v = tet_v @ A.T + shift
    deformed_skin = apply_barycentric_skinning(deformed_tet_v, skin_tets, skin_weights)
    expected_skin = target_verts[mask] @ A.T + shift
    np.testing.assert_allclose(deformed_skin, expected_skin, atol=1e-5)

    # P1-6: Boundary point within tol (5e-5 < 1e-4) snaps cleanly without extrapolation!
    near_boundary = target_verts.copy()
    near_boundary[2] = np.array([0.20005, 0.10, 0.10], dtype=np.float32)
    st_near, sw_near = compute_barycentric_skinning(near_boundary, tet_v, tets, mask, tol=1e-4)
    assert np.all(sw_near >= 0.0)
    np.testing.assert_allclose(sw_near.sum(axis=1), 1.0, atol=1e-6)
    rec_near = apply_barycentric_skinning(tet_v, st_near, sw_near)
    assert np.linalg.norm(rec_near[2] - near_boundary[2]) <= 1e-4 + 1e-6

    # P1-6: Masked vertex 1 mm outside cage (> 1e-4 tol) MUST raise ValueError!
    bad_targets = target_verts.copy()
    bad_targets[2] = np.array([0.201, 0.10, 0.10], dtype=np.float32)
    with pytest.raises(ValueError, match="outside the tetrahedral cage"):
        compute_barycentric_skinning(bad_targets, tet_v, tets, mask)


def test_tetrahedralize_default_edge_length_and_non_convex_cage():
    """Verify default edge_length_r=0.05 and non-convex L-shaped cage interior filtering."""
    # Extruded L-shaped prism in XY (z in [0, 0.1]):
    # Outer footprint: [0, 0.2] x [0, 0.2] minus concave corner (0.1, 0.2] x (0.1, 0.2]
    poly_2d = [
        (0.0, 0.0),  # 0
        (0.2, 0.0),  # 1
        (0.2, 0.1),  # 2
        (0.1, 0.1),  # 3 (reflex corner)
        (0.1, 0.2),  # 4
        (0.0, 0.2),  # 5
    ]
    z0, z1 = 0.0, 0.1
    verts = np.array(
        [[x, y, z0] for x, y in poly_2d] + [[x, y, z1] for x, y in poly_2d],
        dtype=np.float64,
    )
    # Triangulate L-polygon into 4 CCW triangles: (0,1,2), (0,2,3), (0,3,5), (3,4,5)
    cap_tris = [(0, 1, 2), (0, 2, 3), (0, 3, 5), (3, 4, 5)]
    faces = []
    # Bottom (-z, clockwise)
    for a, b, c in cap_tris:
        faces.append([a, c, b])
    # Top (+z, CCW)
    for a, b, c in cap_tris:
        faces.append([a + 6, b + 6, c + 6])
    # 6 side quads
    for i in range(6):
        j = (i + 1) % 6
        faces.append([i, j, j + 6])
        faces.append([i, j + 6, i + 6])
    faces_arr = np.asarray(faces, dtype=np.int64)

    tet_v, tets = tetrahedralize_cage(verts, faces_arr, edge_length_r=0.05)
    assert len(tets) >= 12
    # Analytical L-prism volume = 3 * (0.1 * 0.1) * 0.1 = 0.003
    v0 = tet_v[tets[:, 0]].astype(np.float64)
    vols = np.einsum(
        "ij,ij->i",
        np.cross(tet_v[tets[:, 1]] - v0, tet_v[tets[:, 2]] - v0),
        tet_v[tets[:, 3]] - v0,
    ) / 6.0
    assert np.all(vols > 0.0)
    assert vols.sum() == pytest.approx(0.003, rel=0.05)
    # Ensure NO tet centroid fell inside the concave cutout (x > 0.1 and y > 0.1)
    centroids = tet_v[tets].mean(axis=1)
    in_concave_cutout = (centroids[:, 0] > 0.105) & (centroids[:, 1] > 0.105)
    assert not np.any(in_concave_cutout)


def test_tetrahedralize_subdivided_box_volume_conservation_and_interior_coverage():
    """Regression test for pure-NumPy Bowyer-Watson on a subdivided box (26 surface verts).

    Verifies exact volume conservation (no overlapping/folded tets) and 100% interior
    barycentric coverage including the exact point reported by headless Blender tests.
    """
    xs = np.linspace(-0.11, 0.11, 3)
    ys = np.linspace(0.99, 1.41, 3)
    zs = np.linspace(0.108, 0.170, 3)

    # Build 26 boundary vertices and 48 outward triangles of a 2x2x2 subdivided box.
    vert_map: dict[tuple[int, int, int], int] = {}
    verts_list: list[list[float]] = []

    def vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in vert_map:
            vert_map[key] = len(verts_list)
            verts_list.append([float(xs[ix]), float(ys[iy]), float(zs[iz])])
        return vert_map[key]

    faces_list: list[list[int]] = []
    # -z (iz=0) & +z (iz=2)
    for ix in range(2):
        for iy in range(2):
            v00, v10, v11, v01 = vid(ix, iy, 0), vid(ix + 1, iy, 0), vid(ix + 1, iy + 1, 0), vid(ix, iy + 1, 0)
            faces_list.extend([[v00, v11, v10], [v00, v01, v11]])
            v00, v10, v11, v01 = vid(ix, iy, 2), vid(ix + 1, iy, 2), vid(ix + 1, iy + 1, 2), vid(ix, iy + 1, 2)
            faces_list.extend([[v00, v10, v11], [v00, v11, v01]])
    # -y (iy=0) & +y (iy=2)
    for ix in range(2):
        for iz in range(2):
            v00, v10, v11, v01 = vid(ix, 0, iz), vid(ix + 1, 0, iz), vid(ix + 1, 0, iz + 1), vid(ix, 0, iz + 1)
            faces_list.extend([[v00, v10, v11], [v00, v11, v01]])
            v00, v10, v11, v01 = vid(ix, 2, iz), vid(ix + 1, 2, iz), vid(ix + 1, 2, iz + 1), vid(ix, 2, iz + 1)
            faces_list.extend([[v00, v11, v10], [v00, v01, v11]])
    # -x (ix=0) & +x (ix=2)
    for iy in range(2):
        for iz in range(2):
            v00, v10, v11, v01 = vid(0, iy, iz), vid(0, iy + 1, iz), vid(0, iy + 1, iz + 1), vid(0, iy, iz + 1)
            faces_list.extend([[v00, v11, v10], [v00, v01, v11]])
            v00, v10, v11, v01 = vid(2, iy, iz), vid(2, iy + 1, iz), vid(2, iy + 1, iz + 1), vid(2, iy, iz + 1)
            faces_list.extend([[v00, v10, v11], [v00, v11, v01]])

    cv = np.asarray(verts_list, dtype=np.float64)
    cf = np.asarray(faces_list, dtype=np.int64)
    assert len(cv) == 26
    assert len(cf) == 48

    tet_v, tets = tetrahedralize_cage(cv, cf, edge_length_r=0.05, backend="numpy")
    v0 = tet_v[tets[:, 0]].astype(np.float64)
    vols = np.einsum(
        "ij,ij->i",
        np.cross(tet_v[tets[:, 1]] - v0, tet_v[tets[:, 2]] - v0),
        tet_v[tets[:, 3]] - v0,
    ) / 6.0
    assert np.all(vols > 0.0)

    exact_vol = (0.11 - (-0.11)) * (1.41 - 0.99) * (0.170 - 0.108)
    assert vols.sum() == pytest.approx(exact_vol, rel=1e-4)

    # Dense interior probe grid + exact reported point [-0.049, 1.05, 0.12]
    px, py, pz = np.meshgrid(
        np.linspace(-0.10, 0.10, 5),
        np.linspace(1.00, 1.40, 5),
        np.linspace(0.112, 0.166, 4),
        indexing="ij",
    )
    probes = np.vstack(
        (
            np.array([[-0.049, 1.05, 0.12]], dtype=np.float32),
            np.column_stack((px.ravel(), py.ravel(), pz.ravel())).astype(np.float32),
        )
    )
    mask = np.ones(len(probes), dtype=bool)
    skin_tets, skin_weights = compute_barycentric_skinning(probes, tet_v, tets, mask, tol=1e-4)
    reconstructed = apply_barycentric_skinning(tet_v, skin_tets, skin_weights)
    np.testing.assert_allclose(reconstructed, probes, atol=1e-5)


def test_body_attachments_enforce_p0_3_clearance_and_rigid_tracking():
    # Horizontal rigid body plate in Y-up (NeDO coords), outward normal = +Y
    body_v = np.array(
        [
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [0.5, 0.0, 0.5],
            [-0.5, 0.0, 0.5],
        ],
        dtype=np.float32,
    )
    # Winding so (v1-v0) x (v2-v0) points along +Y:
    # (-0.5,0,-0.5) -> (0.5,0,0.5) x (0.5,0,-0.5) => check cross:
    # e1 = (1, 0, 0), e2 = (0, 0, -1) => e1 x e2 = (0, +1, 0)!
    body_f = np.array([[3, 2, 1], [3, 1, 0]], dtype=np.int64)

    tet_verts = np.array(
        [
            [0.0, 0.001, 0.0],    # 1 mm above plate -> clamped to 3.5 mm (P0-3!)
            [0.1, -0.002, 0.1],   # 2 mm penetrating -> clamped to 3.5 mm (P0-3!)
            [-0.1, 0.010, -0.1],  # 10 mm above plate -> preserved exactly!
            [0.0, 0.050, 0.0],    # unpinned free vertex
        ],
        dtype=np.float32,
    )
    pin_mask = np.array([True, True, True, False], dtype=bool)

    att_ids, att_bary, att_offsets = compute_body_attachments(
        tet_verts, pin_mask, body_v, body_f, min_normal_offset=0.0035
    )
    assert att_ids.shape == (3, 3)
    assert att_ids.dtype == np.int64
    assert att_bary.shape == (3, 3)
    assert att_bary.dtype == np.float32
    assert att_offsets.shape == (3, 3)
    assert att_offsets.dtype == np.float32

    # P0-3: all normal offsets >= 3.5 mm
    assert np.all(att_offsets[:, 2] >= 0.0035 - 1e-7)
    assert att_offsets[0, 2] == pytest.approx(0.0035, abs=1e-6)
    assert att_offsets[1, 2] == pytest.approx(0.0035, abs=1e-6)
    assert att_offsets[2, 2] == pytest.approx(0.0100, abs=1e-6)

    targets_rest = evaluate_attachment_targets(body_v, att_ids, att_bary, att_offsets)
    np.testing.assert_allclose(targets_rest[0], [0.0, 0.0035, 0.0], atol=1e-6)
    np.testing.assert_allclose(targets_rest[1], [0.1, 0.0035, 0.1], atol=1e-6)
    np.testing.assert_allclose(targets_rest[2], [-0.1, 0.010, -0.1], atol=1e-6)

    # Under arbitrary 3D rigid body rotation + translation, targets track rigidly!
    angle = 0.7
    R = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_vec = np.array([0.4, 1.2, -0.3], dtype=np.float64)
    body_moved = (body_v.astype(np.float64) @ R.T + t_vec).astype(np.float32)
    targets_moved = evaluate_attachment_targets(body_moved, att_ids, att_bary, att_offsets)
    expected_moved = (targets_rest.astype(np.float64) @ R.T + t_vec).astype(np.float32)
    np.testing.assert_allclose(targets_moved, expected_moved, atol=1e-5)


def test_build_soft_body_tets_end_to_end():
    # Closed soft hemisphere sitting at y=0.004 above a body plate at y=0.0
    cage_v, cage_f = _make_closed_hemisphere(radius=0.06, base_y=0.004, n_lat=3, n_lon=8)
    cage_pin_mask = cage_v[:, 1] <= 0.0041  # pin base disk

    body_v = np.array(
        [[-0.3, 0.0, -0.3], [0.3, 0.0, -0.3], [0.3, 0.0, 0.3], [-0.3, 0.0, 0.3]],
        dtype=np.float32,
    )
    body_f = np.array([[3, 2, 1], [3, 1, 0]], dtype=np.int64)

    # Target body mesh has points inside the hemisphere + an unmasked distant vertex
    target_v = np.array(
        [
            [0.0, 0.02, 0.0],
            [0.01, 0.03, 0.01],
            [-0.01, 0.025, -0.01],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    target_mask = np.array([True, True, True, False], dtype=bool)

    res = build_soft_body_tets(
        cage_v,
        cage_f,
        cage_pin_mask,
        body_v,
        body_f,
        target_v,
        target_mask,
        edge_length_r=0.35,
        min_normal_offset=0.0035,
    )
    assert isinstance(res, TetBuildResult)
    assert res.vertices.dtype == np.float32
    assert res.tets.dtype == np.int64
    assert len(res.boundary_faces) > 0
    assert int(res.pin_mask.sum()) >= int(cage_pin_mask.sum())
    assert len(res.attachment_body_ids) == int(res.pin_mask.sum())
    assert np.all(res.attachment_offsets[:, 2] >= 0.0035 - 1e-7)
    assert res.skin_tets.shape == (3, 4)
    assert res.skin_weights.shape == (3, 4)
    assert res.quality_stats["min_volume"] > 0.0
    assert res.quality_stats["num_pinned"] == int(res.pin_mask.sum())
    assert res.quality_stats["passed"] is True
    assert res.quality_stats["sliver_count"] == 0
    np.testing.assert_allclose(
        apply_barycentric_skinning(res.vertices, res.skin_tets, res.skin_weights),
        target_v[target_mask],
        atol=1e-5,
    )


def test_build_soft_body_tets_rest_pin_snap_and_max_pin_snap_guard():
    """P1-1: Clamped rest pins snap cleanly onto targets0 before skinning, or reject if > max_pin_snap."""
    # Hemisphere base sits at y=0.0015 (2.0 mm below min_normal_offset=0.0035 -> 2.0 mm snap <= 5 mm).
    cage_v, cage_f = _make_closed_hemisphere(radius=0.06, base_y=0.0015, n_lat=3, n_lon=8)
    cage_pin_mask = cage_v[:, 1] <= 0.0016

    body_v = np.array(
        [[-0.3, 0.0, -0.3], [0.3, 0.0, -0.3], [0.3, 0.0, 0.3], [-0.3, 0.0, 0.3]],
        dtype=np.float32,
    )
    body_f = np.array([[3, 2, 1], [3, 1, 0]], dtype=np.int64)
    target_v = np.array([[0.0, 0.02, 0.0], [0.01, 0.03, 0.01]], dtype=np.float32)
    target_mask = np.array([True, True], dtype=bool)

    res = build_soft_body_tets(
        cage_v,
        cage_f,
        cage_pin_mask,
        body_v,
        body_f,
        target_v,
        target_mask,
        edge_length_r=0.35,
        min_normal_offset=0.0035,
        max_pin_snap=0.005,
    )
    targets0 = evaluate_attachment_targets(
        body_v, res.attachment_body_ids, res.attachment_barycentric, res.attachment_offsets
    )
    np.testing.assert_allclose(res.vertices[res.pin_mask], targets0, atol=1e-6)
    assert res.quality_stats["max_pin_jump_mm"] == pytest.approx(2.0, abs=0.05)
    assert res.quality_stats["num_pinned"] == int(res.pin_mask.sum())
    assert res.quality_stats["skin_tol"] == pytest.approx(1e-4)

    # Exceeding max_pin_snap (e.g. base penetrating -0.006 -> 9.5 mm jump > 5 mm) raises ValueError!
    deep_cage_v, deep_cage_f = _make_closed_hemisphere(radius=0.06, base_y=-0.006, n_lat=3, n_lon=8)
    deep_pin_mask = deep_cage_v[:, 1] <= -0.0059
    with pytest.raises(ValueError, match="max_pin_snap"):
        build_soft_body_tets(
            deep_cage_v,
            deep_cage_f,
            deep_pin_mask,
            body_v,
            body_f,
            target_v,
            target_mask,
            edge_length_r=0.35,
            min_normal_offset=0.0035,
            max_pin_snap=0.005,
        )

    # P1-A: Pin snap within max_pin_snap that pushes pinned base PAST front face MUST raise
    # ValueError (detecting tet inversion) instead of silently flipping inverted tetrahedra!
    thin_box_v, thin_box_f = _make_unit_cube_surface(origin=(0.0, 0.0, 0.0), size=1.0)
    # 2 mm thick slab in Y: back at y=0.0005, front at y=0.0025; min_normal_offset=0.0035 snaps back
    # by +3.0 mm (<= max_pin_snap=5 mm) to y=0.0035, strictly past the front face at y=0.0025!
    thin_box_v = thin_box_v * np.array([0.04, 0.002, 0.04]) + np.array([-0.02, 0.0005, -0.02])
    thin_pin_mask = thin_box_v[:, 1] <= 0.0006
    thin_target_v = np.array([[0.0, 0.0015, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="inverts .* tetrahedra"):
        build_soft_body_tets(
            thin_box_v,
            thin_box_f,
            thin_pin_mask,
            body_v,
            body_f,
            thin_target_v,
            np.array([True], dtype=bool),
            edge_length_r=0.5,
            min_normal_offset=0.0035,
            max_pin_snap=0.005,
            strict_quality=False,
        )


def test_build_soft_body_tets_empty_pin_transfer_and_strict_quality_and_vol_floor():
    """P1-2 & P1-3: Reject empty pin transfer, enforce strict_quality gate, and relative vol floor."""
    cage_v, cage_f = _make_closed_hemisphere(radius=0.06, base_y=0.004, n_lat=3, n_lon=8)
    cage_pin_mask = cage_v[:, 1] <= 0.0041
    body_v = np.array(
        [[-0.3, 0.0, -0.3], [0.3, 0.0, -0.3], [0.3, 0.0, 0.3], [-0.3, 0.0, 0.3]],
        dtype=np.float32,
    )
    body_f = np.array([[3, 2, 1], [3, 1, 0]], dtype=np.int64)
    target_v = np.array([[0.0, 0.02, 0.0]], dtype=np.float32)
    target_mask = np.array([True], dtype=bool)

    # Empty pin transfer: pin an orphan cage vertex far from the closed cage -> 0 tet verts match!
    cage_v_extra = np.vstack((cage_v, np.array([[5.0, 5.0, 5.0]], dtype=np.float64)))
    orphan_pin_mask = np.zeros(len(cage_v_extra), dtype=bool)
    orphan_pin_mask[-1] = True
    with pytest.raises(ValueError, match="0 generated tet vertices matched"):
        build_soft_body_tets(
            cage_v_extra,
            cage_f,
            orphan_pin_mask,
            body_v,
            body_f,
            target_v,
            target_mask,
            edge_length_r=0.35,
            pin_match_tol=1e-3,
        )

    # strict_quality=True rejects when min_dihedral_deg threshold is violated; strict_quality=False allows it
    with pytest.raises(ValueError, match="failed quality gate"):
        build_soft_body_tets(
            cage_v,
            cage_f,
            cage_pin_mask,
            body_v,
            body_f,
            target_v,
            target_mask,
            edge_length_r=0.35,
            min_dihedral_deg=80.0,
            strict_quality=True,
        )
    res_relaxed = build_soft_body_tets(
        cage_v,
        cage_f,
        cage_pin_mask,
        body_v,
        body_f,
        target_v,
        target_mask,
        edge_length_r=0.35,
        min_dihedral_deg=80.0,
        strict_quality=False,
    )
    assert res_relaxed.quality_stats["sliver_count"] > 0

    # Relative min-volume floor in ensure_positive_tet_volumes rejects near-zero 1e-14*diag^3 sliver
    tiny_v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.2, 1e-14]],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="floor="):
        ensure_positive_tet_volumes(tiny_v, np.array([[0, 1, 2, 3]], dtype=np.int64))


def test_tetrahedralize_auto_warns_and_falls_back_on_backend_error_and_remesh_skin_tol(
    monkeypatch: pytest.MonkeyPatch,
):
    """P1-4 & P1-5: Non-ImportError failure warns & falls back; remeshing adapts default skin_tol."""
    cube_v, cube_f = _make_unit_cube_surface(origin=(0.0, 0.0, 0.0), size=0.2)

    # 1. Inject a broken wildmeshing module raising RuntimeError -> auto warns & falls back cleanly
    broken_wm = types.ModuleType("wildmeshing")

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated wildmeshing API mismatch")

    broken_wm.tetwild = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wildmeshing", broken_wm)

    with pytest.warns(RuntimeWarning, match="wildmeshing.*failed"):
        tv, tets = tetrahedralize_cage(cube_v, cube_f, edge_length_r=0.35, backend="auto")
    assert len(tets) >= 5

    # 2. Inject a working mock pytetwild backend -> build_soft_body_tets adapts skin_tol = max(1e-4, 2e-3*diag)
    ref_tv, ref_tets = tetrahedralize_cage(cube_v, cube_f, edge_length_r=0.35, backend="numpy")
    fake_ptw = types.ModuleType("pytetwild")
    fake_ptw.tetrahedralize = lambda _v, _f, **_kw: (ref_tv.copy(), ref_tets.copy())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pytetwild", fake_ptw)

    body_v = np.array(
        [[-0.5, -0.01, -0.5], [0.5, -0.01, -0.5], [0.5, -0.01, 0.5], [-0.5, -0.01, 0.5]],
        dtype=np.float32,
    )
    body_f = np.array([[3, 2, 1], [3, 1, 0]], dtype=np.int64)
    pin_mask = cube_v[:, 1] <= 1e-6
    # Place target vertex 0.4 mm outside +x face (0.2004): > 1e-4 default, but < 2e-3 * diag (0.69 mm)!
    target_v = np.array([[0.2004, 0.10, 0.10]], dtype=np.float32)
    target_mask = np.array([True], dtype=bool)

    with pytest.warns(RuntimeWarning, match="wildmeshing.*failed"):
        res = build_soft_body_tets(
            cube_v,
            cube_f,
            pin_mask,
            body_v,
            body_f,
            target_v,
            target_mask,
            edge_length_r=0.35,
            min_normal_offset=0.0035,
            skin_tol=None,
            backend="auto",
        )
    expected_diag = float(np.linalg.norm(cube_v.max(axis=0) - cube_v.min(axis=0)))
    assert res.quality_stats["backend"] == "pytetwild"
    assert res.quality_stats["skin_tol"] == pytest.approx(max(1e-4, 2e-3 * expected_diag))
    assert np.all(res.skin_weights >= 0.0)
    np.testing.assert_allclose(res.skin_weights.sum(axis=1), 1.0, atol=1e-6)


def test_body_attachments_pseudonormal_on_convex_ridge():
    """Exterior pin near a convex cube edge/vertex must not be falsely snapped as penetrating."""
    cube_v, cube_f = _make_unit_cube_surface(origin=(0.0, 0.0, 0.0), size=0.2)
    # Place exterior pins cleanly >= 10 mm outside a convex edge and corner where one adjacent
    # face normal has negative or zero dot product with (p - closest).
    tet_verts = np.array(
        [
            [0.215, 0.215, 0.10],   # 21.2 mm outside (+X, +Y) edge
            [0.212, 0.212, 0.212],  # 20.8 mm outside (+X, +Y, +Z) corner
            [0.198, 0.10, 0.10],    # 2 mm INSIDE +X face -> must be pushed out to +3.5 mm!
        ],
        dtype=np.float32,
    )
    pin_mask = np.array([True, True, True], dtype=bool)
    att_ids, att_bary, att_offsets = compute_body_attachments(
        tet_verts, pin_mask, cube_v, cube_f, min_normal_offset=0.0035
    )
    targets = evaluate_attachment_targets(cube_v, att_ids, att_bary, att_offsets)

    # Exterior edge & corner pins stay untouched (0 mm jump!)
    np.testing.assert_allclose(targets[0], tet_verts[0], atol=1e-5)
    np.testing.assert_allclose(targets[1], tet_verts[1], atol=1e-5)
    # Interior pin pushed cleanly outside +X face to x = 0.2 + 0.0035
    np.testing.assert_allclose(targets[2], [0.2035, 0.10, 0.10], atol=1e-5)


def test_build_soft_body_tets_recovers_from_wildmeshing_sliver_flake(
    monkeypatch: pytest.MonkeyPatch,
):
    """Auto backend retries/falls back cleanly if wildmeshing emits a single borderline sliver."""
    cube_v, cube_f = _make_unit_cube_surface(origin=(0.0, 0.0, 0.0), size=0.2)
    ref_tv, ref_tets = tetrahedralize_cage(cube_v, cube_f, edge_length_r=0.35, backend="numpy")

    # Append a tiny 1.1-deg boundary sliver onto one cube face so wildmeshing trips strict_quality.
    sliver_v = np.vstack((ref_tv, np.array([[0.10, 0.2015, 0.10]], dtype=np.float32)))
    top_idx = [int(i) for i in range(len(ref_tv)) if abs(float(ref_tv[i, 1]) - 0.2) < 1e-5]
    # Pick 3 non-collinear top-face vertices
    a, b, c = top_idx[0], top_idx[1], top_idx[2]
    sliver_t = np.vstack((ref_tets, np.array([[a, b, c, len(ref_tv)]], dtype=np.int64)))

    flaky_wm = types.ModuleType("wildmeshing")
    flaky_wm.tetrahedralize = lambda _v, _f, **_kw: (sliver_v.copy(), sliver_t.copy())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wildmeshing", flaky_wm)

    body_v = np.array(
        [[-0.5, -0.01, -0.5], [0.5, -0.01, -0.5], [0.5, -0.01, 0.5], [-0.5, -0.01, 0.5]],
        dtype=np.float32,
    )
    body_f = np.array([[3, 2, 1], [3, 1, 0]], dtype=np.int64)
    pin_mask = cube_v[:, 1] <= 1e-6
    target_v = np.array([[0.10, 0.10, 0.10]], dtype=np.float32)
    target_mask = np.array([True], dtype=bool)

    with pytest.warns(RuntimeWarning, match="retrying with backend"):
        res = build_soft_body_tets(
            cube_v,
            cube_f,
            pin_mask,
            body_v,
            body_f,
            target_v,
            target_mask,
            edge_length_r=0.35,
            min_normal_offset=0.0035,
            strict_quality=True,
            backend="auto",
        )
    assert res.quality_stats["passed"] is True
    assert res.quality_stats["sliver_count"] == 0
    assert res.quality_stats["backend"] in {"scipy", "numpy"}


def test_query_closest_mesh_indexed_matches_bruteforce_mixed_scales_and_edge_cases():
    """Indexed _query_closest_mesh_numpy matches brute-force within 1e-12 on mixed-scale meshes and edge cases."""
    # Build a mesh with many small triangles (sphere) plus two oversized floor triangles (>> 4x median radius).
    s_verts, s_faces = _make_uv_sphere(radius=0.12, center=(0.0, 0.0, 0.25), n_lat=8, n_lon=12)
    big_verts = np.array(
        [
            [-3.0, -3.0, 0.0],
            [3.0, -3.0, 0.0],
            [3.0, 3.0, 0.0],
            [-3.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    offset = len(s_verts)
    big_faces = np.array(
        [[offset + 0, offset + 1, offset + 2], [offset + 0, offset + 2, offset + 3]],
        dtype=np.int64,
    )
    verts = np.vstack((s_verts, big_verts))
    faces = np.vstack((s_faces, big_faces))

    # Confirm both small and large buckets are populated when SciPy is present.
    index = _TriangleSpatialIndex(verts, faces)
    if _get_ckdtree() is not None:
        assert len(index.small_idx) > 0
        assert len(index.large_idx) == 2

    rng = np.random.default_rng(123)
    # Mix of points near small sphere, right above oversized floor, and far away.
    q_pts = np.vstack(
        (
            rng.uniform([-0.2, -0.2, 0.1], [0.2, 0.2, 0.4], size=(80, 3)),
            rng.uniform([-2.5, -2.5, -0.05], [2.5, 2.5, 0.05], size=(80, 3)),
            np.array([[10.0, -8.0, 5.0], [0.0, 0.0, 0.0], [1.5, 1.5, 0.01]], dtype=np.float64),
        )
    )

    c_pts, tri_ids, bary, dists = _query_closest_mesh_numpy(q_pts, verts, faces)
    ref_pts, _ref_ids, _ref_bary, ref_dists = _query_closest_mesh_numpy_bruteforce(
        q_pts, verts, faces
    )

    np.testing.assert_allclose(dists, ref_dists, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(c_pts, ref_pts, atol=1e-12, rtol=0.0)
    assert np.all(bary >= -1e-12)
    np.testing.assert_allclose(bary.sum(axis=1), 1.0, atol=1e-12)
    reconstructed = (
        bary[:, 0:1] * verts[faces[tri_ids, 0]]
        + bary[:, 1:2] * verts[faces[tri_ids, 1]]
        + bary[:, 2:3] * verts[faces[tri_ids, 2]]
    )
    np.testing.assert_allclose(reconstructed, c_pts, atol=1e-12)

    # Edge case 1: empty query array.
    empty_q = np.empty((0, 3), dtype=np.float64)
    e_pts, e_ids, e_bary, e_dists = _query_closest_mesh_numpy(empty_q, verts, faces)
    assert e_pts.shape == (0, 3) and e_pts.dtype == np.float64
    assert e_ids.shape == (0,) and e_ids.dtype == np.int64
    assert e_bary.shape == (0, 3) and e_bary.dtype == np.float64
    assert e_dists.shape == (0,) and e_dists.dtype == np.float64

    # Edge case 2: single-triangle mesh.
    tri_v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    tri_f = np.array([[0, 1, 2]], dtype=np.int64)
    single_q = np.array([[0.25, 0.25, 0.5], [-1.0, -1.0, 0.0]], dtype=np.float64)
    s_pts, s_ids, s_bary, s_dists = _query_closest_mesh_numpy(single_q, tri_v, tri_f)
    sr_pts, sr_ids, sr_bary, sr_dists = _query_closest_mesh_numpy_bruteforce(
        single_q, tri_v, tri_f
    )
    np.testing.assert_allclose(s_dists, sr_dists, atol=1e-12)
    np.testing.assert_allclose(s_pts, sr_pts, atol=1e-12)
    np.testing.assert_array_equal(s_ids, sr_ids)
    np.testing.assert_allclose(s_bary, sr_bary, atol=1e-12)

    # Edge case 3: degenerate (collinear and zero-radius) triangles mixed with a valid triangle.
    deg_v = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],  # collinear with 0, 1
            [0.5, 0.5, 0.0],
            [5.0, 5.0, 5.0],  # collapsed single-point triangle
        ],
        dtype=np.float64,
    )
    deg_f = np.array([[0, 1, 2], [4, 4, 4], [0, 1, 3]], dtype=np.int64)
    deg_q = np.array([[0.5, 0.2, 0.3], [5.0, 5.0, 5.2], [1.8, 0.0, 0.1]], dtype=np.float64)
    d_pts, _d_ids, _d_bary, d_dists = _query_closest_mesh_numpy(deg_q, deg_v, deg_f)
    dr_pts, _dr_ids, _dr_bary, dr_dists = _query_closest_mesh_numpy_bruteforce(
        deg_q, deg_v, deg_f
    )
    np.testing.assert_allclose(d_dists, dr_dists, atol=1e-12)
    np.testing.assert_allclose(d_pts, dr_pts, atol=1e-12)


def test_compute_barycentric_skinning_indexed_matches_fallback_and_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
):
    """Indexed skinning matches pure-NumPy fallback on interior, near-boundary, and outside vertices."""
    cube_v, cube_f = _make_unit_cube_surface(origin=(0.0, 0.0, 0.0), size=0.2)
    tet_v, tets = tetrahedralize_cage(cube_v, cube_f, edge_length_r=0.25)

    # Append one oversized tet (radius >> 4x median) to exercise the large_tets bucket too.
    big_v = np.array(
        [
            [2.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [2.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    off = len(tet_v)
    tet_v_mix = np.vstack((tet_v.astype(np.float64), big_v))
    tets_mix = np.vstack((tets, np.array([[off, off + 1, off + 2, off + 3]], dtype=np.int64)))

    rng = np.random.default_rng(7)
    interior_small = rng.uniform([0.01, 0.01, 0.01], [0.19, 0.19, 0.19], size=(20, 3))
    interior_large = np.array([[2.2, 0.2, 0.2], [2.5, 0.3, 0.3]], dtype=np.float64)
    near_boundary = np.array(
        [
            [0.20005, 0.10, 0.10],
            [-0.00004, 0.05, 0.15],
            [0.10, 0.20006, 0.10],
        ],
        dtype=np.float64,
    )
    targets = np.vstack((interior_small, interior_large, near_boundary))
    mask = np.ones(len(targets), dtype=bool)

    st_idx, sw_idx = compute_barycentric_skinning(targets, tet_v_mix, tets_mix, mask, tol=1e-4)

    # Run with SciPy masked to force the pure-NumPy fallback path.
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.spatial", None)
    st_np, sw_np = compute_barycentric_skinning(targets, tet_v_mix, tets_mix, mask, tol=1e-4)

    np.testing.assert_array_equal(st_idx, st_np)
    np.testing.assert_allclose(sw_idx, sw_np, atol=1e-6)

    # Verify identical ValueError diagnostic for outside vertices beyond tolerance.
    outside_targets = np.vstack((targets, np.array([[0.25, 0.10, 0.10], [-0.02, 0.10, 0.10]])))
    outside_mask = np.ones(len(outside_targets), dtype=bool)
    with pytest.raises(ValueError) as exc_np:
        compute_barycentric_skinning(outside_targets, tet_v_mix, tets_mix, outside_mask, tol=1e-4)

    monkeypatch.undo()
    with pytest.raises(ValueError) as exc_idx:
        compute_barycentric_skinning(outside_targets, tet_v_mix, tets_mix, outside_mask, tol=1e-4)

    assert str(exc_idx.value) == str(exc_np.value)
    assert "outside the tetrahedral cage" in str(exc_idx.value)


def test_compute_barycentric_skinning_batches_boundary_queries(
    monkeypatch: pytest.MonkeyPatch,
):
    """compute_barycentric_skinning calls _query_closest_mesh_numpy at most once per call."""
    import nedo_hybrid.tet_builder as tb

    cube_v, cube_f = _make_unit_cube_surface(origin=(0.0, 0.0, 0.0), size=0.2)
    tet_v, tets = tetrahedralize_cage(cube_v, cube_f, edge_length_r=0.35)

    calls: list[int] = []
    orig_query = tb._query_closest_mesh_numpy

    def _counting_query(q_pts, mv, mf):
        calls.append(len(q_pts))
        return orig_query(q_pts, mv, mf)

    monkeypatch.setattr(tb, "_query_closest_mesh_numpy", _counting_query)

    # 1. All interior vertices -> 0 boundary queries.
    interior = np.array([[0.05, 0.05, 0.05], [0.10, 0.10, 0.10], [0.15, 0.15, 0.15]])
    compute_barycentric_skinning(interior, tet_v, tets, np.ones(len(interior), dtype=bool))
    assert calls == []

    # 2. Many near-boundary vertices -> exactly 1 batched boundary query.
    n_near = 25
    near = np.column_stack(
        [
            np.full(n_near, 0.20005),
            np.linspace(0.02, 0.18, n_near),
            np.linspace(0.02, 0.18, n_near),
        ]
    )
    mixed = np.vstack((interior, near))
    st, sw = compute_barycentric_skinning(
        mixed, tet_v, tets, np.ones(len(mixed), dtype=bool), tol=1e-4
    )
    assert calls == [n_near]
    assert st.shape == (len(mixed), 4)
    assert np.all(sw >= 0.0)

    # 3. Many far-outside vertices -> still exactly 1 batched boundary query before ValueError.
    calls.clear()
    n_out = 15
    far = np.column_stack(
        [
            np.full(n_out, 0.30),
            np.linspace(0.02, 0.18, n_out),
            np.linspace(0.02, 0.18, n_out),
        ]
    )
    with pytest.raises(ValueError, match="outside the tetrahedral cage"):
        compute_barycentric_skinning(
            far, tet_v, tets, np.ones(len(far), dtype=bool), tol=1e-4
        )
    assert calls == [n_out]


def test_spatial_index_and_skinning_fallback_without_scipy(
    monkeypatch: pytest.MonkeyPatch,
):
    """Masking scipy cleanly falls back to pure NumPy without ImportError."""
    cube_v, cube_f = _make_unit_cube_surface(origin=(0.0, 0.0, 0.0), size=0.2)
    tet_v, tets = tetrahedralize_cage(cube_v, cube_f, edge_length_r=0.35)
    q_pts = np.array(
        [[0.13, 0.08, 0.04], [0.20005, 0.10, 0.10], [0.50, 0.50, 0.50]],
        dtype=np.float64,
    )
    skin_pts = np.array([[0.10, 0.10, 0.10], [0.20005, 0.10, 0.10]], dtype=np.float64)
    skin_mask = np.array([True, True], dtype=bool)

    ref_c, _ref_t, _ref_b, ref_d = _query_closest_mesh_numpy(q_pts, cube_v, cube_f)
    ref_st, ref_sw = compute_barycentric_skinning(
        skin_pts, tet_v, tets, skin_mask, tol=1e-4
    )

    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.spatial", None)
    assert _get_ckdtree() is None

    fb_c, _fb_t, _fb_b, fb_d = _query_closest_mesh_numpy(q_pts, cube_v, cube_f)
    fb_st, fb_sw = compute_barycentric_skinning(
        skin_pts, tet_v, tets, skin_mask, tol=1e-4
    )

    np.testing.assert_allclose(fb_d, ref_d, atol=1e-12)
    np.testing.assert_allclose(fb_c, ref_c, atol=1e-12)
    np.testing.assert_array_equal(fb_st, ref_st)
    np.testing.assert_allclose(fb_sw, ref_sw, atol=1e-6)


def test_v090_spatial_exact_tie_preserves_original_face_id(monkeypatch):
    # Repeated/coincident triangles deliberately carry distinct face identities.
    # The centroid tree is free to return any of these equal candidates.
    v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    faces = np.tile(np.array([[0,1,2]], dtype=np.int64), (33,1))
    q = np.array([[.25,.25,.1],[.5,0.,0.],[0.,0.,0.]])
    expected = _query_closest_mesh_numpy_bruteforce(q,v,faces)
    index = _TriangleSpatialIndex(v,faces)
    out= index.query(q,k_init=1)
    assert np.array_equal(out[1], np.zeros(len(q),dtype=np.int64))
    for a,b in zip(out,expected):
        np.testing.assert_array_equal(a,b)
    import nedo_hybrid.sanitizer as sanitizer
    monkeypatch.setattr(sanitizer,"_get_ckdtree",lambda:None)
    fallback=sanitizer._query_closest_mesh_numpy(q,v,faces)
    for a,b in zip(fallback,expected):
        np.testing.assert_array_equal(a,b)


def test_v090_spatial_nonfinite_and_invalid_faces_fail_closed():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]],dtype=np.int64)
    with pytest.raises(ValueError): _TriangleSpatialIndex(v,np.array([[-1,1,2]]))
    with pytest.raises(ValueError): _TriangleSpatialIndex(np.full((3,3),np.nan),f)
    with pytest.raises(ValueError): _TriangleSpatialIndex(v,f.astype(float))
    with pytest.raises(ValueError): _TriangleSpatialIndex(v,f).query([[np.nan,0.,0.]])
    with pytest.raises(ValueError): _query_closest_mesh_numpy_bruteforce([[0.,0.,0.]],v,np.array([[0,1,3]]))

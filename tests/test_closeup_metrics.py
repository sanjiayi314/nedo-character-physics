import json
import numpy as np
import pytest
from nedo_hybrid.closeup_metrics import (
    evaluate_closeup_metrics, select_material_cohorts, triangle_tet_penetration)


def sample():
    r = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],
                  [1,0,.3],[1,0,.2],[1,0,.4]]) * .01
    p = np.stack([r.copy() for _ in range(5)])
    p[1,4,0] -= .002
    p[1,5,0] += .001
    p[1,6,0] += .0005
    p[2,4,0] -= .001
    p[2,5,0] += .003
    p[2,6,0] += .004
    p[3,4,0] -= .0005
    p[4,4,0] -= .0001
    return dict(rest_positions_m=r, positions_m=p, tet_indices=[[0,1,2,3]],
                pin_indices=[0], pin_targets_m=r[[0]], band_indices=[4],
                lower_shoulder_indices=[5], upper_shoulder_indices=[6],
                radial_unit_vectors=np.tile([1.,0,0], (7,1)),
                load_frame_indices=[1,2], release_frame_indices=[3,4],
                sample_source="actual fixture")


def test_simultaneous_and_signed_mm():
    m = evaluate_closeup_metrics(**sample())
    assert m["peak_indent_mm"] == pytest.approx(2.)
    assert m["lower_bulge_mm"] == pytest.approx(1.)
    assert m["upper_bulge_mm"] == pytest.approx(.5)
    assert m["lower_shoulder_bulge"]["peak_mm"] == pytest.approx(3.)
    assert m["upper_shoulder_bulge"]["peak_mm"] == pytest.approx(4.)
    assert m["rebound_mm"] == pytest.approx(1.9)
    assert m["release_rebound"]["percent"] == pytest.approx(95.)
    assert m["post_release_residual_mm"] == pytest.approx(.1)
    assert m["final_release_step_mm"]["max"] == pytest.approx(.4)
    assert m["max_pin_drift_mm"] == 0.
    assert m["inverted_tets"] == 0
    assert m["cloth_tet_intersections"] is None
    assert m["sampled_only"] and not m["swept_verified"]
    json.dumps(m, allow_nan=False)


def test_material_cohorts_use_rest_surface_axis_and_no_mutation():
    r = np.array([[1.,0,3],[1,0,2],[1,0,4],[0,0,3],[.9,0,3],
                  [1,0,3]])*.01
    axis = np.array([0.,0,2]); axis.flags.writeable=False
    c = select_material_cohorts(rest_positions_m=r, surface_indices=[0,1,2,3,5],
                                pin_indices=[5], axis_origin_m=[0,0,0],
                                axis_direction=axis, band_center_m=.03,
                                band_width_m=.01, shoulder_width_m=.01)
    assert c["band_indices"].tolist() == [0]
    assert c["lower_shoulder_indices"].tolist() == [1]
    assert c["upper_shoulder_indices"].tolist() == [2]
    assert np.array_equal(axis, [0,0,2])


def test_penetration_including_contained_crossing_tangent_and_outside():
    r = sample()["rest_positions_m"]
    # fully contained, triangle crossing tet even with every vertex outside,
    # coplanar face touch, outside
    cloth = np.array([[.1,.1,.1],[.2,.1,.1],[.1,.2,.1],
                      [-1,-1,.2],[3,-1,.2],[-1,3,.2],
                      [.1,.1,0],[.2,.1,0],[.1,.2,0],
                      [2,2,2],[3,2,2],[2,3,2]])*.01
    out = triangle_tet_penetration(r, [[0,1,2,3]], cloth, np.arange(12).reshape(4,3))
    assert {k:v for k,v in out.items() if k!="solid_intrusion"} == {"pair_count":2, "triangle_count":2,"tet_count":1,
                   "triangle_ids":[0,1],"tet_ids":[0]}
    assert out["solid_intrusion"]["triangle_count"] == 2
    assert out["solid_intrusion"]["shared_face_pairs"] == 0
    s = sample()
    s.update(cloth_positions_m=np.repeat(cloth[None],5,axis=0),
             cloth_triangles=np.arange(12).reshape(4,3))
    a = evaluate_closeup_metrics(**s)
    assert a["cloth_tet_intersections"] == 10
    assert a["cloth_tet_penetration"]["valid_frames"] == 5


def test_inversion_pin_nan_and_inf_fail_closed():
    s = sample()
    p = s["positions_m"]
    p[1,3,2] *= -1
    p[2,3,2] = 0
    p[3,0,0] = np.nan
    p[4,5,0] = np.inf
    a = evaluate_closeup_metrics(**s)
    assert a["inverted_tets"] == 1
    assert a["inversions"]["total_degenerate"] == 1
    assert a["inversions"]["total_nonfinite"] == 1
    assert a["nan_count"] == a["infinity_count"] == 1
    assert a["max_pin_drift_mm"] is None
    assert a["post_release_residual_mm"] is None
    json.dumps(a, allow_nan=False)


@pytest.mark.parametrize("change", [
    {"tet_indices":[[0,1,2,9]]}, {"tet_indices":[[0,1,3,2]]},
    {"band_indices":[0]}, {"band_indices":[]},
    {"lower_shoulder_indices":[4]}, {"release_frame_indices":[2,4]},
    {"load_frame_indices":[2,1]}, {"pin_indices":[0,0]},
    {"radial_unit_vectors":np.zeros((7,3))}, {"cloth_triangles":[[0,1,2]]},
])
def test_bad_input(change):
    s = sample()
    s.update(change)
    with pytest.raises(ValueError):
        evaluate_closeup_metrics(**s)


def test_no_pins_legal():
    s = sample()
    s.update(pin_indices=[],pin_targets_m=[])
    assert evaluate_closeup_metrics(**s)["max_pin_drift_mm"] == 0


def test_shared_interior_face_counts_one_cloth_triangle_not_two_tet_punctures():
    r=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]])*.01
    t=np.array([[0,1,2,3],[0,2,1,4]])
    # Triangle in shared face, triangle overlapping only common edge, triangle
    # lying exactly on outer boundary face.
    c=np.array([[.1,.1,0],[.3,.1,0],[.1,.3,0],
                [0,0,0],[.5,0,0],[.5,-1,0],
                [.1,0,.1],[.3,0,.1],[.1,0,.3]])*.01
    a=triangle_tet_penetration(r,t,c,np.arange(9).reshape(3,3))
    assert a["pair_count"]==0
    z=a["solid_intrusion"]
    assert z["triangle_count"]==1 and z["contact_record_count"]==1
    assert z["shared_face_pairs"]==1
    assert z["shared_face_hits"]==[{"triangle_id":0,"face_vertex_ids":[0,1,2],"neighbor_tet_ids":[0,1]}]


def test_shared_face_crossing_counts_unique_cloth_triangle():
    r=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]])*.01
    c=np.array([[.1,.1,.1],[.3,.1,-.1],[.1,.3,0]])*.01
    a=triangle_tet_penetration(r,[[0,1,2,3],[0,2,1,4]],c,[[0,1,2]])
    assert a["pair_count"]==2
    assert a["solid_intrusion"]["triangle_count"]==1
    assert a["solid_intrusion"]["shared_face_pairs"]==0


def test_nonmanifold_tet_face_ownership_fails():
    r=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1],[.2,.2,2]])*.01
    c=np.array([[.1,.1,0],[.2,.1,0],[.1,.2,0]])*.01
    with pytest.raises(ValueError,match="nonmanifold"):
        triangle_tet_penetration(r,[[0,1,2,3],[0,2,1,4],[0,1,2,5]],c,[[0,1,2]])

def test_volume_audit_uses_signed_volume_weights_and_actual_peak_indent_frame():
    s = sample()
    rest = s["rest_positions_m"]
    second = 2. * rest[:4] + .1  # eight times the first tet's rest volume
    s["rest_positions_m"] = np.concatenate([rest, second])
    s["radial_unit_vectors"] = np.tile([1., 0., 0.], (len(s["rest_positions_m"]), 1))
    p = np.concatenate([s["positions_m"], np.broadcast_to(second, (5,4,3)).copy()], axis=1)
    p[1,3,2] *= .5
    p[2,10,2] -= .015  # greatest whole-object volume loss is NOT the peak-indent frame
    s.update(positions_m=p, tet_indices=[[0,1,2,3], [7,8,9,10]])
    assert "volume_audit" not in evaluate_closeup_metrics(**s)
    result = evaluate_closeup_metrics(**s, include_volume_audit=True)
    a = result["volume_audit"]
    assert a["complete"] and a["peak_frame"] == result["joint_peak"]["frame"] == 1
    assert a["rest_signed_volume_m3"] == pytest.approx(9.e-6 / 6.)
    assert a["peak_indent_volume_pct_rest"] == pytest.approx(100.*8.5/9.)
    assert a["per_frame"][2]["volume_pct_rest"] < a["peak_indent_volume_pct_rest"]
    assert a["final_release_volume_pct_rest"] == pytest.approx(100.)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("z", [0., -.01, float("nan")])
def test_volume_audit_invalid_tet_cannot_certify_volume_at_peak(z):
    s = sample()
    s["positions_m"][1,3,2] = z
    result = evaluate_closeup_metrics(**s, include_volume_audit=True)
    a = result["volume_audit"]
    assert not a["complete"] and a["peak_indent_volume_pct_rest"] is None
    assert not a["per_frame"][1]["valid"]
    json.dumps(result, allow_nan=False)


def test_volume_audit_requires_explicit_bool():
    with pytest.raises(ValueError, match="boolean"):
        evaluate_closeup_metrics(**sample(), include_volume_audit="false")


def _ref_strict_triangle_tet(tri, normals, offsets, tol):
    poly = tri
    for normal, offset in zip(normals, offsets):
        if len(poly) == 0:
            return False
        signed = poly @ normal - offset - tol
        nxt = []
        for i, p in enumerate(poly):
            j = (i + 1) % len(poly)
            sp, sq = signed[i], signed[j]
            if sp >= 0:
                nxt.append(p)
            if (sp >= 0) != (sq >= 0):
                nxt.append(p + (poly[j] - p) * (sp / (sp - sq)))
        poly = np.asarray(nxt)
    if len(poly) < 3:
        return False
    center = poly.mean(axis=0)
    if np.any(center @ normals.T - offsets <= tol):
        return False
    scale = np.linalg.norm(np.cross(poly[1:-1] - poly[0], poly[2:] - poly[0]), axis=1).sum()
    return bool(scale > tol * tol)


def _ref_coplanar_face_overlap(tri, face, normal, tol):
    if np.any(np.abs((tri - face[0]) @ normal) > tol):
        return False
    poly = tri
    center = face.mean(axis=0)
    for i, p in enumerate(face):
        q = face[(i + 1) % 3]
        inward = np.cross(normal, q - p)
        inward /= np.linalg.norm(inward)
        if (center - p) @ inward < 0:
            inward = -inward
        if not len(poly):
            return False
        signed = (poly - p) @ inward - tol
        clipped = []
        for j, v in enumerate(poly):
            k = (j + 1) % len(poly)
            sv, sw = signed[j], signed[k]
            if sv >= 0:
                clipped.append(v)
            if (sv >= 0) != (sw >= 0):
                clipped.append(v + (poly[k] - v) * (sv / (sv - sw)))
        poly = np.asarray(clipped)
    if len(poly) < 3:
        return False
    area2 = np.linalg.norm(np.cross(poly[1:-1] - poly[0], poly[2:] - poly[0]), axis=1).sum()
    return bool(area2 > tol * tol)


def _ref_triangle_tet_penetration(pos, t, cloth, f, tol=1e-9):
    from nedo_hybrid.closeup_metrics import _shared_face_topology

    pos = np.asarray(pos, dtype=np.float64)
    cloth = np.asarray(cloth, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    f = np.asarray(f, dtype=np.int64)
    tet = pos[t]
    tri = cloth[f]
    lo, hi = tet.min(axis=1), tet.max(axis=1)
    order = np.argsort(lo[:, 0], kind="stable")
    starts = lo[order, 0]
    normals, offsets = [], []
    for i, face in enumerate(((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))):
        plane = tet[:, face]
        normal = np.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        side = np.einsum("ij,ij->i", normal, tet[:, i] - plane[:, 0])
        normal *= np.where(side > 0, 1.0, -1.0)[:, None]
        normals.append(normal)
        offsets.append(np.einsum("ij,ij->i", normal, plane[:, 0]))
    normals = np.stack(normals, axis=1)
    offsets = np.stack(offsets, axis=1)
    pairs = 0
    hit_tri, hit_tet = set(), set()
    for i, vertices in enumerate(tri):
        qlo, qhi = vertices.min(axis=0), vertices.max(axis=0)
        ids = order[:np.searchsorted(starts, qhi[0], side="right")]
        ids = ids[np.all((hi[ids] >= qlo) & (lo[ids] <= qhi), axis=1)]
        if len(ids):
            side = np.einsum("ikj,lj->ikl", normals[ids], vertices) - offsets[ids, :, None]
            ids = ids[np.all(np.max(side, axis=2) > tol, axis=1)]
        for j in ids:
            if _ref_strict_triangle_tet(vertices, normals[j], offsets[j], tol):
                pairs += 1
                hit_tri.add(i)
                hit_tet.add(int(j))
    face_ids, owner, opposite = _shared_face_topology(t)
    shared_hits = []
    if len(face_ids):
        faces = pos[face_ids]
        fnormals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        fnormals /= np.linalg.norm(fnormals, axis=1)[:, None]
        flo, fhi = faces.min(axis=1), faces.max(axis=1)
        forder = np.argsort(flo[:, 0], kind="stable")
        fstarts = flo[forder, 0]
        for i, vertices in enumerate(tri):
            qlo, qhi = vertices.min(axis=0), vertices.max(axis=0)
            ids = forder[:np.searchsorted(fstarts, qhi[0] + tol, side="right")]
            ids = ids[np.all((fhi[ids] >= qlo - tol) & (flo[ids] <= qhi + tol), axis=1)]
            if len(ids):
                plane_dist = np.einsum("ikj,ij->ik", vertices[None] - faces[ids, 0, None, :], fnormals[ids])
                ids = ids[np.all(np.abs(plane_dist) <= tol, axis=1)]
            for j in ids:
                if _ref_coplanar_face_overlap(vertices, faces[j], fnormals[j], tol):
                    shared_hits.append({
                        "triangle_id": i,
                        "face_vertex_ids": face_ids[j].tolist(),
                        "neighbor_tet_ids": sorted(owner[j].tolist()),
                    })
    shared_tri = {x["triangle_id"] for x in shared_hits}
    shared_tet = {i for x in shared_hits for i in x["neighbor_tet_ids"]}
    return {
        "pair_count": pairs,
        "triangle_count": len(hit_tri),
        "tet_count": len(hit_tet),
        "triangle_ids": sorted(hit_tri),
        "tet_ids": sorted(hit_tet),
        "solid_intrusion": {
            "strict_tet_pairs": pairs,
            "shared_face_pairs": len(shared_hits),
            "contact_record_count": pairs + len(shared_hits),
            "triangle_count": len(hit_tri | shared_tri),
            "triangle_ids": sorted(hit_tri | shared_tri),
            "tet_ids": sorted(hit_tet | shared_tet),
            "shared_face_hits": shared_hits,
        },
    }


def _make_conformal_tet_grid(nx, ny, nz, scale=0.01):
    xs = np.arange(nx + 1, dtype=np.float64) * scale
    ys = np.arange(ny + 1, dtype=np.float64) * scale
    zs = np.arange(nz + 1, dtype=np.float64) * scale
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pos = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    def vid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v000 = vid(i, j, k)
                v100 = vid(i + 1, j, k)
                v010 = vid(i, j + 1, k)
                v110 = vid(i + 1, j + 1, k)
                v001 = vid(i, j, k + 1)
                v101 = vid(i + 1, j, k + 1)
                v011 = vid(i, j + 1, k + 1)
                v111 = vid(i + 1, j + 1, k + 1)
                if (i + j + k) % 2 == 0:
                    tets.extend([
                        [v000, v100, v110, v101],
                        [v000, v110, v010, v011],
                        [v000, v011, v001, v101],
                        [v110, v111, v011, v101],
                        [v000, v110, v011, v101],
                    ])
                else:
                    tets.extend([
                        [v100, v110, v010, v111],
                        [v000, v100, v010, v001],
                        [v100, v111, v101, v001],
                        [v010, v011, v111, v001],
                        [v100, v010, v111, v001],
                    ])
    return pos, np.array(tets, dtype=np.int64)


def test_deterministic_random_and_conformal_equivalence_with_reference():
    rng = np.random.default_rng(20260401)
    # 1. Conformal tet mesh (4x4x3 = 240 tets, many shared interior faces)
    pos, tets = _make_conformal_tet_grid(4, 4, 3, scale=0.01)
    # Mix of random triangles inside/around mesh + coplanar triangles on interior plane z=0.01
    n_rand = 120
    centers = rng.uniform(-0.005, 0.045, size=(n_rand, 3))
    offsets = rng.uniform(-0.008, 0.008, size=(n_rand, 3, 3))
    offsets[:, 0, :] = 0.0
    offsets[:, 1, 0] += 0.004
    offsets[:, 2, 1] += 0.004
    rand_tris = centers[:, None, :] + offsets

    # Add coplanar triangles lying exactly on z=0.01 spanning multiple shared faces
    cop_tris = np.array([
        [[0.002, 0.002, 0.01], [0.028, 0.002, 0.01], [0.002, 0.028, 0.01]],
        [[0.011, 0.011, 0.01], [0.019, 0.011, 0.01], [0.011, 0.019, 0.01]],
        # Touching outer face z=0.0 (not a shared interior face)
        [[0.002, 0.002, 0.0], [0.008, 0.002, 0.0], [0.002, 0.008, 0.0]],
        # Single-point touch at vertex (0,0,0)
        [[0.0, 0.0, 0.0], [-0.01, 0.0, 0.0], [0.0, -0.01, 0.0]],
        # Single-edge touch along x-axis
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.005, -0.01, 0.0]],
    ], dtype=np.float64)
    all_tris = np.concatenate([rand_tris, cop_tris], axis=0)
    cloth = all_tris.reshape(-1, 3)
    f = np.arange(len(cloth), dtype=np.int64).reshape(-1, 3)

    got = triangle_tet_penetration(pos, tets, cloth, f)
    ref = _ref_triangle_tet_penetration(pos, tets, cloth, f)
    assert got == ref
    assert got["pair_count"] > 0
    assert got["solid_intrusion"]["shared_face_pairs"] > 0


def test_overflow_buckets_for_oversized_cloth_triangle_and_oversized_tet():
    # Conformal grid of 6x6x6 = 1080 small tets (cell size ~0.02)
    pos, tets = _make_conformal_tet_grid(6, 6, 6, scale=0.01)
    # Add one giant tetrahedron spanning far more than _MAX_CELLS_PER_PRIM (64 cells)
    big_tet_verts = np.array([
        [-0.02, -0.02, -0.02],
        [0.18, -0.02, -0.02],
        [-0.02, 0.18, -0.02],
        [-0.02, -0.02, 0.18],
    ], dtype=np.float64)
    base_v = len(pos)
    pos = np.concatenate([pos, big_tet_verts], axis=0)
    tets = np.concatenate([tets, np.array([[base_v, base_v + 1, base_v + 2, base_v + 3]], dtype=np.int64)], axis=0)

    # Include:
    # 0) Giant cloth triangle spanning the entire mesh (triggers query overflow bucket)
    # 1) Giant coplanar cloth triangle on z=0.03 (triggers query overflow bucket on shared faces too)
    # 2) Small cloth triangle inside the giant tet only (triggers regular-query vs overflow-prim)
    # 3) Small cloth triangle fully contained in a small tet
    # 4) Distant outside cloth triangle
    tris = np.array([
        [[-0.05, -0.05, 0.025], [0.15, -0.05, 0.025], [-0.05, 0.15, 0.025]],
        [[-0.05, -0.05, 0.03], [0.15, -0.05, 0.03], [-0.05, 0.15, 0.03]],
        [[0.07, 0.001, 0.001], [0.075, 0.001, 0.001], [0.07, 0.006, 0.001]],
        [[0.012, 0.012, 0.012], [0.013, 0.012, 0.012], [0.012, 0.013, 0.012]],
        [[10.0, 10.0, 10.0], [10.1, 10.0, 10.0], [10.0, 10.1, 10.0]],
    ], dtype=np.float64)
    cloth = tris.reshape(-1, 3)
    f = np.arange(len(cloth), dtype=np.int64).reshape(-1, 3)

    got = triangle_tet_penetration(pos, tets, cloth, f)
    ref = _ref_triangle_tet_penetration(pos, tets, cloth, f)
    assert got == ref
    assert 0 in got["triangle_ids"]
    assert 2 in got["triangle_ids"]
    assert 3 in got["triangle_ids"]
    assert 4 not in got["solid_intrusion"]["triangle_ids"]
    assert len(tets) - 1 in got["tet_ids"]
    assert any(h["triangle_id"] == 1 for h in got["solid_intrusion"]["shared_face_hits"])


def test_degenerate_and_folded_geometry_rejected():
    r = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64) * 0.01
    c = np.array([[2, 2, 2], [3, 2, 2], [2, 3, 2]], dtype=np.float64) * 0.01
    # Degenerate tet (coplanar vertices)
    r_flat = r.copy()
    r_flat[3, 2] = 0.0
    with pytest.raises(ValueError, match="degenerate tetrahedron"):
        triangle_tet_penetration(r_flat, [[0, 1, 2, 3]], c, [[0, 1, 2]])
    # Degenerate cloth triangle (collinear vertices)
    c_col = np.array([[2, 2, 2], [3, 2, 2], [4, 2, 2]], dtype=np.float64) * 0.01
    with pytest.raises(ValueError, match="degenerate cloth triangle"):
        triangle_tet_penetration(r, [[0, 1, 2, 3]], c_col, [[0, 1, 2]])
    # Folded shared interior face (both opposite vertices on same side z > 0)
    r_fold = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 2]], dtype=np.float64) * 0.01
    with pytest.raises(ValueError, match="opposite-side owners"):
        triangle_tet_penetration(r_fold, [[0, 1, 2, 3], [0, 2, 1, 4]], c, [[0, 1, 2]])


def test_evaluate_closeup_metrics_skips_per_frame_ids_validation(monkeypatch):
    import nedo_hybrid.closeup_metrics as cm

    calls = []
    orig_ids = cm._ids

    def spy_ids(x, n, name, width=None, allow_empty=False):
        calls.append(name)
        return orig_ids(x, n, name, width=width, allow_empty=allow_empty)

    monkeypatch.setattr(cm, "_ids", spy_ids)

    s = sample()
    cloth = np.array([[.1, .1, .1], [.2, .1, .1], [.1, .2, .1],
                      [2, 2, 2], [3, 2, 2], [2, 3, 2]]) * .01
    s.update(
        cloth_positions_m=np.repeat(cloth[None], 5, axis=0),
        cloth_triangles=np.arange(6).reshape(2, 3),
    )
    out = evaluate_closeup_metrics(**s)
    assert out["cloth_tet_intersections"] == 5
    assert out["cloth_tet_penetration"]["valid_frames"] == 5
    # _ids should be called once for tets and once for cloth_triangles, NOT once per frame.
    assert calls.count("tets") == 1
    assert calls.count("cloth_triangles") == 1


def test_spatial_grid_performance_and_linear_scaling():
    import time
    from nedo_hybrid.closeup_metrics import _shared_face_topology

    def make_cylinder(nr, nt, nz, nu, nv, gap):
        pos, tets = _make_conformal_tet_grid(nr, nt, nz, scale=1.0)
        r = 0.02 + (pos[:, 0] / nr) * 0.04
        theta = (pos[:, 1] / nt) * (1.8 * np.pi)
        z = (pos[:, 2] / nz) * 0.20
        cyl_pos = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)
        us = np.linspace(0.0, 1.8 * np.pi, nu + 1)
        vs = np.linspace(0.0, 0.20, nv + 1)
        U, V = np.meshgrid(us, vs, indexing="ij")
        rc = 0.06 + gap
        cloth = np.stack([rc * np.cos(U), rc * np.sin(U), V], axis=-1).reshape(-1, 3)
        tris = []
        for i in range(nu):
            for j in range(nv):
                a = i * (nv + 1) + j
                b = (i + 1) * (nv + 1) + j
                c = (i + 1) * (nv + 1) + (j + 1)
                d = i * (nv + 1) + (j + 1)
                tris.append([a, b, c])
                tris.append([a, c, d])
        return cyl_pos, tets, cloth, np.array(tris, dtype=np.int64)

    # 9000x16000 clearance (baseline was 14444.8 ms; should be >10x faster)
    pos, tets, cloth, tris = make_cylinder(4, 40, 20, 100, 45, gap=0.002)
    shared = _shared_face_topology(tets)
    t0 = time.perf_counter()
    res_clear = triangle_tet_penetration(pos, tets, cloth, tris, _shared_topology=shared)
    dt_clear_ms = (time.perf_counter() - t0) * 1000.0
    assert res_clear["pair_count"] == 0
    assert res_clear["solid_intrusion"]["shared_face_pairs"] == 0
    assert dt_clear_ms < 2500.0, f"9000x16000 clearance too slow: {dt_clear_ms:.1f} ms"

    # 2000x8000 dense overlap (baseline was 2968.4 ms)
    pos_o, tets_o, cloth_o, tris_o = make_cylinder(4, 40, 10, 50, 20, gap=-0.015)
    shared_o = _shared_face_topology(tets_o)
    t0 = time.perf_counter()
    res_ov = triangle_tet_penetration(pos_o, tets_o, cloth_o, tris_o, _shared_topology=shared_o)
    dt_ov_ms = (time.perf_counter() - t0) * 1000.0
    assert res_ov["pair_count"] > 4000
    assert dt_ov_ms < 1500.0, f"2000x8000 overlap too slow: {dt_ov_ms:.1f} ms"


"""Deterministic sampled close-up measurement; positions are metres, outputs mm.

Cohorts are immutable material vertex IDs, not reselected in each moving frame.
Triangle/tetrahedron penetration means a nondegenerate cloth triangle overlaps
the *strict interior* of a current tetrahedron, not merely touches its boundary.
No sampled metric certifies swept/continuous collision exclusion.
"""
from __future__ import annotations

import numpy as np


def _points(x, shape, name, finite=True):
    x = np.asarray(x)
    if x.dtype.kind not in "fiu" or x.ndim != len(shape) or any(a is not None and a != b for a, b in zip(shape, x.shape)):
        raise ValueError(f"invalid {name} shape/type")
    x = x.astype(np.float64, copy=False)
    if finite and not np.isfinite(x).all():
        raise ValueError(f"nonfinite {name}")
    return x


def _ids(x, n, name, width=None, allow_empty=False):
    x = np.asarray(x)
    if allow_empty and x.size == 0 and width is None and x.shape == (0,):
        return np.empty(0, dtype=np.int64)
    if x.dtype.kind not in "iu" or x.ndim != (1 if width is None else 2) or (width is not None and x.shape[1] != width):
        raise ValueError(f"invalid {name} indices")
    if (not allow_empty and not len(x)) or (x.size and (x.min() < 0 or x.max() >= n)):
        raise ValueError(f"empty/out-of-range {name}")
    x = x.astype(np.int64)
    order = x if width is None else np.sort(x, axis=1)
    if len(np.unique(order, axis=0)) != len(x) or (width is not None and np.any(np.diff(order, axis=1) == 0)):
        raise ValueError(f"duplicate {name}")
    return x


def select_material_cohorts(*, rest_positions_m, surface_indices, pin_indices,
                            axis_origin_m, axis_direction, band_center_m,
                            band_width_m, shoulder_width_m=None):
    """Axial coordinates measured along a normalized axis from its origin.

    Band and adjacent shoulders use disjoint half-open intervals. Excludes
    pins, non-surface vertices, and points without a defined radial direction.
    """
    rest = _points(rest_positions_m, (None, 3), "rest_positions_m")
    n = len(rest)
    surf = _ids(surface_indices, n, "surface")
    pins = _ids(pin_indices, n, "pins", allow_empty=True)
    o = _points(axis_origin_m, (3,), "axis_origin")
    a = _points(axis_direction, (3,), "axis_direction")
    length = np.linalg.norm(a)
    if not np.isfinite(length) or length <= 1e-15:
        raise ValueError("invalid axis direction")
    a = a / length
    w = float(band_width_m)
    s = w if shoulder_width_m is None else float(shoulder_width_m)
    c = float(band_center_m)
    if not np.isfinite([w, s, c]).all() or min(w, s) <= 0:
        raise ValueError("invalid band/shoulder dimensions")
    d = rest - o
    z = d @ a
    radial = d - z[:, None] * a
    radius = np.linalg.norm(radial, axis=1)
    unit = np.divide(radial, radius[:, None], out=np.zeros_like(radial), where=radius[:, None] > 1e-12)
    free = np.setdiff1d(surf, pins)
    free = free[radius[free] > 1e-12]
    lo, hi = c - w / 2, c + w / 2
    out = {}
    for name, l, h in (("band_indices", lo, hi), ("lower_shoulder_indices", lo-s, lo), ("upper_shoulder_indices", hi, hi+s)):
        ids = free[(z[free] >= l) & (z[free] < h)]
        if not len(ids):
            raise ValueError(f"empty material cohort {name}")
        out[name] = ids
    out["radial_unit_vectors"] = unit
    return out


def _summary(values):
    x = np.asarray(values)
    if x.size == 0 or not np.isfinite(x).all():
        return None
    return {"mean": float(x.mean()), "median": float(np.median(x)),
            "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
            "min": float(x.min()), "max": float(x.max())}


def _trajectory_summary(values, frames):
    # Peak of the cohort median, not an opportunistic single vertex extremum.
    valid = [int(i) for i in frames if np.isfinite(values[i]).all()]
    if len(valid) != len(frames):
        return {"peak_frame": None, "peak_mm": None, "per_frame_mm": []}
    medians = np.median(values[valid], axis=1)
    peak = valid[int(np.argmax(medians))]
    return {"peak_frame": peak, "peak_mm": float(np.median(values[peak])),
            "peak_cohort_mm": _summary(values[peak]),
            "per_frame_mm": [{"frame": i, **_summary(values[i])} for i in valid]}


def _det(points):
    return np.einsum("...i,...i->...", points[..., 1, :] - points[..., 0, :],
                     np.cross(points[..., 2, :] - points[..., 0, :],
                              points[..., 3, :] - points[..., 0, :]))


def decompose_rigid_motion(rest_m, current_m):
    """Kabsch split of matched points into one rigid motion and residual deformation.

    ``translation_mm`` is the centroid displacement and ``rotation_deg`` the
    rotation angle. ``derigid_positions_m`` is the current shape with both
    removed, so ``derigid_positions_m - rest_m`` is deformation only. Report it
    next to raw values: a soft body drifting as a whole is not a negative bulge.
    """
    rest = _points(rest_m, (None, 3), "rest_m")
    current = _points(current_m, (len(rest), 3), "current_m")
    if len(rest) < 3:
        raise ValueError("rigid decomposition needs at least three points")
    c0, c1 = rest.mean(axis=0), current.mean(axis=0)
    u, s, vt = np.linalg.svd((rest - c0).T @ (current - c1))
    if not s[1] > 1e-12 * s[0]:
        raise ValueError("rigid rotation is undefined for collinear points")
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = (u * d) @ vt  # row vectors: current ~= (rest - c0) @ rotation + c1
    angle = np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    return {"translation_mm": ((c1 - c0) * 1000.0).tolist(),
            "rotation_deg": float(np.degrees(angle)),
            "derigid_positions_m": (current - c1) @ rotation.T + c0}


def _strict_triangle_tet(tri, normals, offsets, tolerance):
    # Clip against all inward-facing halfspaces in SI, then check the convex
    # intersection polygon's centroid strictly inside all planes. This also
    # catches a contained cloth triangle with no boundary edge crossings.
    poly = tri
    for normal, offset in zip(normals, offsets):
        if len(poly) == 0:
            return False
        signed = poly @ normal - offset - tolerance
        next_poly = []
        for i, p in enumerate(poly):
            j = (i + 1) % len(poly)
            q = poly[j]
            sp, sq = signed[i], signed[j]
            if sp >= 0:
                next_poly.append(p)
            if (sp >= 0) != (sq >= 0):
                next_poly.append(p + (q - p) * (sp / (sp - sq)))
        poly = np.asarray(next_poly)
    if len(poly) < 3:
        return False
    center = poly.mean(axis=0)
    if np.any(center @ normals.T - offsets <= tolerance):
        return False
    scale = np.linalg.norm(np.cross(poly[1:-1] - poly[0], poly[2:] - poly[0]), axis=1).sum()
    return bool(scale > tolerance * tolerance)


def _coplanar_face_overlap(tri, face, normal, tolerance):
    """Positive-area common planar region, excluding point/edge touching."""
    if np.any(np.abs((tri-face[0]) @ normal) > tolerance):
        return False
    poly = tri
    center = face.mean(axis=0)
    for i, p in enumerate(face):
        q = face[(i+1)%3]
        inward = np.cross(normal, q-p)
        inward /= np.linalg.norm(inward)
        if (center-p) @ inward < 0:
            inward = -inward
        if not len(poly):
            return False
        signed = (poly-p) @ inward - tolerance
        clipped = []
        for j, v in enumerate(poly):
            k = (j+1)%len(poly)
            sv, sw = signed[j], signed[k]
            if sv >= 0:
                clipped.append(v)
            if (sv >= 0) != (sw >= 0):
                clipped.append(v+(poly[k]-v)*(sv/(sv-sw)))
        poly = np.asarray(clipped)
    if len(poly) < 3:
        return False
    area2 = np.linalg.norm(np.cross(poly[1:-1]-poly[0], poly[2:]-poly[0]), axis=1).sum()
    return bool(area2 > tolerance*tolerance)


def _shared_face_topology(t):
    # Canonical topological face ownership, not coordinate-based welding.
    raw = np.sort(t[:, [[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3),axis=1)
    face_ids, inv, counts = np.unique(raw,axis=0,return_inverse=True,return_counts=True)
    if np.any(counts > 2):
        raise ValueError("nonmanifold tetrahedron face ownership")
    shared = np.flatnonzero(counts == 2)
    if not len(shared):
        return (np.empty((0,3),dtype=np.int64),np.empty((0,2),dtype=np.int64),np.empty((0,2),dtype=np.int64))
    owner_order = np.argsort(inv,kind="stable")
    starts = np.r_[0,np.cumsum(counts)]
    owner = np.stack((owner_order[starts[shared]]//4,owner_order[starts[shared]+1]//4),axis=1)
    opposite = np.stack((owner_order[starts[shared]]%4,owner_order[starts[shared]+1]%4),axis=1)
    return face_ids[shared],owner,opposite

def _shared_face_intrusions(pos, t, tri, tolerance, topology):
    face_ids,owner,opposite = topology
    if not len(face_ids):
        return []
    faces = pos[face_ids]
    normals = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    side = np.einsum("ikj,ij->ik",pos[t[owner,opposite]]-faces[:,0,None,:],normals)
    # A folded pair no longer has an interior common face; never call that
    # geometry an empty/successful intrusion check.
    if np.any(side[:,0]*side[:,1] >= 0):
        raise ValueError("shared tetrahedron faces lack opposite-side owners")
    lo,hi = faces.min(axis=1),faces.max(axis=1)
    order = np.argsort(lo[:,0],kind="stable")
    starts_x = lo[order,0]
    hits = []
    for i, vertices in enumerate(tri):
        qlo,qhi = vertices.min(axis=0),vertices.max(axis=0)
        ids = order[:np.searchsorted(starts_x,qhi[0]+tolerance,side="right")]
        ids = ids[np.all((hi[ids]>=qlo-tolerance)&(lo[ids]<=qhi+tolerance),axis=1)]
        if len(ids):
            plane_dist = np.einsum("ikj,ij->ik",vertices[None]-faces[ids,0,None,:],normals[ids])
            ids = ids[np.all(np.abs(plane_dist)<=tolerance,axis=1)]
        for j in ids:
            if _coplanar_face_overlap(vertices,faces[j],normals[j],tolerance):
                hits.append({"triangle_id":i,"face_vertex_ids":face_ids[j].tolist(),
                             "neighbor_tet_ids":sorted(owner[j].tolist())})
    return hits


def triangle_tet_penetration(positions_m, tet_indices, cloth_positions_m, cloth_triangles, *, tolerance_m=1e-9, _shared_topology=None):
    """Count strict-interior triangle/tet pairs and distinct intersecting IDs.

    Sweep AABBs in one axis and vectorize candidate filtering; no all-pair
    allocation. Degenerate tetrahedra or cloth triangles are rejected rather
    than silently treated as clear.
    """
    pos = _points(positions_m, (None, 3), "positions")
    cloth = _points(cloth_positions_m, (None, 3), "cloth_positions")
    t = _ids(tet_indices, len(pos), "tets", 4)
    f = _ids(cloth_triangles, len(cloth), "cloth_triangles", 3)
    tol = float(tolerance_m)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("invalid penetration tolerance")
    tet = pos[t]
    tri = cloth[f]
    lo, hi = tet.min(axis=1), tet.max(axis=1)
    order = np.argsort(lo[:, 0], kind="stable")
    starts = lo[order, 0]
    normals = []
    offsets = []
    for i, face in enumerate(((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))):
        plane = tet[:, face]
        normal = np.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0])
        length = np.linalg.norm(normal, axis=1)
        if np.any(length <= tol**2):
            raise ValueError("degenerate tetrahedron plane")
        normal /= length[:, None]
        side = np.einsum("ij,ij->i", normal, tet[:, i] - plane[:, 0])
        if np.any(np.abs(side) <= tol):
            raise ValueError("degenerate tetrahedron")
        normal *= np.where(side > 0, 1., -1.)[:, None]
        normals.append(normal)
        offsets.append(np.einsum("ij,ij->i", normal, plane[:, 0]))
    normals = np.stack(normals, axis=1)
    offsets = np.stack(offsets, axis=1)
    if np.any(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) <= tol**2):
        raise ValueError("degenerate cloth triangle")
    pairs = 0
    hit_tri, hit_tet = set(), set()
    for i, vertices in enumerate(tri):
        qlo, qhi = vertices.min(axis=0), vertices.max(axis=0)
        ids = order[:np.searchsorted(starts, qhi[0], side="right")]
        ids = ids[np.all((hi[ids] >= qlo) & (lo[ids] <= qhi), axis=1)]
        if len(ids):
            # Plane rejection before exact polygon clipping.
            side = np.einsum("ikj,lj->ikl", normals[ids], vertices) - offsets[ids, :, None]
            ids = ids[np.all(np.max(side, axis=2) > tol, axis=1)]
        for j in ids:
            if _strict_triangle_tet(vertices, normals[j], offsets[j], tol):
                pairs += 1
                hit_tri.add(i)
                hit_tet.add(int(j))
    if _shared_topology is None:
        _shared_topology = _shared_face_topology(t)
    shared_hits = _shared_face_intrusions(pos,t,tri,tol,_shared_topology)
    shared_tri = {x["triangle_id"] for x in shared_hits}
    shared_tet = {i for x in shared_hits for i in x["neighbor_tet_ids"]}
    return {"pair_count": pairs, "triangle_count": len(hit_tri), "tet_count": len(hit_tet),
            "triangle_ids": sorted(hit_tri), "tet_ids": sorted(hit_tet),
            "solid_intrusion": {"strict_tet_pairs": pairs,
                "shared_face_pairs": len(shared_hits),
                "contact_record_count": pairs+len(shared_hits),
                "triangle_count": len(hit_tri|shared_tri),
                "triangle_ids": sorted(hit_tri|shared_tri),
                "tet_ids": sorted(hit_tet|shared_tet),
                "shared_face_hits": shared_hits}}


def evaluate_closeup_metrics(*, rest_positions_m, positions_m, tet_indices,
                             pin_indices, pin_targets_m, band_indices,
                             lower_shoulder_indices, upper_shoulder_indices,
                             radial_unit_vectors, load_frame_indices,
                             release_frame_indices, cloth_positions_m=None,
                             cloth_triangles=None, sample_source="unspecified",
                             include_volume_audit=False):
    """Return JSON-safe SI→mm metrics on explicitly identified frame samples."""
    if type(include_volume_audit) is not bool:
        raise ValueError("include_volume_audit must be boolean")
    if not isinstance(sample_source, str) or not sample_source.strip():
        raise ValueError("sample_source must be a nonempty string")
    rest = _points(rest_positions_m, (None, 3), "rest_positions")
    n = len(rest)
    pos = _points(positions_m, (None, n, 3), "positions", finite=False)
    nf = len(pos)
    t = _ids(tet_indices, n, "tets", 4)
    pins = _ids(pin_indices, n, "pins", allow_empty=True)
    pt = np.asarray(pin_targets_m)
    if not len(pins) and pt.shape == (0,):
        pt = np.empty((0,3))
    if pt.ndim == 2:
        pt = np.broadcast_to(_points(pt, (len(pins), 3), "pin_targets", finite=False), (nf, len(pins), 3))
    pt = _points(pt, (nf, len(pins), 3), "pin_targets", finite=False)
    b, l, u = [_ids(x, n, name) for x, name in zip(
        (band_indices, lower_shoulder_indices, upper_shoulder_indices), ("band", "lower", "upper"))]
    combined = np.concatenate((b, l, u, pins))
    if len(np.unique(combined)) != len(combined):
        raise ValueError("cohorts and pins must be disjoint")
    radial = _points(radial_unit_vectors, (n, 3), "radial_unit_vectors")
    if not np.allclose(np.linalg.norm(radial[np.concatenate((b, l, u))], axis=1), 1., rtol=0., atol=1e-6):
        raise ValueError("selected material radial directions must be unit")
    load = _ids(load_frame_indices, nf, "load_frames")
    release = _ids(release_frame_indices, nf, "release_frames")
    if np.any(np.diff(load) <= 0) or np.any(np.diff(release) <= 0) or load[-1] >= release[0]:
        raise ValueError("load/release frames must be chronological and disjoint")
    rd = _det(rest[t])
    if not np.isfinite(rd).all() or np.any(rd <= 0):
        raise ValueError("rest tets must be positively oriented")
    displacements = np.einsum("fij,ij->fi", pos-rest, radial) * 1000.
    indent = -displacements[:, b]
    band = _trajectory_summary(indent, load)
    lower = _trajectory_summary(displacements[:, l], load)
    upper = _trajectory_summary(displacements[:, u], load)
    peak = band["peak_frame"]
    joint_hold = [{"frame": int(i), "indent_mm": float(np.median(indent[i])),
                   "lower_bulge_mm": float(np.median(displacements[i, l])),
                   "upper_bulge_mm": float(np.median(displacements[i, u]))}
                  for i in load if np.isfinite(displacements[i, np.concatenate((b,l,u))]).all()]
    joint_peak = next((x for x in joint_hold if x["frame"] == peak), None)
    final = int(release[-1])
    end = indent[final]
    rebound = None
    if peak is not None and np.isfinite(end).all():
        peak_mm = band["peak_mm"]
        recovered = peak_mm - float(np.median(end))
        rebound = {"recovered_mm": recovered,
                   "percent": None if peak_mm <= 0 else 100.*recovered/peak_mm,
                   "per_vertex_recovered_mm": _summary(indent[peak]-end)}
    residual = np.abs(displacements[final, np.concatenate((b,l,u))])
    if len(release) > 1:
        settling = np.linalg.norm(pos[release[1:]]-pos[release[:-1]], axis=2)*1000.
        final_step = _summary(settling[-1])
    else:
        final_step = None
    nan_pos = int((~np.isfinite(pos)).sum())
    nan_pin = int((~np.isfinite(pt)).sum())
    inversion = []
    volume_rows = []
    if include_volume_audit:
        # Each determinant is six times the signed physical volume in m^3.
        # Ratio of sums is the rest-volume-weighted mean J, not mean(J).
        rest_total = float(np.sum(rd, dtype=np.float64) / 6.)
        if not np.isfinite(rest_total) or rest_total <= 0:
            raise ValueError("invalid total rest volume")
    for frame in pos:
        d = _det(frame[t])
        valid = np.isfinite(d)
        if include_volume_audit:
            # Never let a flipped/collapsed tet cancel a good one and make a
            # high retention ratio look like a valid incompressibility result.
            total = float(np.sum(d, dtype=np.float64) / 6.) if valid.all() and (d > 0.).all() else None
            pct = None if total is None else 100. * (total / rest_total)
            ok = pct is not None and np.isfinite(pct)
            volume_rows.append({"frame": len(volume_rows), "valid": bool(ok),
                                "signed_volume_m3": total if ok else None,
                                "volume_pct_rest": pct if ok else None})
        inversion.append({"inverted": int((d[valid]<0).sum()),
                          "degenerate": int((d[valid]==0).sum()),
                          "nonfinite": int((~valid).sum()),
                          "min_signed_volume_m3": None if not valid.any() else float(d[valid].min()/6.),
                          "min_j": None if not valid.any() else float(np.min(d[valid]/rd[valid]))})
    drift = np.linalg.norm(pos[:, pins] - pt, axis=2)*1000.
    contacts = None
    nan_cloth = 0
    if (cloth_positions_m is None) != (cloth_triangles is None):
        raise ValueError("cloth positions and triangles must be supplied together")
    if cloth_positions_m is not None:
        cp = _points(cloth_positions_m, (nf, None, 3), "cloth_positions", finite=False)
        fc = _ids(cloth_triangles, cp.shape[1], "cloth_triangles", 3)
        nan_cloth = int((~np.isfinite(cp)).sum())
        per_frame = []
        shared = _shared_face_topology(t)
        for i in range(nf):
            if not np.isfinite(pos[i]).all() or not np.isfinite(cp[i]).all():
                per_frame.append({"frame": i, "valid": False, "reason": "nonfinite"})
                continue
            try:
                result = triangle_tet_penetration(pos[i], t, cp[i], fc, _shared_topology=shared)
            except ValueError as e:
                per_frame.append({"frame": i, "valid": False, "reason": str(e)})
            else:
                per_frame.append({"frame": i, "valid": True, **result})
        counts = [x["pair_count"] for x in per_frame if x["valid"]]
        contacts = {"sampled_only": True, "valid_frames": len(counts),
                    "total_pairs": sum(counts), "max_pairs_per_frame": max(counts) if counts else None,
                    "solid_intrusion": {
                        "total_shared_face_pairs": sum(x["solid_intrusion"]["shared_face_pairs"] for x in per_frame if x["valid"]),
                        "total_contact_records": sum(x["solid_intrusion"]["contact_record_count"] for x in per_frame if x["valid"]),
                        "total_triangle_frame_hits": sum(x["solid_intrusion"]["triangle_count"] for x in per_frame if x["valid"]),
                        "unique_triangle_ids": sorted({i for x in per_frame if x["valid"] for i in x["solid_intrusion"]["triangle_ids"]}),
                        "complete": len(counts)==nf},
                    "per_frame": per_frame}
    exact_nan = int(np.isnan(pos).sum()+np.isnan(pt).sum())
    if cloth_positions_m is not None:
        exact_nan += int(np.isnan(cp).sum())
    audit = {}
    if include_volume_audit:
        audit["volume_audit"] = {
            "rest_signed_volume_m3": rest_total, "complete": all(row["valid"] for row in volume_rows),
            "peak_frame": peak, "peak_indent_volume_pct_rest":
                None if peak is None else volume_rows[peak]["volume_pct_rest"],
            "final_release_frame": final, "final_release_volume_pct_rest": volume_rows[final]["volume_pct_rest"],
            "per_frame": volume_rows,
        }
    return {**audit, "sample_source": sample_source, "sampled_only": True, "swept_verified": False,
            "peak_indent_mm": band["peak_mm"],
            "upper_bulge_mm": None if joint_peak is None else joint_peak["upper_bulge_mm"],
            "lower_bulge_mm": None if joint_peak is None else joint_peak["lower_bulge_mm"],
            "joint_hold": joint_hold, "joint_peak": joint_peak,
            "rebound_mm": None if rebound is None else rebound["recovered_mm"],
            "post_release_residual_mm": None if _summary(residual) is None else float(residual.max()),
            "cloth_tet_intersections": None if contacts is None or contacts["valid_frames"] != nf else contacts["total_pairs"],
            "solid_intrusion": None if contacts is None else contacts["solid_intrusion"],
            "solid_intrusions": None if contacts is None or contacts["valid_frames"] != nf else contacts["solid_intrusion"]["total_triangle_frame_hits"],
            "inverted_tets": sum(x["inverted"] for x in inversion),
            "max_pin_drift_mm": None if not np.isfinite(drift).all() else (float(drift.max()) if drift.size else 0.),
            "nan_count": exact_nan,
            "infinity_count": nan_pos+nan_pin+nan_cloth-exact_nan,
            "units": {"displacement": "mm", "signed_volume": "m^3"},
            "sample_frames": nf, "load_frame_indices": load.tolist(),
            "release_frame_indices": release.tolist(), "cohorts": {
                "band": b.tolist(), "lower_shoulder": l.tolist(), "upper_shoulder": u.tolist()},
            "band_indentation": band, "lower_shoulder_bulge": lower,
            "upper_shoulder_bulge": upper, "release_rebound": rebound,
            "final_residual_mm": _summary(residual), "final_release_step_mm": final_step,
            "inversions": {"total_inverted": sum(x["inverted"] for x in inversion),
                "total_degenerate": sum(x["degenerate"] for x in inversion),
                "total_nonfinite": sum(x["nonfinite"] for x in inversion), "per_frame": inversion},
            "pin_drift_mm": _summary(drift), "nonfinite": {
                "position_components": nan_pos, "pin_target_components": nan_pin,
                "cloth_components": nan_cloth, "total": nan_pos+nan_pin+nan_cloth},
            "cloth_tet_penetration": contacts}

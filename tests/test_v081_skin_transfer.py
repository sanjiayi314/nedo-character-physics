# SPDX-License-Identifier: Apache-2.0
"""Surface order, signed area and cache blend invariants on a folded patch."""
from types import SimpleNamespace

import numpy as np
import pytest

from nedo_hybrid.skin_transfer import SkinPatch


def _fixture():
    x = np.array([[0., .2, 0.], [1., .24, .1], [.1, .6, .1],
                  [1., .55, .15], [0., 0., 0.], [1., 0., 0.]])
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 0], [0, 5, 1]])
    w = np.array([.4, .6, 1., 1.])
    axis = np.array([0., 1., 0.])
    return x, faces, w, axis


def test_folded_patch_preserves_order_area_motion_and_rotation():
    x, f, w, axis = _fixture()
    patch = SkinPatch(f, w, x, axis)
    d = np.array([[.2, .1, -.1], [-.3, -.4, -.1], [.2, .4, -.2], [-.1, -.5, -.2]])
    result = patch.transfer(x, d)
    assert np.all(result[:, 2] < -.01)
    y = x.copy()
    y[:len(w)] += result
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    i, j = edges.T
    assert np.all(((x[j] - x[i]) @ axis) * ((y[j] - y[i]) @ axis) >= 0)

    def normal(p):
        a, b, c = p[f].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    assert np.all((normal(x) * normal(y)).sum(axis=1) > 0)
    rot = np.array([[.8, .6, 0.], [-.6, .8, 0.], [0., 0., 1.]])
    np.testing.assert_allclose(patch.transfer(x @ rot + 3., d @ rot), result @ rot, atol=1.e-9)
    np.testing.assert_array_equal(patch.transfer(x, d), result)
    np.testing.assert_array_equal(patch.transfer(x, 0. * d), 0. * d)
    with pytest.raises(ValueError):
        SkinPatch(f + 1, w, x, axis)


def test_native_target_blends_once_and_preserves_legacy_jobs():
    from nedo_hybrid.runner import _skin_target

    x, f, w, axis = _fixture()
    tet = SimpleNamespace(skin_tets=np.tile(np.arange(4), (4, 1)), skin_weights=np.eye(4))
    samples = x[None, :4].astype(np.float32)
    simulated = samples + np.array([.15, -.23, -.3], dtype=np.float32)
    soft = SimpleNamespace(index=0, tet_result=tet, target_frames=samples, target_weights=w)
    np.testing.assert_array_equal(_skin_target(soft, simulated, {}), simulated)
    arrays = dict(soft_0_skin_triangles=f, soft_0_skin_rim=x[None, 4:], soft_0_skin_axis=axis)
    pc2 = _skin_target(soft, simulated, arrays)
    expected = SkinPatch(f, w, x, axis).transfer(x, (simulated - samples)[0] * w[:, None])
    np.testing.assert_allclose((pc2 - samples)[0] * w[:, None], expected, atol=1.e-7)


def test_short_transverse_edges_resist_axial_stretch_next_to_fixed_rim():
    # An unevenly sampled strip moves away from its fixed root. Its two
    # closely spaced rows should stay together even under positive strain.
    x = np.array([[u, v, 0.] for v in (.01, .011, 1., .0) for u in (0., 1.)])
    f = np.array([[6, 7, 0], [0, 7, 1], [0, 1, 2], [2, 1, 3],
                  [2, 3, 4], [4, 3, 5]])
    w = np.ones(6)
    axis = np.array([0., 1., 0.])
    d = np.repeat(np.array([0., .2, .4]), 2)[:, None] * axis
    q = SkinPatch(f, w, x, axis).transfer(x, d)
    assert np.all(q[4:, 1] > .05)
    i, j = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).T
    q = np.vstack([q, np.zeros((2, 3))])
    assert np.all(np.abs((q[j] - q[i]) @ axis) <= .55 * np.linalg.norm(x[j] - x[i], axis=1) + 1e-8)


def test_steep_attachment_transition_is_smooth_and_corotates_in_3d():
    x = np.array([[u, v, .15*v**2] for v in (1., 2., 3., 4., 5., 6., 0.) for u in (0., 1.)])
    f = np.array([tri for j, k in zip((12, 0, 2, 4, 6, 8), range(0, 12, 2))
                  for tri in ([j, j+1, k], [k, j+1, k+1])])
    w = np.repeat([.2, .6, 1., 1., 1., 1.], 2)
    patch = SkinPatch(f, w, x, [0., 1., 0.])
    d = w[:, None] * [.2, .6, -.9]
    q = patch.transfer(x, d)
    # No step between constrained and free rows, no flattening at the tip.
    z = q.reshape(-1, 2, 3)[:, :, 2]
    assert np.max(np.abs(np.diff(z, n=2, axis=0))) < .14
    assert np.all(z[-1] < -.89)
    rot, _ = np.linalg.qr(np.random.default_rng(293).normal(size=(3, 3)))
    np.testing.assert_allclose(patch.transfer(x @ rot + 3., d @ rot), q @ rot, atol=1.e-10)
    np.testing.assert_array_equal(patch.transfer(x, d*0.), d*0.)


def _make_synthetic_grid_patch(nx: int, ny: int, *, localized: bool = False, seed: int = 42):
    rng = np.random.default_rng(seed)
    count = (ny - 1) * nx
    n = nx * ny
    x = np.zeros((n, 3), dtype=np.float64)

    def idx(r: int, c: int) -> int:
        return count + c if r == 0 else (r - 1) * nx + c

    u_vals = np.linspace(0.0, 1.0, nx)
    v_vals = np.linspace(0.0, 1.0, ny)
    for r in range(ny):
        v = v_vals[r]
        for c in range(nx):
            u = u_vals[c]
            x[idx(r, c)] = [u, v, 0.15 * v * v + 0.03 * np.sin(np.pi * u)]

    faces = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            v00, v01 = idx(r, c), idx(r, c + 1)
            v10, v11 = idx(r + 1, c), idx(r + 1, c + 1)
            faces.append([v00, v01, v10])
            faces.append([v10, v01, v11])
    faces = np.asarray(faces, dtype=np.int32)

    weights = np.ones(count, dtype=np.float64)
    for r in range(1, ny):
        w_val = min(1.0, max(0.15, 4.0 * r / max(ny - 1, 1)))
        for c in range(nx):
            weights[idx(r, c)] = w_val

    axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    delta = np.zeros((count, 3), dtype=np.float64)
    if localized:
        u = x[:count, 0]
        v = x[:count, 1]
        r2 = ((u - 0.5) / 0.18) ** 2 + ((v - 0.18) / 0.14) ** 2
        blob = np.maximum(0.0, 1.0 - r2) ** 2
        delta[:, 0] = 0.18 * blob * np.sin(4.0 * np.pi * u) * weights
        delta[:, 1] = -0.28 * blob * weights
        delta[:, 2] = -0.18 * blob * weights
    else:
        for r in range(1, ny):
            v = v_vals[r]
            for c in range(nx):
                u = u_vals[c]
                vid = idx(r, c)
                delta[vid] = weights[vid] * np.array([
                    0.20 * np.sin(2.0 * np.pi * u) * v,
                    -0.35 * np.sin(np.pi * v) - 0.18 * v,
                    -0.25 * v,
                ])
        delta += rng.normal(0.0, 0.015, size=delta.shape) * weights[:, None]
    return x, faces, weights, axis, delta


def _reference_transfer(triangles, weights, rest, outward, pose, blended_delta):
    """Unoptimized reference implementation of the original SkinPatch algorithm."""
    w = np.asarray(weights, dtype=np.float64)
    f = np.asarray(triangles)
    ax0 = np.asarray(outward, dtype=np.float64)
    ax0 = ax0 / np.linalg.norm(ax0)
    n = len(rest)
    count = len(w)
    r0 = np.asarray(rest[:count], dtype=np.float64)
    r0 = r0 - r0.mean(axis=0)
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    i, j = edges[edges[:, 0] < count].T
    mobility = np.zeros(n)
    mobility[:count] = w

    def scatter(indices, vectors):
        return np.column_stack([np.bincount(indices, v, minlength=n) for v in vectors.T])

    x = np.asarray(pose, dtype=np.float64)
    u, _, vt = np.linalg.svd(r0.T @ (x[:count] - x[:count].mean(axis=0)))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    axis = ax0 @ u @ vt
    length = np.linalg.norm(x[j] - x[i], axis=-1)
    scale = max(float(np.median(length)), 1e-12)
    eps = scale * 1e-9
    q = np.zeros_like(x)
    q[:count] = blended_delta

    a, b = np.concatenate([i, j]), np.concatenate([j, i])
    c = np.clip(scale / np.maximum(length, eps), 0.2, 5.0) ** 1.5
    c = np.concatenate([c, c])
    factor = 0.60 * mobility / np.maximum(np.bincount(a, c, minlength=n), 1e-12)
    for _ in range(5):
        q += factor[:, None] * scatter(a, c[:, None] * (q[b] - q[a]))

    ramp = np.zeros(n)
    np.maximum.at(ramp, a, np.abs(mobility[b] - mobility[a]))
    if ramp.any():
        np.maximum.at(ramp, a, 0.5 * ramp[b])
        relax = factor * np.minimum(1.0, 2.0 * ramp)
        for _ in range(4):
            q += relax[:, None] * scatter(a, c[:, None] * (q[b] - q[a]))

    span = (x[j] - x[i]) @ axis
    span[np.abs(span) <= 1e-12 * scale] = 0.0
    sign = np.sign(span)
    axial_floor = -np.minimum(0.70 * np.abs(span), 0.50 * length)
    tolerance = np.maximum(0.002 * length, eps)
    for _ in range(80):
        d = q[j] - q[i]
        axial = d @ axis
        transverse = d - axial[:, None] * axis
        excess = np.maximum(
            0.0, 1.0 - 0.68 * length / np.maximum(np.linalg.norm(transverse, axis=-1), eps)
        )
        limited = np.clip(sign * axial, axial_floor, 0.50 * length)
        step = excess[:, None] * transverse + (axial - sign * limited)[:, None] * axis
        bad = np.linalg.norm(step, axis=-1) > tolerance
        if not bad.any():
            break
        left, right = i[bad], j[bad]
        shift = step[bad] / (mobility[left] + mobility[right])[:, None]
        ids = np.concatenate([left, right])
        degree = np.maximum(1, np.bincount(ids, minlength=n))
        q += (0.86 * mobility / degree)[:, None] * scatter(ids, np.concatenate([shift, -shift]))

    lo, hi = np.where(span > 0, i, j), np.where(span > 0, j, i)
    lo, hi = np.r_[lo, hi], np.r_[hi, lo]
    limit = np.r_[np.minimum(0.75 * np.abs(span), 0.55 * length), 0.55 * length]
    t = q @ axis
    for _ in range(n):
        bad = t[lo] - t[hi] > limit + eps
        if not bad.any():
            break
        left, right = lo[bad], hi[bad]
        tl, tr = t[left], t[right]
        np.minimum.at(t, left, np.maximum(0.0, tr + limit[bad]))
        np.maximum.at(t, right, np.minimum(0.0, tl - limit[bad]))
    q += (t - q @ axis)[:, None] * axis

    pa, pb, pc = x[f].transpose(1, 0, 2)
    normal = np.cross(pb - pa, pc - pa)
    area = np.linalg.norm(normal, axis=-1)
    normal /= np.maximum(area, eps**2)[:, None]
    for _ in range(20):
        y = (x + q)[f]
        pa, pb, pc = y.transpose(1, 0, 2)
        signed = np.einsum("ij,ij->i", np.cross(pb - pa, pc - pa), normal)
        bad = (signed < 0.35 * area) & (area > eps**2)
        if not bad.any():
            break
        ids, tri = f[bad], y[bad]
        grad = np.cross(tri[:, [1, 2, 0]] - tri[:, [2, 0, 1]], normal[bad, None])
        grad -= (grad @ axis)[:, :, None] * axis
        weighted = grad * mobility[ids, None]
        denom = np.einsum("ijk,ijk->i", weighted, grad)
        step = (0.36 * area[bad] - signed[bad]) / np.maximum(denom, eps**2)
        delta_f = weighted * step[:, None, None]
        degree = np.maximum(1, np.bincount(ids.ravel(), minlength=n))
        q += 0.8 * scatter(ids.ravel(), delta_f.reshape(-1, 3)) / degree[:, None]
    return q[:count]


@pytest.mark.parametrize(
    ("nx", "ny", "localized"),
    [
        (10, 10, False),
        (20, 20, False),
        (20, 20, True),
        (40, 40, False),
    ],
)
def test_multiscale_optimized_matches_reference_and_preserves_invariants(nx, ny, localized):
    x, faces, weights, axis, delta = _make_synthetic_grid_patch(nx, ny, localized=localized)
    patch = SkinPatch(faces, weights, x, axis)
    actual = patch.transfer(x, delta)
    expected = _reference_transfer(faces, weights, x, axis, x, delta)

    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(patch.transfer(x, np.zeros_like(delta)), np.zeros_like(delta))

    # Axial order preservation
    y = x.copy()
    y[: len(weights)] += actual
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    ei, ej = edges.T
    assert np.all(((x[ej] - x[ei]) @ axis) * ((y[ej] - y[ei]) @ axis) >= -1e-12)

    # Projected signed triangle area positivity
    xa, xb, xc = x[faces].transpose(1, 0, 2)
    ya, yb, yc = y[faces].transpose(1, 0, 2)
    assert np.all((np.cross(xb - xa, xc - xa) * np.cross(yb - ya, yc - ya)).sum(axis=1) > 0.0)

    # Rigid 3D rotation + translation covariance
    rot, _ = np.linalg.qr(np.random.default_rng(nx * 31 + ny).normal(size=(3, 3)))
    if np.linalg.det(rot) < 0:
        rot[:, -1] *= -1.0
    shifted = patch.transfer(x @ rot + np.array([2.5, -1.3, 0.7]), delta @ rot)
    np.testing.assert_allclose(shifted, actual @ rot, atol=1e-9)


def test_active_frontier_avoids_full_mesh_scans_across_stages():
    """Anti-regression guard: sparse active frontiers must avoid full-mesh scans in Stages 2, 3, 4."""
    # Localized fold exercises sparse frontiers in Stages 2 (strain) and 3 (chain closure).
    x_loc, faces_loc, weights_loc, axis_loc, delta_loc = _make_synthetic_grid_patch(
        40, 40, localized=True, seed=11
    )
    patch_loc = SkinPatch(faces_loc, weights_loc, x_loc, axis_loc)
    actual_loc = patch_loc.transfer(x_loc, delta_loc)
    expected_loc = _reference_transfer(faces_loc, weights_loc, x_loc, axis_loc, x_loc, delta_loc)
    np.testing.assert_allclose(actual_loc, expected_loc, atol=1e-12, rtol=1e-12)

    st_loc = patch_loc._last_stats
    e_loc = len(patch_loc.i)
    assert st_loc["strain_iters"] > 1
    assert st_loc["strain_edges_checked"] < 0.5 * st_loc["strain_iters"] * e_loc
    assert st_loc["chain_iters"] > 1
    assert st_loc["chain_arcs_checked"] < 0.3 * st_loc["chain_iters"] * (2 * e_loc)

    # Heavy fold exercises sparse frontiers in Stages 3 (chain closure) and 4 (area barrier).
    x_glb, faces_glb, weights_glb, axis_glb, delta_glb = _make_synthetic_grid_patch(
        40, 40, localized=False, seed=42
    )
    patch_glb = SkinPatch(faces_glb, weights_glb, x_glb, axis_glb)
    patch_glb.transfer(x_glb, delta_glb)
    st_glb = patch_glb._last_stats
    e_glb = len(patch_glb.i)
    f_glb = len(faces_glb)
    assert st_glb["chain_iters"] > 1
    assert st_glb["chain_arcs_checked"] < 0.6 * st_glb["chain_iters"] * (2 * e_glb)
    assert st_glb["area_iters"] > 1
    assert st_glb["area_faces_checked"] < 0.5 * st_glb["area_iters"] * f_glb


@pytest.mark.parametrize("seed", [1, 4, 11])
def test_frontiers_match_reference_under_uneven_rotated_and_degenerate_input(seed):
    x, f, w, axis, delta = _make_synthetic_grid_patch(12, 14, seed=seed)
    rng = np.random.default_rng(seed)
    # Reversed/duplicate/zero-area faces, nonuniform weights and an animated rest pose.
    f = np.vstack([f[::-1], f[:4], [1, 1, 1]])
    w *= rng.uniform(.03, 1, size=w.shape)
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    y = (x + rng.normal(0, .003, size=x.shape)) @ rot + [3, -4, 5]
    d = (delta + rng.normal(0, .12, size=delta.shape)) @ rot
    patch = SkinPatch(f, w, x, axis)
    actual = patch.transfer(y, d)
    expected = _reference_transfer(f, w, x, axis, y, d)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    # A transfer is stateless and cached topology must not alias its caller's input.
    f[:] = 0
    np.testing.assert_array_equal(patch.transfer(y, d), actual)


def test_skin_transfer_remains_pure_numpy_zero_extra_dependencies():
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "nedo_hybrid" / "skin_transfer.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "numpy"}, f"Unexpected imports in skin_transfer.py: {imported}"

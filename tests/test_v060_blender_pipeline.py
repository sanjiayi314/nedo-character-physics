# SPDX-License-Identifier: Apache-2.0
"""v0.6.0 Blender pipeline: footprint recess, thin follower, upsampler, deep pre-flight, new config.

Pure NumPy/SciPy tests run under plain ``python -m pytest -q`` (``bpy`` is stubbed only while the
Blender-facing modules are imported). The ``blender_*`` tests need a real ``bpy``; they skip under
pytest and run when this file is executed by Blender:

    blender --background --factory-startup --python-exit-code 1 --python tests/test_v060_blender_pipeline.py
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import inspect
import json
import re
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "blender_nedo"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import bpy  # type: ignore[import-not-found]

    HAS_BPY = True
except ImportError:
    bpy = None
    HAS_BPY = False

try:
    import scipy  # noqa: F401

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import pytest
except ImportError:  # Blender's Python
    pytest = None


class SkipTest(Exception):
    pass


def skip(msg: str):
    if pytest is not None:
        pytest.skip(msg)
    raise SkipTest(msg)


@contextlib.contextmanager
def expect_error(exc_type, match: str = ""):
    try:
        yield
    except exc_type as exc:
        assert re.search(match, str(exc)), f"error {exc!r} does not match {match!r}"
    else:
        raise AssertionError(f"{exc_type.__name__} was not raised")


# ---------------------------------------------------------------------------
# Module loading
# ---------------------------------------------------------------------------


def _load_standalone(name: str):
    """Load a bpy-free blender_nedo module by path (the package __init__ needs bpy)."""
    spec = importlib.util.spec_from_file_location(f"_v060_{name}", PKG_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gt = _load_standalone("garment_transfer")
dp = _load_standalone("deep_preflight")

_BL_MODULES: dict[str, object] = {}


def _blender_module(name: str):
    """Import ``blender_nedo.<name>``; with a stubbed bpy/bmesh/mathutils when Blender is absent."""
    if name in _BL_MODULES:
        return _BL_MODULES[name]
    if HAS_BPY:
        mod = importlib.import_module(f"blender_nedo.{name}")
        _BL_MODULES[name] = mod
        return mod
    stub_names = ["bpy", "bmesh", "mathutils", "mathutils.bvhtree"]
    touched = stub_names + ["blender_nedo"]
    saved = {n: sys.modules.get(n) for n in touched}
    saved.update({n: m for n, m in sys.modules.items() if n.startswith("blender_nedo.")})
    try:
        for n in stub_names:
            sys.modules[n] = mock.MagicMock(name=n)
        pkg = types.ModuleType("blender_nedo")
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules["blender_nedo"] = pkg
        mod = importlib.import_module(f"blender_nedo.{name}")
    finally:
        for n in list(sys.modules):
            if n.startswith("blender_nedo."):
                del sys.modules[n]
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    _BL_MODULES[name] = mod
    return mod


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def uv_sphere(radius=1.0, n_lat=12, n_lon=24, center=(0.0, 0.0, 0.0)):
    verts = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        th = np.pi * i / n_lat
        for j in range(n_lon):
            ph = 2.0 * np.pi * j / n_lon
            verts.append([radius * np.sin(th) * np.cos(ph), radius * np.sin(th) * np.sin(ph), radius * np.cos(th)])
    verts.append([0.0, 0.0, -radius])
    verts = np.asarray(verts) + np.asarray(center)
    faces = []
    for j in range(n_lon):
        faces.append([0, 1 + j, 1 + (j + 1) % n_lon])
    for i in range(n_lat - 2):
        a, b = 1 + i * n_lon, 1 + (i + 1) * n_lon
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            faces.append([a + j, b + j, b + j2])
            faces.append([a + j, b + j2, a + j2])
    last = len(verts) - 1
    base = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([last, base + (j + 1) % n_lon, base + j])
    faces = np.asarray(faces, dtype=np.int32)
    p = verts[faces]
    vol = np.einsum("fi,fi->f", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()
    if vol < 0:
        faces = faces[:, ::-1].copy()
    return verts.astype(np.float64), faces


def ribbon_surface(nr, nw, comps=1):
    """Curved dense ribbon grid (length x width), cubic-free: wraps and bulges."""
    r = np.linspace(0.0, 1.0, nr)[:, None]
    w = np.linspace(0.0, 1.0, nw)[None, :]
    out = []
    for c in range(comps):
        ang = 1.2 * np.pi * r + 0.3 * c
        x = (0.1 + 0.02 * w) * np.cos(ang)
        y = (0.1 + 0.02 * w) * np.sin(ang)
        z = 0.3 * w + 0.01 * np.sin(3.0 * np.pi * r) + 0.5 * c
        out.append(np.stack([x + 0 * z, y + 0 * z, z + 0 * x], axis=2).reshape(-1, 3))
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# upsample_grid_pc2 / build_subsampled_ribbon_grid
# ---------------------------------------------------------------------------


def test_upsample_reproduces_cubic_surfaces_and_keeps_knots_exact():
    nr, nw, comps = 25, 13, 2
    rows = np.array([0, 4, 8, 12, 16, 20, 24])
    cols = np.array([0, 3, 6, 9, 12])
    rr, ww = np.meshgrid(np.arange(nr) / (nr - 1.0), np.arange(nw) / (nw - 1.0), indexing="ij")
    dense = []
    for c in range(comps):
        x = 0.3 * rr**3 - 0.2 * rr * ww**2 + 0.05 * ww**3 + c
        y = 0.1 * ww**3 + 0.2 * rr**2 * ww
        z = rr - 0.4 * rr**3 + 0.3 * ww
        dense.append(np.stack([x, y, z], axis=2).reshape(-1, 3))
    dense = np.concatenate(dense)
    frames = np.stack([dense * s for s in (1.0, 1.7, -0.6)])  # (T, N, 3), exact cubic in every frame
    ids = np.arange(comps * nr * nw).reshape(comps, nr, nw)
    sim = frames[:, ids[:, rows][:, :, cols].reshape(-1)]
    out = gt.upsample_grid_pc2(sim, comps, len(rows), len(cols), nr, nw, rows, cols)
    assert out.shape == frames.shape and out.dtype == np.float32
    assert np.abs(out - frames).max() < 2e-5  # cubic polynomials are reproduced exactly (float32 rounding)
    sim_dst = ids[:, rows][:, :, cols].reshape(-1)
    assert np.array_equal(out[:, sim_dst], sim.astype(np.float32))  # sim vertices bit-exact
    for r in (0, nr - 1):  # seam rows and corners are exact
        seam = ids[:, r, :].reshape(-1)
        assert np.abs(out[:, seam] - frames[:, seam]).max() < 2e-5


def test_upsample_is_c2_smoother_than_linear_on_curved_ribbon():
    nr, nw = 61, 9
    dense = ribbon_surface(nr, nw)
    rows = np.arange(0, nr, 6).tolist() + [nr - 1] if (nr - 1) % 6 else np.arange(0, nr, 6).tolist()
    rows = np.unique(rows)
    cols = np.arange(nw)
    ids = np.arange(nr * nw).reshape(nr, nw)
    sim = dense[ids[rows][:, cols].reshape(-1)][None]
    out = gt.upsample_grid_pc2(sim, 1, len(rows), nw, nr, nw, rows, cols)[0].astype(np.float64)
    err = np.abs(out - dense).max()
    assert err < 3e-4, err
    # linear upsampling along rows for comparison
    grid = sim[0].reshape(len(rows), nw, 3)
    lin = np.stack([np.stack([np.interp(np.arange(nr), rows, grid[:, w, c]) for c in range(3)], -1) for w in range(nw)], 1)
    d2c = np.diff(out.reshape(nr, nw, 3), 2, axis=0)
    d2l = np.diff(lin, 2, axis=0)
    jump_c = np.abs(np.diff(d2c, axis=0)).max()
    jump_l = np.abs(np.diff(d2l, axis=0)).max()
    assert jump_c < 0.35 * jump_l, (jump_c, jump_l)


def test_numpy_spline_operator_matches_scipy_cubic_spline():
    if not HAS_SCIPY:
        skip("scipy not installed")
    from scipy.interpolate import CubicSpline

    for knots in ([0, 5, 9, 14, 20, 30], [0, 2, 7, 11], [0, 4, 10], [0, 12]):
        xe = np.arange(knots[-1] + 1, dtype=float)
        ref = CubicSpline(np.asarray(knots, float), np.eye(len(knots)), bc_type="not-a-knot")(xe)
        mine = gt._not_a_knot_operator_numpy(np.asarray(knots, float), xe)
        assert np.abs(ref - mine).max() < 1e-9, knots
        assert np.abs(gt.spline_upsample_operator(knots, knots[-1] + 1) - ref).max() < 1e-9


def test_upsample_validation_errors():
    sim = np.zeros((2, 6, 3), np.float32)
    ok = dict(nr_sim=3, nw_sim=2, nr_dst=5, nw_dst=2, row_ids=[0, 2, 4], col_ids=[0, 1])
    gt.upsample_grid_pc2(sim, 1, **ok)
    with expect_error(ValueError, "row_ids"):
        gt.upsample_grid_pc2(sim, 1, **{**ok, "row_ids": [0, 2, 3]})  # last row must be nr_dst - 1
    with expect_error(ValueError, "strictly increasing"):
        gt.upsample_grid_pc2(sim, 1, **{**ok, "row_ids": [0, 0, 4]})
    with expect_error(ValueError, "NaN"):
        bad = sim.copy()
        bad[0, 0, 0] = np.nan
        gt.upsample_grid_pc2(bad, 1, **ok)
    with expect_error(ValueError, "components"):
        gt.upsample_grid_pc2(sim, 2, **ok)
    with expect_error(ValueError, "shape"):
        gt.upsample_grid_pc2(sim[0], 1, **ok)


def test_build_subsampled_ribbon_grid_keeps_corners_and_seam_rows():
    nr, nw, comps = 23, 7, 3
    src = ribbon_surface(nr, nw, comps)
    sim_pts, faces, meta = gt.build_subsampled_ribbon_grid(src, comps, nr, nw, 5, 3)
    assert meta["row_ids"][0] == 0 and meta["row_ids"][-1] == nr - 1  # 22 is not a multiple of 5
    assert meta["col_ids"][0] == 0 and meta["col_ids"][-1] == nw - 1
    n_sim = meta["nr_sim"] * meta["nw_sim"]
    assert sim_pts.shape == (comps * n_sim, 3) and sim_pts.dtype == np.float32
    grid = sim_pts.reshape(comps, meta["nr_sim"], meta["nw_sim"], 3)
    full = src.reshape(comps, nr, nw, 3)
    for c in range(comps):
        for (a, b) in ((0, 0), (0, nw - 1), (nr - 1, 0), (nr - 1, nw - 1)):
            sa, sb = (0 if a == 0 else -1), (0 if b == 0 else -1)
            assert np.allclose(grid[c, sa, sb], full[c, a, b], atol=1e-7)
        cid = meta["col_ids"]
        assert np.allclose(grid[c, 0], full[c, 0][cid], atol=1e-7) and np.allclose(grid[c, -1], full[c, -1][cid], atol=1e-7)
    assert len(faces) == comps * 2 * (meta["nr_sim"] - 1) * (meta["nw_sim"] - 1)
    assert faces.dtype == np.int32 and faces.min() == 0 and faces.max() == comps * n_sim - 1
    # all triangles non-degenerate and consistently oriented within a component
    p = sim_pts[faces[: 2 * (meta["nr_sim"] - 1) * (meta["nw_sim"] - 1)]].astype(np.float64)
    assert np.all(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) > 0)
    # round trip: upsample the sim grid back to the dense ribbon
    out = gt.upsample_grid_pc2(sim_pts[None], comps, meta["nr_sim"], meta["nw_sim"], nr, nw, meta["row_ids"], meta["col_ids"])
    assert np.abs(out[0] - src).max() < 6e-3
    assert np.allclose(out[0].reshape(comps, nr, nw, 3)[:, [0, -1]], full[:, [0, -1]], atol=1e-6)
    with expect_error(ValueError, "step"):
        gt.build_subsampled_ribbon_grid(src, comps, nr, nw, 0, 1)


# ---------------------------------------------------------------------------
# compute_thin_follower_frames
# ---------------------------------------------------------------------------


def _cyl(cx, radius, z_levels, n_ang=24):
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    return np.array([[cx + radius * np.cos(a), radius * np.sin(a), z] for z in z_levels for a in ang])


def _thigh_setup(t_frames=12):
    z = np.linspace(0.0, 0.4, 9)
    body_rest = np.concatenate([_cyl(0.052, 0.05, z), _cyl(-0.052, 0.05, z)])
    garment_rest = np.concatenate([_cyl(0.052, 0.0515, z, 36), _cyl(-0.052, 0.0515, z, 36)])
    return body_rest, garment_rest, t_frames


def test_thin_follower_transfers_soft_displacement_with_side_split_isolation():
    body_rest, g_rest, T = _thigh_setup(4)
    nb = len(body_rest)
    left_b = body_rest[:, 0] > 0
    arm = np.repeat(body_rest[None], T, 0)
    soft = arm.copy()
    soft[2:, left_b] += np.array([0.01, 0.0, 0.0])  # left flesh bulges 10 mm from frame 2
    g_arm = np.repeat(g_rest[None], T, 0)
    left_g = g_rest[:, 0] > 0
    assert (g_rest[~left_g, 0] < 0).all() and abs(g_rest[~left_g, 0].max()) < 1e-3  # inner-thigh gap ~ 0

    out, info = gt.compute_thin_follower_frames(body_rest, arm, soft, g_rest, g_arm, k=8, side_split=True)
    assert out.shape == g_arm.shape and out.dtype == np.float32 and np.isfinite(out).all()
    assert np.allclose(out[:2], g_arm[:2], atol=1e-7)  # nothing before the soft motion starts
    d = out[3] - g_arm[3]
    assert np.allclose(d[left_g], [0.01, 0, 0], atol=1e-6)  # weights sum to one -> exact transfer
    assert np.abs(d[~left_g]).max() < 1e-6  # right thigh never contaminated by the left one
    assert info["side_split"] and abs(info["max_follow_displacement_m"] - 0.01) < 1e-6

    leaky, _ = gt.compute_thin_follower_frames(body_rest, arm, soft, g_rest, g_arm, k=8, side_split=False)
    assert np.abs((leaky[3] - g_arm[3])[~left_g]).max() > 1e-4  # without the split inner thighs interfere


def test_thin_follower_z_fade_and_validation():
    body_rest, g_rest, T = _thigh_setup(3)
    arm = np.repeat(body_rest[None], T, 0)
    soft = arm + np.array([0.0, 0.01, 0.0])
    g_arm = np.repeat(g_rest[None], T, 0)
    out, _ = gt.compute_thin_follower_frames(body_rest, arm, soft, g_rest, g_arm, z_min=0.2, z_fade=0.1)
    dy = (out[1] - g_arm[1])[:, 1]
    z = g_rest[:, 2]
    assert np.abs(dy[z <= 0.1 - 1e-9]).max() < 1e-7  # below z_min - z_fade: untouched
    assert np.allclose(dy[z >= 0.2], 0.01, atol=1e-6)  # at/above z_min: full follow
    mid = (z > 0.1 + 1e-6) & (z < 0.2 - 1e-6)
    assert mid.any() and np.all((dy[mid] > 0) & (dy[mid] < 0.01))
    with expect_error(ValueError, "garment_arm_frames"):
        gt.compute_thin_follower_frames(body_rest, arm, soft, g_rest, g_arm[:2])
    with expect_error(ValueError, "NaN"):
        bad = soft.copy()
        bad[0, 0, 0] = np.nan
        gt.compute_thin_follower_frames(body_rest, arm, bad, g_rest, g_arm)


def test_thin_follower_outer_groove_and_post_release_fadeout():
    body_rest, g_rest, _ = _thigh_setup()
    T = 14
    arm = np.repeat(body_rest[None], T, 0)
    g_arm = np.repeat(g_rest[None], T, 0)
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ribbon = np.array([[0.052 + 0.0505 * np.cos(a), 0.0505 * np.sin(a), z] for z in (0.295, 0.30, 0.305) for a in ang])
    rib_frames = np.repeat(ribbon[None], T, 0)
    kw = dict(outer_ribbon_frames=rib_frames, outer_clearance_m=0.0022, outer_release_frame=3)
    out, info = gt.compute_thin_follower_frames(body_rest, arm, arm, g_rest, g_arm, **kw)
    left = g_rest[:, 0] > 0
    rho = lambda f: np.hypot(f[:, 0] - 0.052, f[:, 1])  # noqa: E731
    z = g_rest[:, 2]
    under = left & (np.abs(z - 0.30) < 0.0051)
    assert under.any()
    assert np.allclose(rho(out[0].astype(np.float64))[under], 0.0505 - 0.0022, atol=2e-4)  # groove depth
    far = left & (np.abs(z - 0.30) > 0.05)
    assert np.abs(out[0][far] - g_arm[0][far]).max() < 1e-6  # confined to the ribbon band
    assert np.abs(out[0][~left] - g_arm[0][~left]).max() < 1e-6  # other leg has no ribbon
    assert info["groove_applied"] and info["groove_max_indent_m"] > 0.003
    # smooth axial skirt: indentation decays monotonically away from the band centre
    sk = left & (np.abs(g_rest[:, 1]) < 1e-9) & (g_rest[:, 0] > 0.052)
    ind = (rho(g_arm[0].astype(np.float64)) - rho(out[0].astype(np.float64)))[sk]
    order = np.argsort(np.abs(z[sk] - 0.30))
    assert np.all(np.diff(ind[order]) <= 1e-6)
    # fully held until release, fades to the plain follower result over 6 frames, then gone
    depth = np.array([np.abs(out[t] - g_arm[t]).max() for t in range(T)])
    assert np.allclose(depth[:4], depth[0], atol=1e-6)
    assert np.all(np.diff(depth[3:10]) <= 1e-7) and 0.0 < depth[6] < depth[0]
    assert depth[3 + 6] < 1e-6 and depth[-1] < 1e-6
    assert gt.release_fade_strength(10, None) == 1.0 and gt.release_fade_strength(3, 3) == 1.0
    assert gt.release_fade_strength(9, 3) == 0.0


# ---------------------------------------------------------------------------
# deep_preflight
# ---------------------------------------------------------------------------


def test_gravity_sag_estimate_and_warning():
    sag = dp.estimate_gravity_sag_mm(0.12, 4000.0, 950.0)
    assert abs(sag - 0.5 * 950.0 * 9.81 * 0.12**2 / 4000.0 * 1000.0) < 1e-9
    s, msg = dp.gravity_sag_warning("Bust_L", 0.12, 4000.0, 950.0)
    assert s > 12.0 and msg and "gravity_scale" in msg and "kPa" in msg and "Bust_L" in msg
    s2, msg2 = dp.gravity_sag_warning("Bust_L", 0.12, 4000.0, 950.0, gravity_scale=0.1)
    assert abs(s2 - 0.1 * s) < 1e-9 and msg2 is None
    assert dp.estimate_gravity_sag_mm(0.12, 8000.0, 950.0, gravity_scale=0.0) == 0.0
    with expect_error(ValueError, "young_modulus_pa"):
        dp.estimate_gravity_sag_mm(0.1, 0.0, 950.0)


def _divergence_case(patch_offset_m=0.0, global_offset_m=0.0, mask_patch=False):
    pv, pf = uv_sphere(0.1, 24, 48)
    rng = np.random.default_rng(3)
    d = rng.normal(size=(1500, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    body = d * (0.1 + global_offset_m)
    patch = d[:, 2] > 0.9
    body = np.where(patch[:, None], d * (0.1 - patch_offset_m), body)
    T = 3
    body_f, proxy_f = np.repeat(body[None], T, 0), np.repeat(pv[None], T, 0)
    mask = np.ones(len(body), bool)
    if mask_patch:
        mask[patch] = False
    return body_f, proxy_f, pf, mask


def test_proxy_body_divergence_pass_warn_fail():
    ok = dp.audit_proxy_body_divergence(*_divergence_case())
    assert ok["ok"] and ok["level"] == "ok" and ok["max_mm"] < 1.0 and ok["frames_sampled"] == [0, 1, 2]
    warn = dp.audit_proxy_body_divergence(*_divergence_case(global_offset_m=0.005))
    assert warn["ok"] and warn["level"] == "warn" and warn["p95_mm"] > 3.5
    bad = dp.audit_proxy_body_divergence(*_divergence_case(patch_offset_m=0.038))
    assert not bad["ok"] and bad["level"] == "error" and bad["max_mm"] > 30.0 and "divergence" in bad["message"]
    masked = dp.audit_proxy_body_divergence(*_divergence_case(patch_offset_m=0.038, mask_patch=True))
    assert masked["ok"] and masked["level"] == "ok"  # the soft region is excluded by non_soft_mask
    with expect_error(ValueError, "non_soft_mask"):
        dp.audit_proxy_body_divergence(*_divergence_case()[:3], np.ones(5, bool))


def test_proxy_body_divergence_interior_cavities_and_motion_drift():
    # Real-character mode: interior cavities (mouth/tongue/inner pelvis >6mm inside closed proxy)
    # and slender far extremities (20mm outside proxy, zero motion drift) downgrade to warn, while
    # near-soft spillover (>15mm), animation drift (>15mm), and global shift still fail as error.
    body_f, proxy_f, pf, mask = _divergence_case()
    pts = body_f[0].copy()
    # 1. Push a small interior cavity cluster 30 mm inward (inside proxy) + a far fingertip 20 mm outward
    cavity = (pts[:, 2] > 0.085) & (pts[:, 0] > 0.0)
    tip = (pts[:, 2] < -0.092) & (pts[:, 0] < 0.0)
    pts[cavity] *= 0.70  # 30 mm inside sphere of radius 0.10 m
    pts[tip] *= 1.20     # 20 mm outside sphere (thin extremity far from soft region)
    b_static = np.repeat(pts[None], 3, axis=0)
    rest_inside = np.linalg.norm(pts, axis=1) < 0.10
    near_soft = (pts[:, 2] > -0.03) & (pts[:, 2] < 0.03)  # equator = near torso/soft region

    res_ok_warn = dp.audit_proxy_body_divergence(
        b_static, proxy_f, pf, mask, rest_inside_mask=rest_inside, near_soft_mask=near_soft
    )
    assert res_ok_warn["ok"] is True and res_ok_warn["level"] in {"ok", "warn"}, res_ok_warn
    assert res_ok_warn["interior_excluded_count"] >= int(cavity.sum())
    assert res_ok_warn["motion_drift_max_mm"] < 1e-6

    # 2. Near-soft recess spillover (22 mm dent at equator) MUST still fail as error
    pts_spill = pts.copy()
    spill = near_soft & (pts[:, 0] > 0.08)
    pts_spill[spill] *= 1.22  # body 22 mm outside dented proxy
    res_spill = dp.audit_proxy_body_divergence(
        np.repeat(pts_spill[None], 3, axis=0), proxy_f, pf, mask,
        rest_inside_mask=(np.linalg.norm(pts_spill, axis=1) < 0.10), near_soft_mask=near_soft,
    )
    assert res_spill["ok"] is False and res_spill["level"] == "error" and res_spill["near_soft_max_mm"] > 15.0

    # 3. Dynamic animation drift (proxy frozen on frame 1 while body moves 25 mm) MUST still fail as error
    b_moved = b_static.copy()
    b_moved[1:, :, 2] += 0.025
    res_drift = dp.audit_proxy_body_divergence(
        b_moved, proxy_f, pf, mask, rest_inside_mask=rest_inside, near_soft_mask=near_soft
    )
    assert res_drift["ok"] is False and res_drift["level"] == "error" and res_drift["motion_drift_max_mm"] > 15.0

    # 4. Whole-body shift (median > 6 mm) MUST NOT mask interior vertices and MUST fail as error
    b_shift = body_f.copy()
    b_shift[:, :, 0] += 0.030
    res_shift = dp.audit_proxy_body_divergence(
        b_shift, proxy_f, pf, mask,
        rest_inside_mask=np.ones(len(pts), dtype=bool), near_soft_mask=near_soft,
    )
    assert res_shift["ok"] is False and res_shift["level"] == "error" and res_shift["interior_excluded_count"] == 0


def _patch_frames(T=4):
    s = 0.01
    g = np.array([[i * s, j * s, 0.0] for j in range(3) for i in range(3)])
    tris = []
    for j in range(2):
        for i in range(2):
            a = j * 3 + i
            tris += [[a, a + 1, a + 4], [a, a + 4, a + 3]]
    return np.repeat(g[None], T, 0), np.array(tris)


def test_pinned_base_stretch_fails_in_audit_passes_in_rigid_kabsch():
    frames, tris = _patch_frames()
    ok = dp.audit_pinned_base_stretch(frames, [tris])
    assert ok["ok"] and ok["level"] == "ok" and abs(ok["max_stretch_ratio"] - 1.0) < 1e-9

    stretched = frames.copy()
    stretched[2] *= 3.2
    bad = dp.audit_pinned_base_stretch(stretched, {"Bust_L": tris}, pin_mode="audit")
    assert not bad["ok"] and bad["level"] == "error" and bad["max_stretch_ratio"] > 3.19
    assert bad["cages"][0]["cage"] == "Bust_L" and bad["cages"][0]["worst_frame"] == 2 and "3.2" in bad["errors"][0]
    assert not dp.audit_pinned_base_stretch(stretched, [tris], pin_mode="correct")["ok"]
    info = dp.audit_pinned_base_stretch(stretched, [tris], pin_mode="rigid_kabsch")
    assert info["ok"] and info["informational"] and not info["errors"]
    assert info["max_stretch_ratio"] > 3.19 and any("info" in w for w in info["warnings"])

    mild = frames.copy()
    mild[1] *= 1.5
    w = dp.audit_pinned_base_stretch(mild, [tris])
    assert w["ok"] and w["level"] == "warn" and w["warnings"]

    flipped = frames.copy()
    flipped[3, 4] = [0.025, 0.025, 0.0]  # centre vertex pushed through the patch boundary
    f = dp.audit_pinned_base_stretch(flipped, [tris], pin_mode="audit")
    assert not f["ok"] and f["cages"][0]["flipped_faces"] > 0 and f["cages"][0]["first_flip_frame"] == 3
    assert dp.audit_pinned_base_stretch(flipped, [tris], pin_mode="rigid_kabsch")["ok"]
    # 1-D vertex ids + body_faces form
    ids = dp.audit_pinned_base_stretch(stretched, [np.arange(9)], body_faces=tris, pin_mode="audit")
    assert not ids["ok"] and ids["cages"][0]["num_triangles"] == 8
    with expect_error(ValueError, "pin_mode"):
        dp.audit_pinned_base_stretch(frames, [tris], pin_mode="nonsense")


def _stab_case(pin_start, pin_move, T=8, cage_step=0.04):
    cv, cf = uv_sphere(0.05, 12, 24)
    rng = np.random.default_rng(1)
    d = rng.normal(size=(40, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    body0 = d * 0.07
    shift = np.array([cage_step, 0.0, 0.0])
    ang = np.deg2rad(4.0)
    body = []
    for t in range(T):
        c, s = np.cos(ang * t), np.sin(ang * t)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        body.append(body0 @ rot.T + shift * t)
    body = np.stack(body)
    pins = np.array(pin_start, float)[None] + 0 * np.arange(T)[:, None, None]
    if pin_move == "with_body":  # pin glued to the (rotating, translating) cage
        pins = np.stack([np.array(pin_start) @ np.array([[np.cos(ang * t), -np.sin(ang * t), 0],
                                                         [np.sin(ang * t), np.cos(ang * t), 0], [0, 0, 1]]).T
                         + shift * t for t in range(T)])[:, None, :]
    far = np.array([[0.0, 0.0, 1.0], [0.3, 0.3, 0.3]])
    cloth = np.concatenate([pins, np.repeat(far[None], T, 0)], axis=1)
    mask = np.array([True, False, False])
    return [cloth], [mask], body, [(cv, cf)]


def test_cloth_pin_cage_stab_detection_uses_rigid_tracking():
    cl, mk, body, cages = _stab_case([0.02, 0.0, 0.0], "with_body")
    stab = dp.audit_cloth_pin_cage_clearance(cl, mk, [None], body, cages)
    assert not stab["ok"] and stab["stabs"][0]["first_frame"] == 0 and stab["stabs"][0]["max_depth_mm"] > 20.0
    assert "stab" in stab["errors"][0]

    cl, mk, body, cages = _stab_case([0.08, 0.0, 0.0], "with_body")  # pin rides 30 mm outside the cage
    assert dp.audit_cloth_pin_cage_clearance(cl, mk, [None], body, cages)["ok"]

    cl, mk, body, cages = _stab_case([0.2, 0.0, 0.0], "static")  # cage slides onto a fixed pin at frame 4
    stab = dp.audit_cloth_pin_cage_clearance(cl, mk, [None], body, cages)
    assert not stab["ok"] and stab["stabs"][0]["first_frame"] == 4
    assert dp.audit_cloth_pin_cage_clearance(cl, mk, [4], body, cages)["ok"]  # released before the stab
    assert not dp.audit_cloth_pin_cage_clearance(cl, mk, [5], body, cages)["ok"]
    sub = dp.audit_cloth_pin_cage_clearance(cl, mk, [4], body, cages, frame_indices=np.arange(8) * 0)  # all frame 0
    assert not sub["ok"]
    with expect_error(ValueError, "equal length"):
        dp.audit_cloth_pin_cage_clearance(cl, mk, [], body, cages)


def _write_bundle(root: Path, *, young=8000.0, cloth_pin_inside=False, pin_mode="audit", stitches=None, manifest=False,
                  solver_extra=None, soft_extra=None, crossing_sheet=False, soft_modes=None):
    T = 6
    cv, cf = uv_sphere(0.05, 10, 20)
    bv, bf = uv_sphere(0.07, 10, 20)
    sv, sf = uv_sphere(0.08, 10, 20)
    shift = np.array([0.003, 0.0, 0.0])
    body = np.stack([bv + shift * t for t in range(T)]).astype(np.float32)
    cloth = np.stack([sv + shift * t for t in range(T)]).astype(np.float32)
    pin = np.zeros(len(sv), bool)
    pin[sv[:, 2] > 0.07] = True
    if cloth_pin_inside:
        top = int(np.flatnonzero(pin)[0])
        cloth[:, top] = np.array([0.01, 0.0, 0.0]) + shift * np.arange(T)[:, None]
    config = {
        "schema_version": 1, "num_frames": T, "fps": 24.0,
        "solver": {"pin_mode": pin_mode, "draft_mode": False, "post_release_friction": None,
                   "post_release_frame": None, "cloth_contact_radius": 0.004, **(solver_extra or {})},
        "softs": [{"index": 0, "young_modulus": young, "density": 980.0, "gravity_scale": 1.0,
                   "pin_attachment_mode": (soft_modes or ["auto"])[0], **(soft_extra or {})}],
        "cloths": [{"index": 0, "pin_release_frame": None, "pin_stiffness": 0.0, "pin_axes": "XYZ"}],
        "cross_stitches": stitches or [],
    }
    arrays = {
        "body_frames": body, "body_faces": bf.astype(np.int32),
        "soft_0_cage_rest": cv.astype(np.float32), "soft_0_cage_faces": cf.astype(np.int32),
        "soft_0_pin_mask": cv[:, 2] < -0.04,
        "cloth_0_rest": sv.astype(np.float32), "cloth_0_faces": sf.astype(np.int32),
        "cloth_0_frames": cloth, "cloth_0_pin_mask": pin,
    }
    if crossing_sheet:  # a second garment: a flat sheet through the first one (rest-pose interpenetration)
        sheet_v = np.array([[-0.12, -0.12, 0.0], [0.12, -0.12, 0.0], [0.12, 0.12, 0.0], [-0.12, 0.12, 0.0]])
        sheet_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        config["cloths"].append({"index": 1, "pin_release_frame": None, "pin_stiffness": 0.0, "pin_axes": "XYZ"})
        arrays.update({"cloth_1_rest": sheet_v.astype(np.float32), "cloth_1_faces": sheet_f,
                       "cloth_1_frames": np.repeat(sheet_v[None], T, 0).astype(np.float32),
                       "cloth_1_pin_mask": np.zeros(4, bool)})
    job = root / "job.npz"
    np.savez(job, config_json=np.frombuffer(json.dumps(config).encode(), dtype=np.uint8), **arrays)
    if manifest:
        import hashlib

        data = job.read_bytes()
        (root / "manifest.json").write_text(json.dumps({"job_id": "t", "version": 1, "files": [
            {"name": "job.npz", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}]}))
    return body, bf


def test_audit_exported_job_bundle_pass_and_each_failure_mode():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        body, bf = _write_bundle(root, manifest=True)
        rep = dp.audit_exported_job_bundle(root)
        assert rep["passed"], rep["errors"]
        assert set(rep["metrics"]) >= {"gravity_sag", "pinned_base_stretch", "cloth_pin_cage_clearance",
                                       "tet_quality", "rest_overlap", "proxy_divergence"}
        assert rep["metrics"]["gravity_sag"][0]["sag_mm"] < 12.0
        # divergence gate engages when the render body + mask are provided
        mask = np.ones(body.shape[1], bool)
        far_body = body + np.array([0.0, 0.0, 0.05], np.float32)
        bad_div = dp.audit_exported_job_bundle(root, body_render_frames=far_body, non_soft_mask=mask)
        assert not bad_div["passed"] and any("divergence" in e for e in bad_div["errors"])
        assert dp.audit_exported_job_bundle(root, body_render_frames=body, non_soft_mask=mask)["passed"]
        # tampered payload is caught through the manifest
        (root / "job.npz").write_bytes((root / "job.npz").read_bytes() + b"x")
        assert any("manifest" in e for e in dp.audit_exported_job_bundle(root)["errors"])

    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), young=3000.0)
        rep = dp.audit_exported_job_bundle(tmp)
        assert rep["passed"] and any("gravity_scale" in w for w in rep["warnings"])

    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), cloth_pin_inside=True)
        rep = dp.audit_exported_job_bundle(tmp)
        assert not rep["passed"] and any("stab" in e for e in rep["errors"])

    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), pin_mode="bogus")
        assert any("pin_mode" in e for e in dp.audit_exported_job_bundle(tmp)["errors"])

    with tempfile.TemporaryDirectory() as tmp:
        stitch = [{"cloth_a": 0, "cloth_b": 0, "pairs": [[0, 1]], "break_frame": 3, "stiffness": 2400.0},
                  {"cloth_a": 0, "cloth_b": 1, "pairs": [[0, 1]], "break_frame": None, "stiffness": 1.0}]
        _write_bundle(Path(tmp), stitches=stitch)
        errs = dp.audit_exported_job_bundle(tmp)["errors"]
        assert sum("cross_stitches" in e for e in errs) == 2


def test_geometry_helpers_against_brute_force():
    v, f = uv_sphere(0.1, 10, 20)
    pts = np.array([[0, 0, 0], [0.05, 0, 0], [0.3, 0, 0], [0, 0, 0.1005]])
    inside = dp.winding_inside(pts, v, f)
    assert inside.tolist() == [True, True, False, False]
    d = dp.points_to_surface_distance(pts[[2, 3]], v, f)
    assert abs(d[0] - 0.2) < 2e-3 and d[1] < 1e-3
    rot, c_s, c_d = dp.kabsch(v[:30], (v[:30] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).T) + 1.0)
    assert np.allclose(np.linalg.det(rot), 1.0) and np.allclose(rot, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-9)


# ---------------------------------------------------------------------------
# FOOTPRINT_REMESH (pure weight-masking logic)
# ---------------------------------------------------------------------------


def _torso_front_wall():
    """Front wall of a torso (outward = -Y) with two bust domes and a sternum gap between them."""
    xs = np.arange(-0.14, 0.1401, 0.002)
    zs = np.arange(0.0, 0.3001, 0.002)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    dome = lambda cx: 0.03 * np.exp(-(((X - cx) / 0.035) ** 2 + ((Z - 0.15) / 0.04) ** 2))  # noqa: E731
    Y = -(0.1 + dome(-0.06) + dome(0.06))  # more negative = more protruding toward -Y
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    w = np.zeros_like(X)
    for cx in (-0.06, 0.06):
        w = np.maximum(w, np.clip(1.0 - np.hypot((X - cx) / 0.05, (Z - 0.15) / 0.06), 0.0, 1.0) * 1.4)
    return pts, np.clip(w, 0.0, 1.0).ravel(), X.ravel(), Z.ravel()


def test_footprint_blend_is_smoothstep_clamped_to_005_035():
    pc = _blender_module("proxy_collider")
    w = np.array([0.0, 0.05, 0.1, 0.2, 0.35, 0.8, 1.0])
    b = pc.footprint_blend(w)
    assert b[0] == 0.0 and b[1] == 0.0 and b[4] == 1.0 and b[6] == 1.0
    assert np.all(np.diff(b) >= 0) and 0.0 < b[2] < b[3] < 1.0
    assert abs(pc.footprint_blend(0.2) - 0.5) < 1e-12  # smoothstep midpoint
    assert "FOOTPRINT_REMESH" in pc.WALL_RECESS_MODES and "MONOTONIC_REMESH" in pc.WALL_RECESS_MODES
    assert "RADIAL_NORMAL" not in pc.WALL_RECESS_MODES


def test_footprint_weight_field_has_tight_skirt():
    pc = _blender_module("proxy_collider")
    xs = np.arange(-0.06, 0.0601, 0.002)
    ref = np.array([[x, 0.0, z] for x in xs for z in np.arange(0.0, 0.0401, 0.002)])
    refw = (np.abs(ref[:, 0]) <= 0.02).astype(float)
    q = np.array([[x, 0.0, 0.02] for x in (0.0, 0.019, 0.022, 0.0245, 0.0275, 0.032, 0.05)])
    w = pc.footprint_weight_field(q, ref, refw, sample_radius=0.002, skirt=0.0035)
    assert w[0] > 0.99 and w[1] > 0.5
    assert np.all(np.diff(w) <= 1e-9)  # monotone fall-off across the rim
    assert np.all(w[4:] == 0.0)  # >= 7.5 mm beyond the footprint edge: exactly zero
    assert pc.footprint_neighbor_weight(np.array([0.001, 0.0012]), np.array([1.0, 1.0]), 0.002, 0.0035) == 1.0
    assert pc.footprint_neighbor_weight(np.array([0.01]), np.array([1.0]), 0.002, 0.0035) == 0.0


def test_footprint_recess_leaves_non_soft_anatomy_untouched_and_flattens_domes():
    pc = _blender_module("proxy_collider")
    pts, w, X, Z = _torso_front_wall()
    fdir = np.array([0.0, -1.0, 0.0])
    target_fp = 0.1  # wall plane y = -0.1 along fdir (fp = dot(p, fdir) = -y)
    new, moved = pc.footprint_recess_points(pts, w, fdir, target_fp)
    disp = np.linalg.norm(new - pts, axis=1)
    assert disp[w <= 0.05].max() == 0.0  # strictly masked by w_vg
    assert not moved[(np.abs(X) < 0.01)].any()  # sternum gap between Bust_L/R
    assert not moved[(Z > 0.25)].any()  # collarbone region above the bust
    assert not moved[np.abs(X) > 0.12].any()  # lateral rims
    core = w >= 0.35
    fp_new = new @ fdir
    assert np.all(fp_new[core] <= target_fp + 1e-12)  # fully flattened behind every protruding dome
    assert moved.sum() > 100 and disp.max() <= 0.031  # monotonic: never pushes outward
    assert np.all(fp_new <= pts @ fdir + 1e-12)
    # axis-aligned pad box of the legacy mode (14-22 mm) would move sternum vertices; footprint does not
    legacy_box = (np.abs(X) < 0.06 + 0.014) & (Z > 0.15 - 0.06 - 0.022) & (Z < 0.15 + 0.06 + 0.014)
    assert (legacy_box & ~moved & (pts @ fdir > target_fp)).any()


def test_laplacian_feather_and_core_weight_lock():
    pc = _blender_module("proxy_collider")
    n = 12
    edges = np.array([[i, i + 1] for i in range(n - 1)])
    core = np.zeros(n, bool)
    core[:3] = True
    m = pc.laplacian_feather_mask(core, edges, 5)
    assert np.all(m[:3] == 1.0) and np.all(np.diff(m[2:]) <= 0) and m[3] > m[4] > 0.0 and np.all(m[8:] == 0.0)
    assert np.all(pc.laplacian_feather_mask(core, edges, 0) == core)
    w = np.zeros((n, 3))
    w[:, 0], w[:, 1] = 0.6, 0.4
    w[5] = 0.0
    locked = pc.lock_core_bone_weights(w, 1, m)
    assert np.allclose(locked[:3], [[0.0, 1.0, 0.0]] * 3)  # core: all weight on the dominant bone
    assert np.allclose(locked[m == 0.0], w[m == 0.0])  # outside the feather: untouched
    assert np.allclose(locked.sum(axis=1)[w.sum(axis=1) > 0], 1.0)  # total weight preserved
    assert locked[5, 1] == 0.0 or m[5] > 0  # zero-weight vertex stays consistent


# ---------------------------------------------------------------------------
# exporter: v0.6.0 config fields (read through getattr)
# ---------------------------------------------------------------------------


class _Grp:
    def __init__(self, group, weight):
        self.group, self.weight = group, weight


class _FakeVG:
    def __init__(self, index):
        self.index = index


class _FakeCloth:
    def __init__(self, name, groups, n):
        self.name = name
        self.type = "MESH"
        self.vertex_groups = {g: _FakeVG(i) for i, g in enumerate(groups)}
        self._weights = groups
        self.data = SimpleNamespace(vertices=[SimpleNamespace(groups=[]) for _ in range(n)])

    def assign(self, group, ids, w=1.0):
        gi = self.vertex_groups[group].index
        for i in ids:
            self.data.vertices[i].groups.append(_Grp(gi, w))


def test_exporter_v060_defaults_and_values_via_getattr():
    ex = _blender_module("exporter")
    s = SimpleNamespace(pin_mode="RIGID_KABSCH", draft_mode=True, post_release_friction=0.8, post_release_frame=25)
    f = ex.export_v060_solver_fields(s, frame_start=10)
    assert f == {"pin_mode": "rigid_kabsch", "draft_mode": True, "post_release_friction": 0.8, "post_release_frame": 15}
    d = ex.export_v060_solver_fields(SimpleNamespace(), 1)  # no v0.6.0 properties yet
    assert d == {"pin_mode": "off", "draft_mode": False, "post_release_friction": None, "post_release_frame": None}
    assert ex.export_v060_solver_fields(SimpleNamespace(post_release_frame=-1), 1)["post_release_frame"] is None
    assert ex.export_v060_solver_fields(SimpleNamespace(post_release_frame=5), 10)["post_release_frame"] == 0
    for mode in ("OFF", "audit", "Correct", "rigid_kabsch"):
        assert ex.normalize_pin_mode(mode) == mode.lower()
    with expect_error(ValueError, "pin_mode"):
        ex.normalize_pin_mode("magic")
    with expect_error(ValueError, "post_release_friction"):
        ex.export_v060_solver_fields(SimpleNamespace(post_release_friction=-1.0), 1)

    assert ex.export_v060_soft_fields(SimpleNamespace()) == {"gravity_scale": 1.0, "pin_attachment_mode": "auto"}
    assert ex.export_v060_soft_fields(SimpleNamespace(gravity_scale=0.25, pin_attachment_mode="Triangle")) == {
        "gravity_scale": 0.25, "pin_attachment_mode": "triangle"}
    with expect_error(ValueError, "gravity_scale"):
        ex.export_v060_soft_fields(SimpleNamespace(gravity_scale=float("nan")))
    assert ex.export_v060_cloth_fields(SimpleNamespace()) == {"pin_stiffness": 0.0, "pin_axes": "XYZ"}
    assert ex.export_v060_cloth_fields(SimpleNamespace(pin_stiffness=120.0, pin_axes="z")) == {
        "pin_stiffness": 120.0, "pin_axes": "Z"}
    for bad in ("XX", "W", "XYZW"):
        with expect_error(ValueError, "pin_axes"):
            ex.normalize_pin_axes(bad)
    # exported frames follow the 1-based Blender -> 0-based job convention
    assert ex.pin_release_frame_to_job(137 + 1, 1) == 137 and ex.pin_release_frame_to_job(-1, 1) is None


def test_exporter_cross_stitch_pairing_is_deterministic_and_strict():
    ex = _blender_module("exporter")
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring_a = np.stack([0.05 * np.cos(ang), np.zeros(8), 0.05 * np.sin(ang)], 1)
    ring_b = ring_a * 1.0 + np.array([0.0, 0.003, 0.0])
    perm = np.array([3, 0, 7, 1, 6, 2, 5, 4])  # cloth B stores the same ring in another vertex order
    rest_b = ring_b[perm]
    ids = np.arange(8)
    pairs = ex.match_cross_stitch_pairs(ring_a, rest_b, ids[::-1], ids)
    assert pairs == [[a, int(np.flatnonzero(perm == a)[0])] for a in range(8)]  # sorted by cloth-A id
    assert pairs == ex.match_cross_stitch_pairs(ring_a, rest_b, ids, ids[::-1])  # order independent
    with expect_error(ValueError, "same size"):
        ex.match_cross_stitch_pairs(ring_a, rest_b, ids[:4], ids)
    with expect_error(ValueError, "same size"):
        ex.match_cross_stitch_pairs(ring_a, rest_b, ids[:0], ids[:0])
    tie_a = np.array([[0.0, 0, 0], [10.0, 0, 0]])
    tie_b = np.array([[1.0, 0, 0], [-1.0, 0, 0]])  # a[0] is equidistant from both b vertices
    with expect_error(ValueError, "Ambiguous"):
        ex.match_cross_stitch_pairs(tie_a, tie_b, np.array([0, 1]), np.array([0, 1]))
    two = np.array([[0.0, 0, 0], [0.001, 0, 0]])
    with expect_error(ValueError, "one-to-one"):
        ex.match_cross_stitch_pairs(two, np.array([[0.0, 0, 0], [5.0, 0, 0]]), np.array([0, 1]), np.array([0, 1]))


def test_exporter_cross_stitch_config_end_to_end_with_fake_objects():
    ex = _blender_module("exporter")
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    a_rest = np.stack([0.05 * np.cos(ang), 0.0 * ang, 0.05 * np.sin(ang)], 1).astype(np.float32)
    b_rest = (a_rest[::-1] + np.array([0.0, 0.002, 0.0])).astype(np.float32)
    ca, cb = _FakeCloth("StockingA", ["hem"], 6), _FakeCloth("Garter", ["edge"], 6)
    ca.assign("hem", range(6))
    cb.assign("edge", range(6))
    items = [SimpleNamespace(obj=ca), SimpleNamespace(obj=cb)]
    stitch = SimpleNamespace(cloth_a_index=0, cloth_b_index=1, vgroup_a="hem", vgroup_b="edge",
                             break_frame=138, stiffness=2400.0)
    settings = SimpleNamespace(cross_stitch_items=[stitch])
    arrays = {"cloth_0_rest": a_rest, "cloth_1_rest": b_rest}
    out = ex.export_cross_stitches(settings, items, arrays, frame_start=1)
    assert len(out) == 1 and out[0]["cloth_a"] == 0 and out[0]["cloth_b"] == 1
    assert out[0]["break_frame"] == 137 and out[0]["stiffness"] == 2400.0
    assert out[0]["pairs"] == [[i, 5 - i] for i in range(6)]
    json.dumps(out)  # config_json serialisable
    assert ex.export_cross_stitches(SimpleNamespace(), items, arrays, 1) == []  # no cross_stitch_items yet
    for bad, msg in ((dict(cloth_b_index=0), "different cloths"), (dict(cloth_b_index=5), "out of range"),
                     (dict(vgroup_b="nope"), "does not exist"), (dict(stiffness=0.0), "stiffness")):
        s2 = SimpleNamespace(**{**vars(stitch), **bad})
        with expect_error(ValueError, msg):
            ex.export_cross_stitches(SimpleNamespace(cross_stitch_items=[s2]), items, arrays, 1)
    never = SimpleNamespace(**{**vars(stitch), "break_frame": -1})
    assert ex.export_cross_stitches(SimpleNamespace(cross_stitch_items=[never]), items, arrays, 1)[0]["break_frame"] is None


# ---------------------------------------------------------------------------
# Review fixes: footprint skirt, NumPy k-NN accuracy, midline, exact surface query, per-cage gate 3,
# cropped colliders, exact triangle intersections (pure NumPy; also run under Blender without SciPy)
# ---------------------------------------------------------------------------


def test_footprint_neighbor_weight_isolated_neighbor_decays_to_zero():
    pc = _blender_module("proxy_collider")
    d = np.array([0.00549, 0.006, 0.007, 0.008])  # nearest neighbour 0.01 mm inside the 5.5 mm cutoff
    w = np.array([1.0, 0.0, 0.0, 0.0])
    v = pc.footprint_neighbor_weight(d, w, 0.002, 0.0035)
    assert 0.0 <= v < 0.05, v  # used to self-cancel to exactly 1.0
    ds = np.linspace(0.0021, 0.0054, 12)
    vals = [pc.footprint_neighbor_weight(np.array([x]), np.array([1.0]), 0.002, 0.0035) for x in ds]
    assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))  # smooth monotone decay across the skirt
    assert vals[0] > 0.99 and vals[-1] < 0.01
    assert pc.footprint_neighbor_weight(np.array([0.0055]), np.array([1.0]), 0.002, 0.0035) == 0.0
    assert pc.footprint_neighbor_weight(np.array([]), np.array([]), 0.002, 0.0035) == 0.0


def test_numpy_knn_fallbacks_stay_exact_at_large_world_offsets():
    rng = np.random.default_rng(7)
    offset = np.array([1.0e6, -2.0e6, 5.0e5])
    ref = offset + rng.uniform(0.0, 0.05, size=(400, 3))
    query = offset + rng.uniform(0.0, 0.05, size=(60, 3))
    exact = np.linalg.norm(query[:, None] - ref[None], axis=2)  # direct differences: exact
    want_d = np.sort(exact, axis=1)[:, :3]
    want_i = np.argsort(exact, axis=1)[:, :3]
    with mock.patch.object(gt, "_cKDTree", None):
        idx, dist = gt._knn(query, ref, 3)
    assert np.array_equal(idx, want_i) and np.allclose(dist, want_d, atol=1e-9)
    with mock.patch.object(dp, "_cKDTree", None):
        idx2 = dp._knn_idx(query, ref, 3)
    assert np.array_equal(np.sort(idx2, axis=1), np.sort(want_i, axis=1))
    with mock.patch.object(dp, "_cKDTree", None):  # the surface query goes through the same fallback
        v, f = uv_sphere(0.05, 8, 16, center=tuple(offset))
        d = dp.points_to_surface_distance(np.array([offset + [0.0, 0.0, 0.06]]), v, f)
    assert abs(d[0] - 0.01) < 2e-3


def test_thin_follower_midline_defaults_to_body_centre():
    body_rest, g_rest, T = _thigh_setup(4)
    shift = np.array([5.0, 0.0, 0.0])  # a character modelled 5 m off the world origin
    body_rest, g_rest = body_rest + shift, g_rest + shift
    arm = np.repeat(body_rest[None], T, 0)
    soft = arm.copy()
    left_b = body_rest[:, 0] > 5.0
    soft[2:, left_b] += np.array([0.01, 0.0, 0.0])
    g_arm = np.repeat(g_rest[None], T, 0)
    out, info = gt.compute_thin_follower_frames(body_rest, arm, soft, g_rest, g_arm, k=8, side_split=True)
    left_g = g_rest[:, 0] > 5.0
    assert abs(info["midline_x"] - 5.0) < 1e-9 and info["n_left"] == left_g.sum() == info["n_right"]
    d = out[3] - g_arm[3]
    assert np.allclose(d[left_g], [0.01, 0, 0], atol=1e-6) and np.abs(d[~left_g]).max() < 1e-6
    legacy, info0 = gt.compute_thin_follower_frames(body_rest, arm, soft, g_rest, g_arm, side_split=True, midline_x=0.0)
    assert info0["n_right"] == 0 and np.abs((legacy[3] - g_arm[3])[~left_g]).max() > 1e-4  # old default leaked
    assert inspect.signature(gt.compute_thin_follower_frames).parameters["midline_x"].default is None
    assert inspect.signature(gt.apply_ribbon_groove).parameters["midline_x"].default is None


def test_gravity_sag_suggestion_is_not_forced_below_safe_scale():
    sag = dp.estimate_gravity_sag_mm(0.12, 4000.0, 950.0)
    warn_mm = sag / 1.25  # safe gravity_scale is exactly 0.8
    _s, msg = dp.gravity_sag_warning("Bust", 0.12, 4000.0, 950.0, warn_mm=warn_mm)
    assert msg and "gravity_scale <= 0.80" in msg and "0.30" not in msg
    _s, msg2 = dp.gravity_sag_warning("Bust", 0.12, 4000.0, 950.0, gravity_scale=0.5, warn_mm=sag * 0.5 / 1.25)
    assert "gravity_scale <= 0.40" in msg2


def _large_triangle_scene(n_small=20):
    verts = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]
    faces = [[0, 1, 2]]
    rng = np.random.default_rng(5)
    for i in range(n_small):  # tiny triangles 20 mm above the query point; their centroids are far nearer
        c = np.array([0.001 * (i - n_small / 2), 0.001 * (i % 5), 0.02])
        base = len(verts)
        verts += [(c + [-0.0005, 0, 0]).tolist(), (c + [0.0005, 0, 0]).tolist(), (c + [0, 0.0005, 0]).tolist()]
        faces.append([base, base + 1, base + 2])
    del rng
    return np.array(verts), np.array(faces)


def test_nearest_surface_query_is_exact_for_a_large_triangle_among_small_ones():
    v, f = _large_triangle_scene()
    p = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.3, -0.2, -0.1]])
    for patch in (dp._cKDTree, None):  # SciPy KD-tree path and the dense NumPy path
        with mock.patch.object(dp, "_cKDTree", patch):
            d, tri = dp.nearest_triangles(p, v, f)
            assert d[0] <= 1e-12 and tri[0] == 0, (patch, d)  # inside the big triangle: 0, not 20 mm
            assert abs(d[1] - 0.48) < 1e-9 and abs(d[2] - 0.1) < 1e-9 and tri[2] == 0
            old_style = dp.points_to_surface_distance(p[:1], v, f, k=16)
            assert old_style[0] <= 1e-12
    rng = np.random.default_rng(11)  # brute-force agreement on a random soup
    sv = rng.uniform(-1, 1, size=(60, 3))
    sf = rng.integers(0, 60, size=(80, 3))
    sf = sf[(sf[:, 0] != sf[:, 1]) & (sf[:, 1] != sf[:, 2]) & (sf[:, 0] != sf[:, 2])]
    q = rng.uniform(-1.2, 1.2, size=(50, 3))
    ref = np.min([dp.point_triangle_distance(q, np.tile(sv[t[0]], (50, 1)), np.tile(sv[t[1]], (50, 1)),
                                             np.tile(sv[t[2]], (50, 1))) for t in sf], axis=0)
    for patch in (dp._cKDTree, None):
        with mock.patch.object(dp, "_cKDTree", patch):
            assert np.allclose(dp.points_to_surface_distance(q, sv, sf), ref, atol=1e-12)


def test_pinned_base_flip_ignores_rigid_rotation_but_catches_inversion():
    frames, tris = _patch_frames()
    ang = np.deg2rad(120.0)
    rot = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
    turned = frames.copy()
    for t in range(1, len(turned)):  # the whole torso patch swings 120 deg about X and translates
        turned[t] = frames[t] @ rot.T + np.array([0.0, 0.3 * t, -0.2])
    rep = dp.audit_pinned_base_stretch(turned, [tris], pin_mode="audit")
    assert rep["cages"][0]["flipped_faces"] == 0 and rep["ok"], rep
    assert abs(rep["max_stretch_ratio"] - 1.0) < 1e-6
    tri1 = np.array([[0, 1, 4]])  # a single 120-degree rotated triangle
    one = dp.audit_pinned_base_stretch(turned, [tri1], pin_mode="audit")
    assert one["cages"][0]["flipped_faces"] == 0 and one["ok"]
    bad = turned.copy()
    bad[3, 4] = bad[3, 4] + (bad[3, 1] - bad[3, 4]) * 3.0  # centre vertex pulled through the patch boundary
    flipped = dp.audit_pinned_base_stretch(bad, [tris], pin_mode="audit")
    assert not flipped["ok"] and flipped["cages"][0]["flipped_faces"] > 0 and flipped["cages"][0]["first_flip_frame"] == 3


def test_pinned_base_severity_is_resolved_per_cage_attachment_mode():
    assert dp._INFORMATIONAL_PIN_MODES == ("rigid_kabsch",)
    frames, tris = _patch_frames()
    bad = frames.copy()
    bad[2] *= 3.2
    off = dp.audit_pinned_base_stretch(bad, [tris], pin_mode="off")  # "off" = triangle pinning: real errors
    assert not off["ok"] and off["errors"] and not off["informational"]
    # explicit cage "triangle" overrides a global rigid_kabsch; "auto" follows it
    mixed = dp.audit_pinned_base_stretch(bad, {"A": tris, "B": tris}, pin_mode="rigid_kabsch",
                                         cage_modes={"A": "triangle", "B": "auto"})
    assert not mixed["ok"] and len(mixed["errors"]) == 1 and "cage A" in mixed["errors"][0]
    assert [c["attachment_mode"] for c in mixed["cages"]] == ["triangle", "rigid_kabsch"]
    assert mixed["cages"][1]["informational"] and any("cage B" in w for w in mixed["warnings"])
    # a cage that opts into rigid_kabsch is informational even when the global mode is audit
    rigid = dp.audit_pinned_base_stretch(bad, [tris, tris], pin_mode="audit", cage_modes=["rigid_kabsch", "auto"])
    assert not rigid["ok"] and len(rigid["errors"]) == 1 and "cage 1" in rigid["errors"][0]
    assert dp.resolve_attachment_mode("auto", "correct") == "triangle"
    assert dp.resolve_attachment_mode("rigid_kabsch", "off") == "rigid_kabsch"
    with expect_error(ValueError, "pin_attachment_mode"):
        dp.resolve_attachment_mode("sideways", "off")
    with expect_error(ValueError, "one entry per cage"):
        dp.audit_pinned_base_stretch(bad, [tris], cage_modes=["auto", "auto"])


def _closed_cylinder(radius, z0, z1, n_ang=48, n_z=25):
    zs = np.linspace(z0, z1, n_z)
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    verts = [[radius * np.cos(a), radius * np.sin(a), z] for z in zs for a in ang]
    faces = []
    for i in range(n_z - 1):
        for j in range(n_ang):
            a, b = i * n_ang + j, i * n_ang + (j + 1) % n_ang
            faces += [[a, b, b + n_ang], [a, b + n_ang, a + n_ang]]
    lo, hi = len(verts), len(verts) + 1
    verts += [[0, 0, z0], [0, 0, z1]]
    for j in range(n_ang):
        j2 = (j + 1) % n_ang
        faces.append([lo, j2, j])
        top = (n_z - 1) * n_ang
        faces.append([hi, top + j, top + j2])
    return np.array(verts, float), np.array(faces, np.int32)


def test_cropped_collider_scope_excludes_cropped_anatomy_but_keeps_sternum_spillover():
    pv, pf = _closed_cylinder(0.15, 0.9, 1.5)  # TORSO_AND_ARMS proxy
    body = np.concatenate([_cyl(0.0, 0.15, np.linspace(0.0, 1.8, 73), 48)])  # head + torso + legs
    w_soft = np.zeros(len(body))
    T = 3
    body_f, proxy_f = np.repeat(body[None], T, 0), np.repeat(pv[None], T, 0)
    full = dp.resolve_non_soft_audit_mask(body, w_soft, proxy_rest=pv, collider_scope="FULL_BODY")
    assert full.all()
    assert dp.audit_proxy_body_divergence(body_f, proxy_f, pf, full)["level"] == "error"  # old behaviour
    covered = (body[:, 2] >= 0.9) & (body[:, 2] <= 1.5)
    for kwargs in ({"covered_mask": covered}, {"proxy_rest": pv}):  # recorded coverage / AABB fallback
        mask = dp.resolve_non_soft_audit_mask(body, w_soft, collider_scope="TORSO_AND_ARMS", **kwargs)
        assert 0 < mask.sum() < len(body) and not mask[body[:, 2] > 1.6].any() and not mask[body[:, 2] < 0.8].any()
        assert mask[(body[:, 2] > 0.95) & (body[:, 2] < 1.45)].all()  # collarbone/thigh-rim span stays audited
        ok = dp.audit_proxy_body_divergence(body_f, proxy_f, pf, mask)
        assert ok["ok"] and ok["level"] == "ok", ok["message"]
        # 22 mm MONOTONIC_REMESH-style spill-over on the sternum INSIDE the torso must still fail
        dent = pv.copy()
        front = (np.abs(dent[:, 0]) < 0.06) & (dent[:, 1] < 0) & (dent[:, 2] > 1.15) & (dent[:, 2] < 1.35)
        dent[front, 1] += 0.022
        bad = dp.audit_proxy_body_divergence(body_f, np.repeat(dent[None], T, 0), pf, mask)
        assert not bad["ok"] and bad["level"] == "error" and bad["max_mm"] > 15.0
    assert dp.decode_coverage_mask(dp.encode_coverage_mask(covered), len(covered)).tolist() == covered.tolist()
    assert dp.decode_coverage_mask("###", 5) is None and dp.decode_coverage_mask(None, 5) is None
    with expect_error(ValueError, "covered_mask"):
        dp.resolve_non_soft_audit_mask(body, w_soft, covered_mask=np.ones(3, bool))


def test_exact_triangle_intersections_find_crossings_coplanar_and_respect_exclusions():
    a = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    b_cross = [[0.2, 0.2, -0.5], [0.2, 0.2, 0.5], [0.8, 0.2, 0.0]]
    verts = np.array(a + b_cross, float)
    faces_a, faces_b = np.array([[0, 1, 2]]), np.array([[3, 4, 5]])
    assert dp.find_triangle_intersections(verts, faces_a, faces_b).tolist() == [[0, 0]]
    lifted = verts.copy()
    lifted[3:, 2] += 2.0
    assert len(dp.find_triangle_intersections(lifted, faces_a, faces_b)) == 0
    touch = verts.copy()
    touch[3:] = [[0.2, 0.2, 0.0], [0.2, 0.2, 0.5], [0.8, 0.2, 0.5]]  # only a corner touches the plane
    assert len(dp.find_triangle_intersections(touch, faces_a, faces_b)) == 0
    coplanar = verts.copy()
    coplanar[3:] = [[0.1, 0.1, 0.0], [0.9, 0.1, 0.0], [0.1, 0.9, 0.0]]
    assert len(dp.find_triangle_intersections(coplanar, faces_a, faces_b)) == 1
    apart = verts.copy()
    apart[3:] = [[2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [2.0, 3.0, 0.0]]
    assert len(dp.find_triangle_intersections(apart, faces_a, faces_b)) == 0
    shared = np.array([[0, 1, 2], [2, 4, 5]])  # triangles sharing a vertex are excluded, like the solver
    assert len(dp.find_triangle_intersections(verts, shared)) == 0
    assert len(dp.find_triangle_intersections(verts, np.array([[0, 1, 2], [3, 4, 5]]))) == 1  # self-test, once
    sewn = np.array([[0, 3]])  # vertex 0 of A is stitched to vertex 0 of B
    assert len(dp.find_triangle_intersections(verts, faces_a, faces_b, sewn_pairs=sewn)) == 1  # not coincident

    rep = dp.audit_rest_intersections([verts[:3], verts[3:]], [np.array([[0, 1, 2]]), np.array([[0, 1, 2]])])
    assert not rep["ok"] and rep["cloth_cloth"] == 1 and "intersect" in rep["errors"][0]
    ok = dp.audit_rest_intersections([verts[:3], lifted[3:]], [np.array([[0, 1, 2]]), np.array([[0, 1, 2]])])
    assert ok["ok"] and ok["cloth_cloth"] == 0
    stitched = dp.audit_rest_intersections([verts[:3], verts[3:]], [np.array([[0, 1, 2]])] * 2,
                                           sewn_pairs=[(0, 1, [[0, 0]])])
    assert not stitched["ok"] and stitched["cloth_cloth"] == 1
    cage = (verts[3:], np.array([[0, 1, 2]]))
    hit = dp.audit_rest_intersections([verts[:3]], [np.array([[0, 1, 2]])], [cage])
    assert not hit["ok"] and hit["cloth_cage"] == 1 and "soft cage 0" in hit["errors"][0]
    hit2 = dp.audit_rest_intersections([verts[:3]], [np.array([[0, 1, 2]])], [], proxy=cage)
    assert not hit2["ok"] and hit2["cloth_proxy"] == 1 and "proxy" in hit2["errors"][0]

    rng = np.random.default_rng(2)  # agrees with the solver's own pre-DAT counter on random triangle soup
    sv = rng.uniform(0.0, 1.0, size=(90, 3))
    sf = np.arange(90).reshape(30, 3)
    mine = len(dp.find_triangle_intersections(sv, sf))
    assert mine > 0
    try:
        from nedo_hybrid.hybrid_solver import count_domain_intersections

        _ct, solver_cc = count_domain_intersections(sv, sf, np.zeros((0, 3), dtype=np.int64))
    except Exception:  # torch / nedo_hybrid unavailable (e.g. inside Blender)
        solver_cc = None
    if solver_cc is not None:
        assert mine == solver_cc, (mine, solver_cc)


def test_audit_bundle_reads_solver_gravity_and_validates_gravity_scale_and_release_frame():
    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), young=3000.0)
        assert any("gravity_scale" in w for w in dp.audit_exported_job_bundle(tmp)["warnings"])  # 9.81 default
    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), young=3000.0, solver_extra={"gravity": 1.0})  # moon-like gravity: no sag
        rep = dp.audit_exported_job_bundle(tmp)
        assert rep["passed"] and not any("gravity_scale" in w for w in rep["warnings"])
        assert rep["metrics"]["gravity_sag"][0]["sag_mm"] < 12.0
    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), soft_extra={"gravity_scale": 1.5})
        rep = dp.audit_exported_job_bundle(tmp)
        assert not rep["passed"] and any("gravity_scale" in e and "[0, 1]" in e for e in rep["errors"])
    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), solver_extra={"post_release_frame": 6})  # == num_frames: warning, not error
        rep = dp.audit_exported_job_bundle(tmp)
        assert rep["passed"] and any("post_release_frame" in w for w in rep["warnings"])
    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), solver_extra={"post_release_frame": -2})
        assert any("post_release_frame" in e for e in dp.audit_exported_job_bundle(tmp)["errors"])
    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), soft_modes=["sideways"])
        assert any("pin_attachment_mode" in e for e in dp.audit_exported_job_bundle(tmp)["errors"])


def test_audit_bundle_rest_intersections_and_per_cage_pin_severity():
    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp))
        rep = dp.audit_exported_job_bundle(tmp)
        assert rep["passed"] and rep["metrics"]["rest_intersections"]["cloth_cloth"] == 0
    with tempfile.TemporaryDirectory() as tmp:
        _write_bundle(Path(tmp), crossing_sheet=True)
        rep = dp.audit_exported_job_bundle(tmp)
        inter = rep["metrics"]["rest_intersections"]
        assert not rep["passed"] and inter["cloth_cloth"] > 0 and any("intersect" in e for e in rep["errors"])
    with tempfile.TemporaryDirectory() as tmp:  # explicit cage "triangle" under a global rigid_kabsch stays strict
        _write_bundle(Path(tmp), pin_mode="rigid_kabsch", soft_modes=["triangle"])
        cages = dp.audit_exported_job_bundle(tmp)["metrics"]["pinned_base_stretch"]["cages"]
        assert cages[0]["attachment_mode"] == "triangle" and not cages[0]["informational"]


# ---------------------------------------------------------------------------
# Blender-gated tests (run by `blender --background --python tests/test_v060_blender_pipeline.py`)
# ---------------------------------------------------------------------------


def _need_bpy():
    if not HAS_BPY:
        skip("requires Blender (bpy)")


def _bl_clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _bl_ellipsoid(name, rx, ry, rz, u=64, v=48):
    import bmesh

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0)
    for vert in bm.verts:
        vert.co.x *= rx
        vert.co.y *= ry
        vert.co.z *= rz
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _bl_world_coords(obj):
    mw = np.array(obj.matrix_world, dtype=np.float64)
    buf = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", buf)
    return buf.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]


def test_blender_footprint_remesh_masks_by_weight_field():
    _need_bpy()
    from mathutils import Vector

    pc = _blender_module("proxy_collider")
    _bl_clear()
    scene = bpy.context.scene
    body = _bl_ellipsoid("Body", 0.20, 0.12, 0.35, u=96, v=64)
    mesh = body.data
    # Two front domes (towards -Y) with a sternum gap; everything else must stay put.
    xs, ys, zs = (np.array([v.co[i] for v in mesh.vertices]) for i in range(3))
    w = np.zeros(len(xs))
    for cx in (-0.075, 0.075):
        r = np.hypot((xs - cx) / 0.06, (zs - 0.10) / 0.07)
        bump = 0.03 * np.exp(-(r**2)) * (ys < 0)
        for i, v in enumerate(mesh.vertices):
            v.co.y -= bump[i]
        w = np.maximum(w, np.clip(1.0 - r, 0.0, 1.0) * (ys < -0.02))
    vg = body.vertex_groups.new(name="Bust")
    for i in np.flatnonzero(w > 0.0):
        vg.add([int(i)], float(w[i]), "REPLACE")
    mesh.update()
    scene.frame_set(1)
    ctx = bpy.context
    kwargs = dict(voxel_size=0.004, recess_vgroup="Bust", recess_depth=0.02, rest_frame=1,
                  outward_dir=Vector((0.0, -1.0, 0.0)), prefer_armature_bind=False)
    base = pc.create_watertight_proxy(ctx, body, **{**kwargs, "recess_vgroup": "", "recess_depth": 0.0})
    base_co = _bl_world_coords(base)
    base.name = "BaseProxy"
    foot = pc.create_watertight_proxy(ctx, body, recess_mode="FOOTPRINT_REMESH", **kwargs)
    assert foot["nedo_recess_mode"] == "FOOTPRINT_REMESH"
    assert json.loads(foot["nedo_recess_regions_json"])  # wall metadata recorded for the cage builder
    foot.name = "FootprintProxy"
    mono = pc.create_watertight_proxy(ctx, body, recess_mode="MONOTONIC_REMESH", **kwargs)

    def to_surface_dist(proxy, pts):
        import bmesh as _bm
        from mathutils.bvhtree import BVHTree

        bm = _bm.new()
        bm.from_mesh(proxy.data)
        bm.transform(proxy.matrix_world)
        tree = BVHTree.FromBMesh(bm)
        out = np.array([tree.find_nearest(Vector(p.tolist()))[3] for p in pts])
        bm.free()
        return out

    body_pts = _bl_world_coords(body)
    sternum = (np.abs(body_pts[:, 0]) < 0.015) & (body_pts[:, 1] < -0.02) & (w == 0.0)
    rim = (np.abs(body_pts[:, 0]) > 0.17) & (w == 0.0)
    sel = (w == 0.0) & (body_pts[:, 1] < 0.0)  # front-facing non-soft body vertices
    d_foot = to_surface_dist(foot, body_pts[sel])
    d_mono = to_surface_dist(mono, body_pts[sel])
    d_base = to_surface_dist(base, body_pts[sel])
    assert np.isfinite(d_foot).all()
    print(
        "      footprint recess non-soft divergence [mm]: footprint max/p99 "
        f"{d_foot.max() * 1e3:.2f}/{np.percentile(d_foot, 99) * 1e3:.2f}, monotonic "
        f"{d_mono.max() * 1e3:.2f}/{np.percentile(d_mono, 99) * 1e3:.2f}, un-recessed baseline {d_base.max() * 1e3:.2f}"
    )
    # Footprint recess stays within the remesh noise floor of the un-recessed proxy outside the soft region
    assert d_foot.max() < 0.0015, d_foot.max()  # spec: non-soft Proxy-vs-Body divergence < 1.5 mm
    assert d_foot.max() < d_mono.max()  # the legacy pad-box recess dents non-soft anatomy far more
    assert np.percentile(d_foot, 99) <= np.percentile(d_mono, 99) + 1e-4
    assert to_surface_dist(foot, body_pts[sternum]).max() < to_surface_dist(base, body_pts[sternum]).max() + 0.0015
    assert to_surface_dist(foot, body_pts[rim]).max() < 0.0015 + to_surface_dist(base, body_pts[rim]).max()
    # ...while the domes really are flattened behind the soft surface
    dome = w > 0.6
    assert to_surface_dist(foot, body_pts[dome]).mean() > 0.008


def test_blender_sync_rigid_cores_to_body_and_proxy():
    _need_bpy()
    from mathutils import Vector

    pc = _blender_module("proxy_collider")
    _bl_clear()
    arm_data = bpy.data.armatures.new("Rig")
    arm = bpy.data.objects.new("Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (z0, z1) in (("Spine", (-0.35, 0.0)), ("Chest", (0.0, 0.35))):
        b = arm_data.edit_bones.new(name)
        b.head, b.tail = (0, 0, z0), (0, 0, z1)
    bpy.ops.object.mode_set(mode="OBJECT")

    body = _bl_ellipsoid("Body", 0.2, 0.12, 0.35, u=48, v=32)
    proxy = _bl_ellipsoid("Proxy", 0.2, 0.12, 0.35, u=24, v=16)
    cage = _bl_ellipsoid("Cage", 0.06, 0.05, 0.06, u=16, v=12)
    cage.location = (0.0, -0.1, 0.12)
    for obj in (body, proxy):
        for n in ("Spine", "Chest"):
            obj.vertex_groups.new(name=n)
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        for i, v in enumerate(obj.data.vertices):
            t = float(np.clip((v.co.z + 0.1) / 0.3, 0.0, 1.0))  # smooth Spine->Chest blend over z in [-0.1, 0.2]
            obj.vertex_groups["Spine"].add([i], 1.0 - t, "REPLACE")
            obj.vertex_groups["Chest"].add([i], t, "REPLACE")
    soft = body.vertex_groups.new(name="SoftZone")
    for i, v in enumerate(body.data.vertices):
        if v.co.y < -0.05 and abs(v.co.x) < 0.07 and abs(v.co.z - 0.12) < 0.06:
            soft.add([i], 1.0, "REPLACE")
    bpy.context.view_layer.update()

    def weights(obj, i):
        return {obj.vertex_groups[g.group].name: g.weight for g in obj.data.vertices[i].groups}

    before_far = [weights(body, 0), weights(proxy, 0)]
    item = SimpleNamespace(cage_obj=cage, target_body_obj=body, target_vgroup="SoftZone")
    report = pc.sync_rigid_cores_to_body_and_proxy(body, proxy, [item], margin_m=0.018, smooth_iters=5)
    assert len(report["items"]) == 1 and not report["skipped"]
    entry = report["items"][0]
    assert entry["dominant_bone"] == "Chest" and entry["body_core_verts"] > 5 and entry["proxy_core_verts"] > 5
    assert entry["body_feather_verts"] > 0 and entry["proxy_feather_verts"] > 0
    for obj in (body, proxy):
        co = _bl_world_coords(obj)
        near_cage = np.linalg.norm(co - np.array([0.0, -0.1, 0.12]), axis=1) < 0.04
        assert near_cage.any()
        for i in np.flatnonzero(near_cage)[:20]:
            w = weights(obj, int(i))
            assert abs(w.get("Chest", 0.0) - 1.0) < 1e-4 and w.get("Spine", 0.0) < 1e-4, (obj.name, w)
    assert weights(body, 0) == before_far[0] and weights(proxy, 0) == before_far[1]  # far vertices untouched
    skipped = pc.sync_rigid_cores_to_body_and_proxy(
        body, proxy, [SimpleNamespace(cage_obj=cage, target_body_obj=body, target_vgroup="missing")])
    assert skipped["skipped"] and not skipped["items"]


def _bl_rig(translate_m=0.0, animate=False):
    """Two-bone armature (Spine/Chest, +Z) whose bones are translated by ``translate_m`` along world X."""
    arm_data = bpy.data.armatures.new("Rig")
    arm = bpy.data.objects.new("Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (z0, z1) in (("Spine", (-0.35, 0.0)), ("Chest", (0.0, 0.35))):
        b = arm_data.edit_bones.new(name)
        b.head, b.tail = (0, 0, z0), (0, 0, z1)
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        if animate:  # translate_m at frame 1 (the audit frame), 2 m further at frame 10 (where the timeline is parked)
            for fr, x in ((1, translate_m), (10, translate_m + 2.0)):
                pb.location = (x, 0.0, 0.0)
                pb.keyframe_insert("location", frame=fr)
        else:
            pb.location = (translate_m, 0.0, 0.0)
    bpy.context.view_layer.update()
    return arm


def _bl_skinned(name, arm, rx, ry, rz, u, v):
    obj = _bl_ellipsoid(name, rx, ry, rz, u=u, v=v)
    for n in ("Spine", "Chest"):
        obj.vertex_groups.new(name=n)
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    for i, vert in enumerate(obj.data.vertices):
        t = float(np.clip((vert.co.z + 0.1) / 0.3, 0.0, 1.0))  # smooth Spine->Chest blend over z in [-0.1, 0.2]
        obj.vertex_groups["Spine"].add([i], 1.0 - t, "REPLACE")
        obj.vertex_groups["Chest"].add([i], t, "REPLACE")
    return obj


def _bl_sync_scene(translate_m=0.0, *, animate=False, body_subsurf=None, second_cage=False, cage_z=0.12):
    """Body + proxy + cage(s) on a (translated) rig; returns ``(body, proxy, items, arm)``."""
    _bl_clear()
    arm = _bl_rig(translate_m, animate)
    body = _bl_skinned("Body", arm, 0.2, 0.12, 0.35, 48, 32)
    proxy = _bl_skinned("Proxy", arm, 0.2, 0.12, 0.35, 36, 24)
    if body_subsurf == "post":
        body.modifiers.new("Subsurf", "SUBSURF").levels = 1
    elif body_subsurf == "pre":  # before the armature: NOT removable by disable_export_modifiers
        body.modifiers.new("PreSubsurf", "SUBSURF").levels = 1
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.modifier_move_to_index(modifier="PreSubsurf", index=0)
    soft_a = body.vertex_groups.new(name="SoftA")
    soft_b = body.vertex_groups.new(name="SoftB")
    for i, vert in enumerate(body.data.vertices):
        if vert.co.y < -0.05 and abs(vert.co.x) < 0.07:
            if abs(vert.co.z - 0.12) < 0.06:
                soft_a.add([i], 1.0, "REPLACE")
            elif abs(vert.co.z + 0.12) < 0.06:
                soft_b.add([i], 1.0, "REPLACE")
    items = []
    for label, vg, cz in (("CageA", "SoftA", cage_z), ("CageB", "SoftB", -0.02)):
        if label == "CageB" and not second_cage:
            continue
        cage = _bl_ellipsoid(label, 0.06, 0.06, 0.06, u=16, v=12)
        cage.location = (0.0, -0.1, cz)
        cage.vertex_groups.new(name="Chest").add(list(range(len(cage.data.vertices))), 1.0, "REPLACE")
        cmod = cage.modifiers.new("NeDO_CageArmature", "ARMATURE")
        cmod.object = arm
        items.append(SimpleNamespace(cage_obj=cage, target_body_obj=body, target_vgroup=vg))
    bpy.context.view_layer.update()
    return body, proxy, items, arm


def _bl_bone_weights(obj, i):
    return {obj.vertex_groups[g.group].name: g.weight for g in obj.data.vertices[i].groups}


def test_blender_sync_cores_use_posed_evaluation_not_raw_cage_vertices():
    _need_bpy()
    pc = _blender_module("proxy_collider")
    body, proxy, items, _arm = _bl_sync_scene(0.0)
    base = pc.sync_rigid_cores_to_body_and_proxy(body, proxy, items)
    n_body, n_proxy = base["items"][0]["body_core_verts"], base["items"][0]["proxy_core_verts"]
    assert n_body > 5 and n_proxy > 5 and base["modified_vertex_groups"]
    # the whole rig is translated by 1 m: every object (cage included) is evaluated in the posed space
    body, proxy, items, _arm = _bl_sync_scene(1.0)
    raw = _bl_world_coords(body)  # raw (unposed) coordinates, for reference
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    buf = np.empty(len(ev.vertices) * 3, dtype=np.float32)
    ev.vertices.foreach_get("co", buf)
    assert abs((buf.reshape(-1, 3)[:, 0] - raw[:, 0]).mean() - 1.0) < 1e-3  # the bones really moved the skin 1 m
    posed = pc.sync_rigid_cores_to_body_and_proxy(body, proxy, items)
    e = posed["items"][0]
    assert (e["body_core_verts"], e["proxy_core_verts"]) == (n_body, n_proxy), (e, base["items"][0])
    assert e["dominant_bone"] == "Chest"
    assert all(m.show_viewport for m in body.modifiers)  # modifier flags restored


def test_blender_sync_cores_disable_post_armature_subsurf_and_reject_topology_mismatch():
    _need_bpy()
    pc = _blender_module("proxy_collider")
    body0, proxy0, items0, _ = _bl_sync_scene(1.0)
    ref = pc.sync_rigid_cores_to_body_and_proxy(body0, proxy0, items0)["items"][0]
    body, proxy, items, _ = _bl_sync_scene(1.0, body_subsurf="post")
    rep = pc.sync_rigid_cores_to_body_and_proxy(body, proxy, items)["items"][0]
    assert (rep["body_core_verts"], rep["proxy_core_verts"]) == (ref["body_core_verts"], ref["proxy_core_verts"])
    sub = body.modifiers["Subsurf"]
    assert sub.show_viewport and sub.show_render  # restored in `finally`
    # a topology change BEFORE the armature cannot be muted: explicit error, weights untouched
    body, proxy, items, _ = _bl_sync_scene(0.0, body_subsurf="pre")
    before = [_bl_bone_weights(body, i) for i in (0, 5, 40)]
    with expect_error(RuntimeError, "Vertex count mismatch on body"):
        pc.sync_rigid_cores_to_body_and_proxy(body, proxy, items)
    assert [_bl_bone_weights(body, i) for i in (0, 5, 40)] == before


def test_blender_sync_cores_evaluate_at_frame_start_and_restore_frame_and_subframe():
    _need_bpy()
    pc = _blender_module("proxy_collider")
    body0, proxy0, items0, _ = _bl_sync_scene(1.0)
    ref = pc.sync_rigid_cores_to_body_and_proxy(body0, proxy0, items0)["items"][0]
    body, proxy, items, _ = _bl_sync_scene(1.0, animate=True)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 20
    scene.frame_set(10, subframe=0.5)  # parked where the rig is 2 m further away
    rep = pc.sync_rigid_cores_to_body_and_proxy(body, proxy, items)["items"][0]
    assert rep["frame"] == 1 and (rep["body_core_verts"], rep["proxy_core_verts"]) == (
        ref["body_core_verts"], ref["proxy_core_verts"])
    assert scene.frame_current == 10 and abs(scene.frame_subframe - 0.5) < 1e-6


def test_blender_sync_cores_reject_empty_core_without_touching_weights():
    _need_bpy()
    pc = _blender_module("proxy_collider")
    body, proxy, items, _ = _bl_sync_scene(0.0, cage_z=6.0)  # cage nowhere near the body
    before = [(_bl_bone_weights(body, i), _bl_bone_weights(proxy, i)) for i in (0, 7, 40)]
    with expect_error(RuntimeError, "matched 0 core vertices"):
        pc.sync_rigid_cores_to_body_and_proxy(body, proxy, items)
    assert [(_bl_bone_weights(body, i), _bl_bone_weights(proxy, i)) for i in (0, 7, 40)] == before


def test_blender_sync_cores_multi_cage_feathering_never_blurs_another_cages_core():
    _need_bpy()
    pc = _blender_module("proxy_collider")
    body, proxy, items, _ = _bl_sync_scene(0.0, second_cage=True)
    rep = pc.sync_rigid_cores_to_body_and_proxy(body, proxy, items, margin_m=0.018, smooth_iters=5)
    assert [e["dominant_bone"] for e in rep["items"]] == ["Chest", "Spine"]  # two different dominant bones
    assert sorted(rep["modified_vertex_groups"]) == ["Chest", "Spine"]
    assert all(e["body_core_verts"] > 5 and e["proxy_core_verts"] > 5 for e in rep["items"])
    cage_a, cage_b = items[0].cage_obj, items[1].cage_obj
    for obj in (body, proxy):
        co = _bl_world_coords(obj)
        for cage, bone, other in ((cage_a, "Chest", "Spine"), (cage_b, "Spine", "Chest")):
            centre = np.array(cage.location)
            inside = np.flatnonzero(np.linalg.norm(co - centre, axis=1) < 0.05)  # strictly inside the cage
            assert len(inside) > 2, (obj.name, cage.name)
            for i in inside:
                w = _bl_bone_weights(obj, int(i))
                assert abs(w.get(bone, 0.0) - 1.0) < 1e-6 and w.get(other, 0.0) < 1e-6, (obj.name, cage.name, w)
    assert abs(sum(_bl_bone_weights(body, 0).values()) - 1.0) < 1e-4  # total weight preserved far away


def _bl_make_dome_body(proj, r_dome=0.062):
    import bmesh

    _bl_clear()
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0)
    for v in bm.verts:
        v.co.x *= 0.17
        v.co.y *= 0.11
        v.co.z = (v.co.z + 1.0) * 0.82
        if v.co.y < -0.04:
            for cx in (0.072, -0.072):
                d = np.hypot(v.co.x - cx, v.co.z - 1.20)
                if d < r_dome:
                    v.co.y -= proj * (np.cos(0.5 * np.pi * (d / r_dome)) ** 1.4)
    mesh = bpy.data.meshes.new("DomeBody")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("DomeBody", mesh)
    bpy.context.scene.collection.objects.link(obj)
    groups = {n: obj.vertex_groups.new(name=n) for n in ("breast_l", "breast_r", "breast_all")}
    for i, v in enumerate(mesh.vertices):
        if v.co.y < -0.04:
            for cx, name in ((0.072, "breast_l"), (-0.072, "breast_r")):
                d = float(np.hypot(v.co.x - cx, v.co.z - 1.20))
                if d < r_dome:
                    groups[name].add([i], max(0.0, 1.0 - d / r_dome), "REPLACE")
                    groups["breast_all"].add([i], max(0.0, 1.0 - d / r_dome), "REPLACE")
    return obj


def test_blender_radial_normal_cage_never_leaves_pinned_vertices_inside_the_proxy():
    _need_bpy()
    from mathutils import Vector

    pc = _blender_module("proxy_collider")
    sc = _blender_module("soft_cage_builder")
    out = Vector((0.0, -1.0, 0.0))
    for recess, proj in ((0.008, 0.020), (0.011, 0.020), (0.010, 0.030)):  # protruding domes, 8-11 mm recess
        body = _bl_make_dome_body(proj)
        bpy.context.scene.frame_set(1)
        proxy = pc.create_watertight_proxy(
            bpy.context, body, voxel_size=0.004, recess_vgroup="breast_all", recess_depth=recess, rest_frame=1,
            recess_mode="RADIAL_NORMAL", outward_dir=out)
        bvh = sc._build_proxy_bind_bvh(bpy.context, proxy)
        for side, name in (("L", "breast_l"), ("R", "breast_r")):
            reg = sc.SoftRegionSpec(label=name, side=side, source_vgroups=[name],
                                    seed_weights=sc.get_vgroup_weights(body, name).astype(np.float32),
                                    cage_name=f"Cage_{name}", target_vgroup_name=f"Soft_{name}")
            cage, stats = sc.build_soft_cage_from_weights(
                bpy.context, body, proxy, bvh, reg, outward_dir=out, voxel_size=0.004,
                min_proxy_clearance_m=0.0045, rest_frame=1)
            pins = sc.get_vgroup_weights(cage, "Pin") > 0.5
            sd = np.array([pc.bvh_signed_dist(bvh, v.co)[0] for v in cage.data.vertices])[pins]
            assert pins.sum() > 20 and stats["proxy_recess_mode"] == "RADIAL_NORMAL"
            assert int((sd <= 0.0).sum()) == 0, (recess, proj, name, int((sd <= 0.0).sum()), sd.min())
            assert sd.min() >= 0.0005, (recess, proj, name, sd.min())  # hard floor: strictly outside the proxy
            assert sd.min() >= 0.0044, (recess, proj, name, sd.min())  # the requested 4.5 mm is feasible here
            assert stats["sharp_edges_lt25"] == 0 and stats["min_interior_dihedral_deg"] >= 25.0


def test_blender_create_proxy_validates_before_leaving_edit_mode_and_restores_mode_on_error():
    _need_bpy()
    pc = _blender_module("proxy_collider")
    _bl_clear()
    body = _bl_ellipsoid("Body", 0.2, 0.12, 0.35, u=32, v=24)
    view_layer = bpy.context.view_layer
    view_layer.objects.active = body
    bpy.ops.object.mode_set(mode="EDIT")
    with expect_error(ValueError, "Recess vertex group 'missing' not found"):
        pc.create_watertight_proxy(bpy.context, body, voxel_size=0.02, recess_vgroup="missing", recess_depth=0.01)
    assert body.mode == "EDIT" and view_layer.objects.active == body  # never left Edit Mode
    with expect_error(ValueError, "INCLUDE_VGROUP"):
        pc.create_watertight_proxy(bpy.context, body, voxel_size=0.02, collider_scope="INCLUDE_VGROUP",
                                   collider_vgroup="nope")
    assert body.mode == "EDIT"
    with mock.patch.object(pc, "_bake_voxel_remesh", side_effect=RuntimeError("boom")):
        with expect_error(RuntimeError, "boom"):
            pc.create_watertight_proxy(bpy.context, body, voxel_size=0.02)
    assert body.mode == "EDIT" and view_layer.objects.active == body  # restored after the late failure
    assert "Body_NeDO_Proxy" not in bpy.data.objects and "Body_NeDO_Proxy__tmp" not in bpy.data.objects
    bpy.ops.object.mode_set(mode="OBJECT")


def test_blender_cropped_proxy_records_scope_and_coverage_mask():
    _need_bpy()
    pc = _blender_module("proxy_collider")
    _bl_clear()
    body = _bl_ellipsoid("Body", 0.2, 0.12, 0.35, u=32, v=24)
    proxy = pc.create_watertight_proxy(bpy.context, body, voxel_size=0.012, collider_scope="TORSO_AND_ARMS")
    assert proxy["nedo_collider_scope"] == "TORSO_AND_ARMS"
    n = len(body.data.vertices)
    assert proxy["nedo_collider_coverage_nverts"] == n
    cov = dp.decode_coverage_mask(proxy["nedo_collider_coverage_b64"], n)
    z = np.array([v.co.z for v in body.data.vertices])
    z_norm = (z - z.min()) / (z.max() - z.min())
    assert cov.tolist() == ((z_norm >= 0.42) & (z_norm <= 0.87)).tolist()
    meta = json.loads(proxy["nedo_collider_meta_json"])
    assert meta["scope_crop"]["cropped"] and "_keep_vert" not in meta["scope_crop"]
    full = pc.create_watertight_proxy(bpy.context, body, voxel_size=0.012)
    assert full["nedo_collider_scope"] == "FULL_BODY" and "nedo_collider_coverage_b64" not in full


def test_blender_thin_follower_groove_reads_pc2_animated_ribbon_cache():
    _need_bpy()
    importer = _blender_module("importer")
    _bl_clear()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 4
    body = _bl_ellipsoid("Body", 0.2, 0.2, 0.2, u=24, v=16)
    garment = _bl_ellipsoid("Stocking", 0.205, 0.205, 0.205, u=24, v=16)
    ang = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)

    def ring(radius):
        return np.array([[radius * np.cos(a), radius * np.sin(a), z] for z in (-0.005, 0.0, 0.005) for a in ang])

    rest_r, anim_r, clearance = 0.2155, 0.203, 0.0022  # at rest the ribbon is LOOSE; the sim pulls it tight
    ribbon_mesh = bpy.data.meshes.new("Ribbon")
    ribbon_mesh.from_pydata(ring(rest_r).tolist(), [], [])
    ribbon = bpy.data.objects.new("Ribbon", ribbon_mesh)
    scene.collection.objects.link(ribbon)
    rest = _bl_world_coords(body)
    T = 4
    with tempfile.TemporaryDirectory() as tmp:
        soft_pc2, rib_pc2 = Path(tmp) / "soft.pc2", Path(tmp) / "ribbon.pc2"
        gt.write_pc2(soft_pc2, np.repeat(rest[None], T, 0).astype(np.float32), start_frame=1.0)
        gt.write_pc2(rib_pc2, np.repeat(ring(anim_r)[None], T, 0).astype(np.float32), start_frame=1.0)
        importer.attach_pc2_mesh_cache(bpy.context, body, soft_pc2, mod_name="NeDO_SoftBody_Cache", frame_start=1.0)
        rib_mod = importer.attach_pc2_mesh_cache(bpy.context, ribbon, rib_pc2, mod_name="NeDO_Ribbon_Cache",
                                                 frame_start=1.0)
        info = importer.attach_thin_follower_pc2(
            scene, body, garment, Path(tmp) / "follower.pc2", k=6, side_split=False, outer_ribbon_obj=ribbon,
            outer_clearance_m=clearance, attach=False)
        assert rib_mod.show_viewport and rib_mod.show_render  # the ribbon's own cache is left as it was
        _hdr, fr = importer.read_pc2(Path(tmp) / "follower.pc2")
    assert info["groove_applied"] is True and info["groove_verts"] > 0, info
    grest = _bl_world_coords(garment)
    equator = np.abs(grest[:, 2]) < 1e-6
    assert equator.sum() >= 24
    rho = np.hypot(fr[0][equator, 0], fr[0][equator, 1])
    assert np.allclose(rho, anim_r - clearance, atol=3e-4), (rho.min(), rho.max(), anim_r - clearance)
    assert abs(info["groove_max_indent_m"] - (0.205 - (anim_r - clearance))) < 5e-4
    far = np.abs(grest[:, 2]) > 0.05
    assert np.abs(fr[0][far] - grest[far]).max() < 1e-5  # confined to the ribbon band


def test_blender_deep_preflight_scene_runs_all_gates_and_restores_subframe():
    _need_bpy()
    dpb = _blender_module("deep_preflight")
    _bl_clear()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 3
    proxy = _bl_ellipsoid("Proxy", 0.3, 0.3, 0.3, u=16, v=12)
    body = _bl_ellipsoid("Body", 0.3, 0.3, 0.3, u=16, v=12)
    cage = _bl_ellipsoid("Cage", 0.05, 0.05, 0.05, u=12, v=8)
    cage.location = (0.0, -0.27, 0.0)
    cloth = _bl_ellipsoid("Cloth", 0.4, 0.4, 0.4, u=16, v=12)
    cage.vertex_groups.new(name="pin").add(list(range(len(cage.data.vertices))), 1.0, "REPLACE")
    body.vertex_groups.new(name="soft").add(  # soft flesh only around the cage; the rest is "non-soft" anatomy
        [i for i, v in enumerate(body.data.vertices) if v.co.y < -0.2 and abs(v.co.z) < 0.1], 1.0, "REPLACE")
    cloth.vertex_groups.new(name="pin").add(
        [i for i, v in enumerate(cloth.data.vertices) if v.co.z > 0.35], 1.0, "REPLACE")
    soft = SimpleNamespace(cage_obj=cage, target_body_obj=body, target_vgroup="soft", pin_vgroup="pin",
                           young_modulus=3000.0, density=950.0, gravity_scale=1.0, pin_attachment_mode="auto")
    cl = SimpleNamespace(obj=cloth, pin_vgroup="pin", pin_release_frame=-1)
    settings = SimpleNamespace(frame_start=1, frame_end=3, proxy_collider=proxy, body_object=body, soft_items=[soft],
                               cloth_items=[cl], cross_stitch_items=[], pin_mode="OFF")
    bpy.context.view_layer.update()
    scene.frame_set(2, subframe=0.5)
    errors, warnings, metrics = dpb.run_deep_preflight_scene(bpy.context, settings)
    assert scene.frame_current == 2 and abs(scene.frame_subframe - 0.5) < 1e-6
    gates = ("proxy_divergence", "pinned_base_stretch", "cloth_pin_cage_clearance", "rest_intersections")
    assert set(metrics) >= {"gravity_sag", *gates}, sorted(metrics)
    assert not any(metrics[g].get("skipped") for g in gates), metrics
    assert metrics["rest_intersections"]["ok"] and metrics["proxy_divergence"]["level"] == "ok"
    assert not errors, errors
    assert any("sag" in w and "gravity_scale" in w for w in warnings)  # 0.1 m deep @ 3 kPa
    _e2, warnings2, metrics2 = dpb.run_deep_preflight_scene(bpy.context, settings, include_gravity_warnings=False)
    assert not any("sag" in w for w in warnings2) and metrics2["gravity_sag"][0]["sag_mm"] > 12.0
    # a cloth that really crosses the cage is caught by the exact rest intersection gate (Gate 5)
    cloth.location = (0.0, -0.3, 0.0)
    cloth.scale = (0.2, 0.2, 0.2)
    bpy.context.view_layer.update()
    errors3, _w3, metrics3 = dpb.run_deep_preflight_scene(bpy.context, settings, include_gravity_warnings=False)
    assert not metrics3["rest_intersections"]["ok"] and any("intersect" in e for e in errors3)


def test_blender_surface_query_bvh_path_matches_exact_numpy_path():
    _need_bpy()
    dpb = _blender_module("deep_preflight")
    v, f = uv_sphere(0.1, 16, 32, center=(3.0, -2.0, 1.0))
    rng = np.random.default_rng(4)
    q = np.array([3.0, -2.0, 1.0]) + rng.uniform(-0.2, 0.2, size=(200, 3))
    with mock.patch.object(dpb, "_BVH_PAIR_THRESHOLD", 10**18):
        want_d, want_t = dpb.nearest_triangles(q, v, f)
    with mock.patch.object(dpb, "_BVH_PAIR_THRESHOLD", 0):
        assert dpb._bvh_nearest(q - v.mean(axis=0), v - v.mean(axis=0), f) is not None  # really the BVH route
        got_d, got_t = dpb.nearest_triangles(q, v, f)
    assert np.allclose(got_d, want_d, atol=2e-6)
    tri = v[f[got_t]]  # the reported triangle really is a nearest one (ids may differ on shared-edge ties)
    assert np.allclose(dp.point_triangle_distance(q, tri[:, 0], tri[:, 1], tri[:, 2]), want_d, atol=2e-6)
    assert want_t.shape == got_t.shape


def test_blender_thin_follower_bake_and_pc2_attach():
    _need_bpy()
    importer = _blender_module("importer")
    gtb = _blender_module("garment_transfer")
    _bl_clear()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 5
    body = _bl_ellipsoid("Body", 0.2, 0.2, 0.2, u=24, v=16)
    garment = _bl_ellipsoid("Stocking", 0.205, 0.205, 0.205, u=24, v=16)
    nb, ng = len(body.data.vertices), len(garment.data.vertices)
    rest = _bl_world_coords(body)
    T = 5
    frames = np.repeat(rest[None], T, 0).astype(np.float32)
    for t in range(T):
        frames[t, rest[:, 2] > 0.0, 0] += 0.01 * t  # upper hemisphere slides +X 10 mm per frame
    with tempfile.TemporaryDirectory() as tmp:
        soft_pc2 = Path(tmp) / "soft.pc2"
        gt.write_pc2(soft_pc2, frames, start_frame=1.0)
        hdr = importer.read_pc2_header(soft_pc2)
        assert hdr["num_points"] == nb and hdr["num_samples"] == T
        mod = importer.attach_pc2_mesh_cache(bpy.context, body, soft_pc2, mod_name="NeDO_SoftBody_Cache", frame_start=1.0)
        assert mod.type == "MESH_CACHE" and mod.name == "NeDO_SoftBody_Cache"
        small = _bl_ellipsoid("Small", 0.1, 0.1, 0.1, u=8, v=6)
        with expect_error(ValueError, "vertex count mismatch"):
            importer.attach_pc2_mesh_cache(bpy.context, small, soft_pc2, mod_name="NeDO_X")
        out_pc2 = Path(tmp) / "follower.pc2"
        info = importer.attach_thin_follower_pc2(scene, body, garment, out_pc2, k=6, side_split=False)
        assert info["frame_start"] == 1 and info["frame_end"] == 5 and abs(info["max_follow_displacement_m"] - 0.04) < 0.012
        hdr2, fr = importer.read_pc2(out_pc2)
        assert hdr2["num_points"] == ng and hdr2["num_samples"] == T and np.isfinite(fr).all()
        grest = _bl_world_coords(garment)
        top = grest[:, 2] > 0.1
        mean_dx = (fr[4, top, 0] - grest[top, 0]).mean()
        assert 0.025 < mean_dx < 0.045, mean_dx  # garment follows the 40 mm soft slide of the body at frame 5
        assert np.abs(fr[0] - grest).max() < 1e-5  # no soft motion at the first frame
        bottom = grest[:, 2] < -0.1
        assert np.abs(fr[4, bottom, 0] - grest[bottom, 0]).max() < 1e-4
        # body modifier flags restored; garment got its own NeDO_ MESH_CACHE
        assert mod.show_viewport and mod.show_render
        assert garment.modifiers["NeDO_ThinFollower_Cache"].type == "MESH_CACHE"
        scene.frame_set(5)
        ev = garment.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        co = np.empty(len(ev.vertices) * 3, dtype=np.float32)
        ev.vertices.foreach_get("co", co)
        assert abs(co.reshape(-1, 3)[top, 0] - grest[top, 0]).mean() > 0.02  # modifier actually deforms
        # sim-proxy upsample through the importer hook
        nr, nw = 9, 5
        dense = ribbon_surface(nr, nw)
        sim, _f, meta = gt.build_subsampled_ribbon_grid(dense, 1, nr, nw, 2, 2)
        sim_fr = np.repeat(sim[None], 3, 0)
        sim_path, dense_path = Path(tmp) / "sim.pc2", Path(tmp) / "dense.pc2"
        gt.write_pc2(sim_path, sim_fr, start_frame=1.0)
        res = importer.upsample_ribbon_sim_to_pc2(sim_path, dense_path, 1, meta["nr_sim"], meta["nw_sim"], nr, nw,
                                                  meta["row_ids"], meta["col_ids"])
        assert res["num_points"] == nr * nw and importer.read_pc2_header(dense_path)["num_samples"] == 3


def test_blender_export_job_bundle_writes_v060_schema():
    _need_bpy()
    ex = _blender_module("exporter")
    _bl_clear()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 5, 9
    proxy = _bl_ellipsoid("Proxy", 0.3, 0.3, 0.3, u=16, v=12)

    def ring_cloth(name, y):
        obj = _bl_ellipsoid(name, 0.1, 0.1, 0.1, u=8, v=6)
        for v in obj.data.vertices:
            v.co.y += y
        for g in ("pin", "edge"):
            obj.vertex_groups.new(name=g)
        for i, v in enumerate(obj.data.vertices):
            obj.vertex_groups["pin"].add([i], 1.0, "REPLACE") if v.co.z > 0.05 else None
            obj.vertex_groups["edge"].add([i], 1.0, "REPLACE") if abs(v.co.z) < 1e-6 else None
        return obj

    cloth_a, cloth_b = ring_cloth("ClothA", 0.0), ring_cloth("ClothB", 0.0)
    for v in cloth_b.data.vertices:
        v.co.z += 0.003  # equator of B sits 3 mm above A's equator: unambiguous nearest pairs
    cage = _bl_ellipsoid("Cage", 0.05, 0.05, 0.05, u=8, v=6)
    target = _bl_ellipsoid("Target", 0.12, 0.12, 0.12, u=8, v=6)
    for obj, vg in ((cage, "pin"), (target, "soft")):
        g = obj.vertex_groups.new(name=vg)
        g.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    cl_item = lambda o, **kw: SimpleNamespace(obj=o, preset="COTTON", density=0.18, stretch_scale=1.0, bending_ke=2e-4,  # noqa: E731
                                              pin_vgroup="pin", pin_release_frame=8, **kw)
    cloth_items = [cl_item(cloth_a, pin_stiffness=250.0, pin_axes="Z"), cl_item(cloth_b)]
    soft = SimpleNamespace(cage_obj=cage, target_body_obj=target, target_vgroup="soft", pin_vgroup="pin",
                           preset="SOFT_4KPA", young_modulus=4000.0, density=950.0, gravity_scale=0.25,
                           pin_attachment_mode="Triangle")
    stitch = SimpleNamespace(cloth_a_index=0, cloth_b_index=1, vgroup_a="edge", vgroup_b="edge",
                             break_frame=7, stiffness=2400.0)
    settings = SimpleNamespace(
        frame_start=5, frame_end=9, proxy_collider=proxy, body_object=proxy, cloth_items=cloth_items,
        soft_items=[soft], cross_stitch_items=[stitch], substeps=4, pre_roll_seconds=0.5, iterations=30,
        normalization_mode="dual_domain", global_friction=0.4, global_poisson=0.45, body_contact_radius=0.002,
        cloth_contact_radius=0.002, pin_mode="RIGID_KABSCH", draft_mode=True, post_release_friction=0.9,
        post_release_frame=8)
    with tempfile.TemporaryDirectory() as tmp:
        job_id, inbox = ex.export_job_bundle(bpy.context, settings, tmp)
        with np.load(inbox / "job.npz", allow_pickle=False) as z:
            cfg = json.loads(bytes(z["config_json"].tolist()).decode("utf-8"))
    sv = cfg["solver"]
    assert sv["pin_mode"] == "rigid_kabsch" and sv["draft_mode"] is True and sv["post_release_friction"] == 0.9
    assert sv["post_release_frame"] == 3  # Blender frame 8 - frame_start 5
    assert cfg["softs"][0]["gravity_scale"] == 0.25 and cfg["softs"][0]["pin_attachment_mode"] == "triangle"
    assert [(c["pin_stiffness"], c["pin_axes"]) for c in cfg["cloths"]] == [(250.0, "Z"), (0.0, "XYZ")]
    assert cfg["cloths"][0]["pin_release_frame"] == 3
    (cs,) = cfg["cross_stitches"]
    assert (cs["cloth_a"], cs["cloth_b"], cs["break_frame"], cs["stiffness"]) == (0, 1, 2, 2400.0)
    assert len(cs["pairs"]) > 4 and all(isinstance(i, int) and isinstance(j, int) for i, j in cs["pairs"])
    assert cs["pairs"] == sorted(cs["pairs"])


def test_blender_preflight_accepts_deep_flag_and_reports_gravity_sag():
    _need_bpy()
    ex = _blender_module("exporter")
    assert "deep" in inspect.signature(ex.run_preflight_checks).parameters
    assert inspect.signature(ex.run_preflight_checks).parameters["deep"].default is False
    cage = _bl_ellipsoid("Cage", 0.06, 0.06, 0.06, u=12, v=8)
    s = SimpleNamespace(
        frame_start=1, frame_end=2, body_contact_radius=0.002, cloth_contact_radius=0.002, iterations=30,
        cloth_items=[], soft_items=[SimpleNamespace(cage_obj=cage, target_body_obj=None, pin_vgroup="",
                                                    target_vgroup="", young_modulus=3000.0, density=950.0)],
        proxy_collider=None, body_object=None, pin_mode="OFF")
    ok, errors, warnings = ex.run_preflight_checks(bpy.context, s)
    assert not ok and any("Proxy Collider is missing" in e for e in errors)
    assert any("sag" in w and "gravity_scale" in w for w in warnings)  # 0.12 m deep @ 3 kPa
    s.soft_items[0].gravity_scale = 0.1
    _ok, _errors, warnings2 = ex.run_preflight_checks(bpy.context, s)
    assert not any("sag" in w for w in warnings2)
    s.pin_mode = "bogus"
    assert any("pin_mode" in e for e in ex.run_preflight_checks(bpy.context, s)[1])
    _ok, _e, w_deep = ex.run_preflight_checks(bpy.context, s, deep=True)
    assert any("Deep pre-flight skipped" in w for w in w_deep)


# ---------------------------------------------------------------------------
# Script runner (Blender has no pytest)
# ---------------------------------------------------------------------------


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed, skipped = [], 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except SkipTest as exc:
            skipped += 1
            print(f"[SKIP] {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            failed.append(name)
            print(f"[FAIL] {name}: {exc!r}")
    print(f"{len(tests) - len(failed) - skipped} passed, {skipped} skipped, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())


def test_ground_preflight_rejects_a_soft_only_job_before_export():
    ex = _blender_module("exporter")
    for cloth_items, expects_error in (
        ([], True), ([SimpleNamespace(obj=None)], True),
        ([SimpleNamespace(obj=SimpleNamespace(type="MESH"))], False),
    ):
        errors, warnings = [], []
        settings = SimpleNamespace(soft_items=[], cloth_items=cloth_items, ground_enabled=True)
        ex._check_v060_settings(settings, errors, warnings)
        assert any("Disable Ground Contact" in x for x in errors) is expects_error

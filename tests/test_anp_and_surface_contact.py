# SPDX-License-Identifier: Apache-2.0
"""ANP nodal volume, cloth face-sample body contact and plateau-preserving skin transfer.

The last tests compare the CPU reference against the native kernels on the
qualified RX 6650 XT and skip on any other machine.
"""
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from nedo_hybrid.body_surface_contact import (
    SAMPLE_BARYCENTRIC, BodySurfaceContactEnergy, attach_body_surface_contact,
    parse_body_contact_surface_samples,
)
from nedo_hybrid.cage_volume import (
    CageVolumeEnergy, NodalVolumeEnergy, attach_closeup_volume, parse_closeup_volume_mode,
)
from nedo_hybrid.closeup_metrics import decompose_rigid_motion
from nedo_hybrid.sanitizer import _query_closest_mesh_numpy
from nedo_hybrid.skin_transfer import SkinPatch

try:
    import torch
except ImportError:
    torch = None

requires_torch = pytest.mark.skipif(torch is None, reason="Torch CPU runtime not installed in test environment")
ROOT = Path(__file__).resolve().parents[1]


# --- fixtures ---------------------------------------------------------------

def _positive(points, tets):
    p = points[tets]
    flip = np.linalg.det(p[:, 1:] - p[:, :1]) < 0
    tets[flip] = tets[flip][:, [0, 1, 3, 2]]
    return tets


def _cube_cage(origin, size=0.1):
    """A closed, face-connected Kuhn cube (8 vertices, 6 tets)."""
    corners = np.array([[(i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], float)
    tets = np.array([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])
    points = corners * size + origin
    return points, _positive(points, tets.copy())


def _two_cages():
    """One cloth vertex at index 0, then two independent soft cages."""
    a, ta = _cube_cage(np.array([0.0, 0.0, 0.0]))
    b, tb = _cube_cage(np.array([0.3, 0.1, 0.2]), size=0.08)
    rest = np.concatenate([[[0.5, 0.5, 0.5]], a, b])
    tets = np.concatenate([ta + 1, tb + 9])
    labels = torch.tensor([3] * 8 + [9] * 8)
    return SimpleNamespace(rest=torch.tensor(rest), tets=torch.tensor(tets),
                           hybrid_info=SimpleNamespace(num_cloth_verts=1, tet_cage_ids=labels))


def _central_difference(energy, x, h=1e-7):
    fd = torch.zeros_like(x)
    for i in range(len(x)):
        for j in range(3):
            lo, hi = x.clone(), x.clone()
            lo[i, j] -= h
            hi[i, j] += h
            fd[i, j] = (energy(hi) - energy(lo)) / (2 * h)
    return fd


class _ZeroEnergy:
    def gradient(self, x, *args, **kwargs):
        return torch.zeros_like(x)

    def evaluate(self, x, *args, **kwargs):
        return x.new_tensor(0.), {}


# --- options -----------------------------------------------------------------

def test_option_parsers():
    assert parse_closeup_volume_mode(None) == "cage"
    assert [parse_closeup_volume_mode(m) for m in ("cage", "nodal")] == ["cage", "nodal"]
    for bad in ("anp", "Nodal", 1, True, ""):
        with pytest.raises(ValueError):
            parse_closeup_volume_mode(bad)
    assert parse_body_contact_surface_samples(None) is False
    assert parse_body_contact_surface_samples(True) is True
    for bad in (0, 1, "true", 1.0, np.True_):
        with pytest.raises(ValueError):
            parse_body_contact_surface_samples(bad)


@requires_torch
def test_volume_attach_modes():
    model = _two_cages()
    solver = SimpleNamespace(model=model, energy=_ZeroEnergy(), iteration_graph="graph")
    before = dict(vars(solver))
    assert attach_closeup_volume(solver, 0, mode="nodal") is solver
    assert vars(solver) == before
    with pytest.raises(ValueError, match="closeup_volume_mode"):
        attach_closeup_volume(solver, 0, mode="anp")
    attach_closeup_volume(solver, 1e5)
    assert type(solver.energy) is CageVolumeEnergy
    solver = SimpleNamespace(model=model, energy=_ZeroEnergy(), iteration_graph="graph")
    attach_closeup_volume(solver, 1e5, mode="nodal")
    assert type(solver.energy) is NodalVolumeEnergy
    assert solver._closeup_volume_energy is solver.energy and solver.iteration_graph is None
    total, terms = solver.energy.evaluate(model.rest)
    assert total == 0 and terms["closeup_nodal_volume"] == 0


# --- ANP energy -------------------------------------------------------------

@requires_torch
def test_nodal_gradient_matches_central_differences():
    model = _two_cages()
    energy = NodalVolumeEnergy(_ZeroEnergy(), model, 250_000.)
    generator = torch.Generator().manual_seed(7)
    x = model.rest + 0.008 * (torch.rand(model.rest.shape, generator=generator, dtype=torch.float64) - .5)
    value, g = energy.energy_gradient(x)
    assert value > 0
    fd = _central_difference(lambda p: energy.energy_gradient(p, gradient=False)[0], x)
    assert float((g - fd).abs().max() / g.abs().max()) < 1e-6
    assert g[0].abs().max() == 0  # cloth vertices have no dual volume
    assert g.sum(0).abs().max() < 1e-7 * g.abs().max()  # translation invariance
    value0, g0 = energy.energy_gradient(model.rest)
    assert value0 == 0 and g0.abs().max() == 0
    receipt = energy.receipt()
    assert receipt["method"] == "per-node conservative averaged-nodal-pressure (ANP)"
    assert receipt["mode"] == "nodal" and receipt["bulk_pa"] == 250_000. and receipt["num_nodes"] == 16
    assert math.isclose(receipt["rest_total_volume_m3"], 0.1 ** 3 + 0.08 ** 3, rel_tol=1e-12)


@requires_torch
def test_nodal_fails_closed():
    model = _two_cages()
    energy = NodalVolumeEnergy(_ZeroEnergy(), model, 1e5)
    for bad in (math.nan, math.inf):
        x = model.rest.clone()
        x[1, 0] = bad
        with pytest.raises(FloatingPointError):
            energy.energy_gradient(x)
    # One inverted tetrahedron while every node volume could still be positive.
    x = model.rest.clone()
    x[8] = x[1] - (x[8] - x[1])
    with pytest.raises(FloatingPointError, match="inverted"):
        energy.gradient(x)
    shared = _two_cages()
    shared.hybrid_info.tet_cage_ids[:] = 3
    with pytest.raises(ValueError, match="face-connected"):
        NodalVolumeEnergy(_ZeroEnergy(), shared, 1e5)
    unused = _two_cages()
    unused.rest = torch.cat([unused.rest, unused.rest[:1]])
    unused.hybrid_info.tet_cage_ids = torch.cat([unused.hybrid_info.tet_cage_ids, torch.tensor([9])])
    with pytest.raises(ValueError, match="node volumes"):
        NodalVolumeEnergy(_ZeroEnergy(), unused, 1e5)
    with pytest.raises(ValueError, match="disabled"):
        NodalVolumeEnergy(_ZeroEnergy(), _two_cages(), 0.)


def _thigh_sleeve():
    """360-degree, 200 mm tissue sleeve on a pinned femur core, free ends."""
    nr, nt, ny = 4, 28, 21
    radii = np.linspace(0.040, 0.075, nr)
    theta = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    heights = np.linspace(-0.1, 0.1, ny)
    rest = np.array([[r * np.cos(t), y, r * np.sin(t)] for r in radii for t in theta for y in heights])
    vid = np.arange(len(rest)).reshape(nr, nt, ny)
    tets = []
    for ir in range(nr - 1):
        for it in range(nt):
            for iy in range(ny - 1):
                v = [vid[ir + a, (it + b) % nt, iy + c] for c in (0, 1) for b in (0, 1) for a in (0, 1)]
                v000, v100, v010, v110, v001, v101, v011, v111 = v
                tets += [(v000, v100, v110, v111), (v000, v110, v010, v111), (v000, v010, v011, v111),
                         (v000, v011, v001, v111), (v000, v001, v101, v111), (v000, v101, v100, v111)]
    return rest, _positive(rest, np.array(tets))


def _press_band(mode, nu, *, young=5500., depth=0.010, iterations=50):
    """Quasi-static 10 mm circumferential band on the sleeve with stable Neo-Hookean tissue."""
    rest, tets = _thigh_sleeve()
    x0, t = torch.tensor(rest), torch.tensor(tets)
    model = SimpleNamespace(rest=x0, tets=t, hybrid_info=SimpleNamespace(
        num_cloth_verts=0, tet_cage_ids=torch.zeros(len(rest), dtype=torch.long)))
    volume = {"cage": CageVolumeEnergy, "nodal": NodalVolumeEnergy}[mode](_ZeroEnergy(), model, 250_000.)
    mu = young / (2 * (1 + nu))
    lam = young * nu / ((1 + nu) * (1 - 2 * nu)) + mu
    radius, height = np.hypot(rest[:, 0], rest[:, 2]), rest[:, 1]
    free = torch.tensor(np.flatnonzero(radius > 0.0405))
    outer = radius >= 0.0745
    band = torch.tensor(np.flatnonzero(outer & (np.abs(height) <= 0.011)))
    beside = np.flatnonzero(outer & (np.abs(height) > 0.012) & (np.abs(height) <= 0.036))
    edges = x0[t[:, 1:]] - x0[t[:, :1]]
    v0, dm_inv = torch.linalg.det(edges) / 6, torch.linalg.inv(edges.transpose(1, 2))
    solution = x0[free].clone()
    for step in (0.25, 0.5, 0.75, 1.0):
        y = solution.clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS([y], lr=0.8, max_iter=iterations, history_size=20,
                                      line_search_fn="strong_wolfe")
        target = 0.075 - depth * step

        def closure():
            optimizer.zero_grad()
            x = x0.index_copy(0, free, y)
            f = (x[t[:, 1:]] - x[t[:, :1]]).transpose(1, 2) @ dm_inv
            j, i1 = torch.linalg.det(f), (f * f).sum((-2, -1))
            psi = .5 * mu * (i1 - 3) + .5 * lam * (j - 1 - mu / lam) ** 2 - .5 * mu * mu / lam
            penalty = (torch.hypot(x[band, 0], x[band, 2]) - target).clamp_min(0)
            total = (v0 * psi).sum() + 0.5 * 5000. * penalty.square().sum()
            total.backward()
            extra, g = volume.energy_gradient(x.detach())
            y.grad += g[free]
            return total.detach() + extra

        optimizer.step(closure)
        solution = y.detach()
    x = x0.index_copy(0, free, solution)
    jacobian = torch.linalg.det(x[t[:, 1:]] - x[t[:, :1]]) / (6 * v0)
    radial = (np.hypot(x[:, 0].numpy(), x[:, 2].numpy()) - radius) * 1000
    return {"indent_mm": -float(np.median(radial[band.numpy()])),
            "near_bulge_mm": float(np.median(radial[beside])),
            "volume_pct": float(100 * (jacobian * v0).sum() / v0.sum()),
            "min_j": float(jacobian.min())}


@requires_torch
def test_nodal_keeps_displaced_tissue_beside_the_band():
    cage = _press_band("cage", 0.47)     # v0.9.0 close-up material
    nodal = _press_band("nodal", 0.15)   # ANP carries the bulk response, so SNH is de-locked
    assert cage["indent_mm"] > 9 and nodal["indent_mm"] > 9
    assert cage["near_bulge_mm"] < 0.5
    assert nodal["near_bulge_mm"] > 1.0
    assert 99. < nodal["volume_pct"] < 101.
    assert nodal["min_j"] > cage["min_j"] > 0


# --- cloth face-sample contact --------------------------------------------

def _surface_model(rest, faces, radius=0.002, stiffness=1000.):
    return SimpleNamespace(
        rest=torch.as_tensor(rest), faces=torch.as_tensor(faces),
        config=SimpleNamespace(body_contact_radius=radius, body_contact_stiffness=stiffness),
        hybrid_info=SimpleNamespace(num_cloth_verts=len(rest), num_cloth_faces=len(faces)))


class _FixedPlanes:
    """Stand-in BVH query returning two body components' planes per sample."""

    def __init__(self, seed=3):
        self.seed, self.calls = seed, 0

    def query(self, samples, body_next, body_current):
        self.calls += 1
        generator = torch.Generator().manual_seed(self.seed)
        normals = torch.randn((len(samples), 2, 3), generator=generator, dtype=samples.dtype)
        normals = normals / normals.norm(dim=-1, keepdim=True)
        offset = 0.004 * torch.rand((len(samples), 2, 1), generator=generator, dtype=samples.dtype) - 0.001
        points = samples[:, None] - offset * normals
        return SimpleNamespace(collision_points=points, collision_normals=normals)


def _grid_cloth(nx=4, ny=4, cell=0.02):
    rest = np.array([[i * cell, j * cell, 0.0] for j in range(ny) for i in range(nx)])
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces += [[a, a + 1, a + nx], [a + 1, a + nx + 1, a + nx]]
    return rest, np.array(faces)


@requires_torch
def test_surface_contact_gradient_matches_central_differences():
    rest, faces = _grid_cloth()
    faces = np.vstack([faces, [0, 0, 1], [0, 1, 2]])  # repeated index and zero area
    energy = BodySurfaceContactEnergy(_ZeroEnergy(), _surface_model(rest, faces), query=_FixedPlanes())
    assert len(energy.faces) == 18
    with pytest.raises(RuntimeError, match="not updated"):
        energy.gradient(torch.tensor(rest))
    x = torch.tensor(rest)
    energy.update_planes(x, None, None)
    assert energy.plane_points.shape == (18 * 4, 2, 3)
    x = x + 0.0002 * torch.randn(x.shape, generator=torch.Generator().manual_seed(1), dtype=x.dtype)
    value, g = energy.energy_gradient(x)
    assert value > 0
    fd = _central_difference(lambda p: energy.energy_gradient(p, gradient=False)[0], x)
    assert float((g - fd).abs().max() / g.abs().max()) < 1e-6
    total, terms = energy.evaluate(x)
    assert total == terms["body_surface_contact"] == value
    assert torch.equal(energy.gradient(x), g)
    # A caller's body stiffness replaces the model's, as for vertex contact.
    torch.testing.assert_close(energy.gradient(x, body_stiffness=2000.), 2 * g)
    for bad in (math.nan, math.inf):
        y = x.clone()
        y[0, 0] = bad
        with pytest.raises(FloatingPointError):
            energy.energy_gradient(y)


def _icosphere(radius=0.05, levels=3):
    verts = [np.array(v, float) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    for _ in range(levels):
        cache, split = {}, []

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                v = verts[i] + verts[j]
                verts.append(v / np.linalg.norm(v))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            split += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = split
    return torch.tensor(np.array(verts) * radius), torch.tensor(faces)


def _signed_depth(points, body, body_faces):
    """Depth below a star-shaped sphere mesh, positive inside."""
    closest, _, _, distance = _query_closest_mesh_numpy(points, body.numpy(), body_faces.numpy())
    inside = np.linalg.norm(points, axis=1) < np.linalg.norm(closest, axis=1)
    return np.where(inside, distance, -distance)


@requires_torch
def test_chord_cutting_triangle_is_detected_and_pushed_out():
    body, body_faces = _icosphere()
    tilt = math.radians(35)
    ring = [(math.sin(tilt) * math.cos(a), math.sin(tilt) * math.sin(a), math.cos(tilt))
            for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)]
    x = torch.tensor(ring, dtype=torch.float64) * 0.053  # every vertex 3 mm outside
    energy = BodySurfaceContactEnergy(_ZeroEnergy(), _surface_model(x.numpy(), [[0, 1, 2]]))
    bary = np.array(SAMPLE_BARYCENTRIC)
    assert (_signed_depth(x.numpy(), body, body_faces) < -0.002).all()  # vertex contact is silent
    assert _signed_depth(bary @ x.numpy(), body, body_faces).max() > 0.003
    assert energy.max_depth_mm(x, body, body_faces) > 3.0

    energy.update_planes(x, body, body_faces)
    g = energy.energy_gradient(x)[1]
    assert ((-g * x).sum(-1) > 0).all()  # every corner is pushed away from the body
    for _ in range(400):
        energy.update_planes(x, body, body_faces)
        x = x - 2e-4 * energy.energy_gradient(x)[1]
        if _signed_depth(bary @ x.numpy(), body, body_faces).max() <= 0:
            break
    assert _signed_depth(bary @ x.numpy(), body, body_faces).max() <= 0
    assert energy.max_depth_mm(x, body, body_faces) == 0


@requires_torch
def test_surface_attach_disabled_and_fail_closed():
    rest, faces = _grid_cloth()
    model = _surface_model(rest, faces)
    solver = SimpleNamespace(model=model, energy=_ZeroEnergy(), iteration_graph="graph")
    before = dict(vars(solver))
    for disabled in (None, False):
        assert attach_body_surface_contact(solver, disabled) is solver
        assert vars(solver) == before
    with pytest.raises(ValueError, match="rigid body collider"):
        attach_body_surface_contact(solver, True)
    solver.body_query = _FixedPlanes()
    attach_body_surface_contact(solver, True)
    assert solver._body_surface_contact is solver.energy and solver.iteration_graph is None
    with pytest.raises(ValueError, match="non-degenerate"):
        BodySurfaceContactEnergy(_ZeroEnergy(), _surface_model(rest, np.array([[0, 1, 2]])))
    model.hybrid_info.num_cloth_verts = 3
    with pytest.raises(ValueError, match="cloth domain"):
        BodySurfaceContactEnergy(_ZeroEnergy(), model)


@requires_torch
def test_hybrid_solver_refreshes_planes_each_substep(monkeypatch):
    import nedo_hybrid.hybrid_solver as hs

    class _Upstream:
        def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False):
            self.model, self.config, self.iteration_graph = model, config, "resident"
            self.body_query = _FixedPlanes()
            self.body_query.faces = body_faces
            self.energy = _ZeroEnergy()
            self.dat, self.detector = None, None

        def prepare(self, state, control):
            self.prepared = True

    solver_module = types.ModuleType("nedo.solver.solver")
    solver_module.Solver = _Upstream
    for name, module in (("nedo", types.ModuleType("nedo")), ("nedo.solver", types.ModuleType("nedo.solver")),
                         ("nedo.solver.solver", solver_module)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(hs, "_BOUND_SOLVER_CACHE", {})

    rest, faces = _grid_cloth()
    model = _surface_model(rest, faces)
    model.pinned = torch.zeros(len(rest), dtype=torch.bool)
    model.edges = torch.tensor([[0, 1]])
    model.edge_ratios = lambda x: torch.ones(1)
    info = SimpleNamespace(num_cloth_verts=len(rest), num_cloth_faces=0, is_hybrid=False)
    solver = hs.HybridSolver(model, None, torch.zeros((0, 3), dtype=torch.long),
                             normalization_mode="unified", domain_info=info)
    assert solver.config.cuda_graph
    attach_body_surface_contact(solver, True)
    assert not solver.config.cuda_graph and not solver.config.reuse_contacts
    query = solver.body_query
    state = SimpleNamespace(positions=torch.tensor(rest, dtype=torch.float32), frame=0,
                            history=SimpleNamespace(log_scale=torch.zeros((1, 1, 3))))
    control = SimpleNamespace(body_next=torch.zeros((3, 3)))
    for substep in (1, 2):
        solver.prepare(state, control)
        assert query.calls == substep
    assert solver.prepared and solver._body_surface_contact.plane_points.shape == (18 * 4, 2, 3)

    query.query = lambda s, *a: SimpleNamespace(
        collision_points=(s + torch.tensor([0., 0., .001]))[:, None],
        collision_normals=torch.tensor([0., 0., 1.]).expand(len(s), 1, 3))
    state.history = None
    row = solver.diagnostics(state, torch.zeros((len(rest), 3)))
    assert row["body_surface_max_depth_mm"] == pytest.approx(1.0, abs=1e-4)


# --- skin transfer -----------------------------------------------------------

def _creased_patch(depth=0.0035, pinch=0.003):
    """5 mm grid with an attachment ramp and a sharp groove on the free plateau."""
    nx, ny, h = 13, 25, 0.005
    count = (ny - 1) * nx

    def idx(r, c):
        return count + c if r == 0 else (r - 1) * nx + c

    x = np.zeros((nx * ny, 3))
    for r in range(ny):
        for c in range(nx):
            x[idx(r, c)] = [c * h, r * h, 0.0]
    faces = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            a, b, cc, d = idx(r, c), idx(r, c + 1), idx(r + 1, c), idx(r + 1, c + 1)
            faces += [[a, b, cc], [b, d, cc]]
    row = np.repeat(np.arange(1, ny), nx)
    w = np.clip(row / 4.0, 0, 1)
    delta = np.zeros((count, 3))
    delta[row == 14, 2] = -depth
    delta[row == 13, 1] = pinch
    delta[row == 15, 1] = -pinch
    delta *= w[:, None]
    return x, np.array(faces), w, delta, row


def test_preserve_plateau_keeps_a_sharp_crease_without_flips():
    x, f, w, delta, row = _creased_patch()
    patch = SkinPatch(f, w, x, [0, 1, 0])
    legacy = patch.transfer(x, delta)
    assert legacy.tobytes() == patch.transfer(x, delta, preserve_plateau=False).tobytes()
    kept = patch.transfer(x, delta, preserve_plateau=True)
    assert kept.tobytes() == SkinPatch(f, w, x, [0, 1, 0], preserve_plateau=True).transfer(x, delta).tobytes()
    plateau = row >= 7
    error = lambda q: np.linalg.norm(q - delta, axis=1)[plateau].max()
    assert error(legacy) > 0.002
    assert error(kept) < 0.25 * error(legacy)

    def normals(p):
        a, b, c = p[f].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    for q in (legacy, kept):
        y = x.copy()
        y[:len(w)] += q
        rest = normals(x)
        ratio = (rest * normals(y)).sum(1) / (rest * rest).sum(1)
        assert ratio.min() >= 0.35 - 1e-9


def test_runner_skin_target_forwards_plateau_preservation():
    from nedo_hybrid.runner import _skin_target

    x, f, w, delta, _ = _creased_patch()
    n = len(w)
    tet = SimpleNamespace(skin_tets=np.arange(n)[:, None].repeat(4, 1), skin_weights=np.tile([1., 0, 0, 0], (n, 1)))
    base = x[None, :n].astype(np.float32)
    simulated = base + delta[None].astype(np.float32) / w[None, :, None].astype(np.float32)
    soft = SimpleNamespace(index=0, tet_result=tet, target_frames=base, target_weights=w)
    arrays = dict(soft_0_skin_triangles=f, soft_0_skin_rim=x[None, n:], soft_0_skin_axis=np.array([0., 1., 0.]))
    default = _skin_target(soft, simulated, arrays)
    kept = _skin_target(soft, simulated, arrays, preserve_plateau=True)
    pose = np.concatenate([base[0].astype(np.float64), x[n:]])
    expected = SkinPatch(f, w, pose, [0, 1, 0]).transfer(
        pose, (simulated[0] - base[0]).astype(np.float64) * w[:, None], preserve_plateau=True)
    np.testing.assert_allclose((kept - base)[0] * w[:, None], expected, atol=1e-7)
    assert np.abs(kept - default).max() > 1e-3


def test_decompose_rigid_motion_separates_drift_from_deformation():
    theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rest = np.array([[0.06 * np.cos(t), y, 0.06 * np.sin(t)] for y in np.linspace(-0.1, 0.1, 21) for t in theta])
    # A symmetric radial bulge has no rigid component, so recovery is exact.
    bulge = rest * [1., 0., 1.] / 0.06 * (0.002 * np.exp(-(rest[:, 1:2] / 0.03) ** 2))
    angle = math.radians(12)
    rotation = np.array([[math.cos(angle), math.sin(angle), 0], [-math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    centre = rest.mean(axis=0)
    current = (rest + bulge - centre) @ rotation + centre + [0.0, -0.005, 0.003]
    assert np.median((current - rest)[:, 1]) * 1000 < -4  # raw values show the drift
    result = decompose_rigid_motion(rest, current)
    np.testing.assert_allclose(result["translation_mm"], [0, -5, 3], atol=1e-9)
    assert result["rotation_deg"] == pytest.approx(12, abs=1e-9)
    np.testing.assert_allclose(result["derigid_positions_m"], rest + bulge, atol=1e-12)
    for bad in (rest[:2], np.outer(np.arange(4.), [1, 1, 1])):
        with pytest.raises(ValueError):
            decompose_rigid_motion(bad, bad)


# --- runner admission -------------------------------------------------------

@pytest.mark.parametrize("solver,kwargs,match", [
    ({"body_contact_surface_samples": True}, {"mock_solve": True}, "Surface-sample"),
    ({"body_contact_surface_samples": 1}, {"mock_solve": True}, "boolean"),
    ({"closeup_volume_mode": "anp"}, {"mock_solve": True}, "closeup_volume_mode"),
    ({"body_contact_surface_samples": True}, {"backend": True}, "Surface-sample"),
    ({"closeup_volume_bulk_pa": 1e5, "closeup_volume_mode": "nodal"}, {"backend": True}, "Nodal"),
])
def test_runner_rejects_unsupported_requests(tmp_path, solver, kwargs, match):
    from nedo_hybrid.manifest import save_job_npz, write_manifest
    from nedo_hybrid.runner import run_job_dir

    inbox = tmp_path / "inbox" / "anp_policy_job"
    inbox.mkdir(parents=True)
    save_job_npz(inbox / "job.npz", {"body_frames": np.zeros((1, 3, 3), dtype=np.float32)},
                 {"job_id": inbox.name, "solver": solver})
    write_manifest(inbox, ["job.npz"], job_id=inbox.name)
    (inbox / "ready.flag").write_text("ready", encoding="utf8")
    if kwargs.pop("backend", False):
        kwargs = {"resident_backend": SimpleNamespace(supports_closeup_volume_bulk=True),
                  "experimental_cpu_checkout": tmp_path, "execution_receipt": lambda: {}}
    with pytest.raises(ValueError, match=match):
        run_job_dir(inbox, tmp_path / "outbox", **kwargs)
    assert not (tmp_path / "outbox" / "done.flag").exists()


# --- RX 6650 XT native parity ---------------------------------------------

@pytest.fixture(scope="module")
def native():
    """Real native modules bound to the qualified adapter, unloaded afterwards."""
    if sys.platform != "win32" or torch is None:
        pytest.skip("Native parity needs Windows, Torch and the qualified RX 6650 XT")
    runtime = ROOT / "amd_opencl" / "runtime"
    names = ("opencl_resident_fp32", "arena", "native_force", "native_volume", "resident_contact_glue")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "path", [str(runtime / "resident_host"), str(runtime),
                                    str(runtime / "contact_grad_port"), *sys.path])
        for name in names:
            patch.delitem(sys.modules, name, raising=False)
        import arena
        import native_force
        import native_volume
        try:
            adapters = [(d, r) for d, r in arena.cl.devices()
                        if all(r.get(k) == v for k, v in arena.Arena.TARGET.items())]
        except (OSError, RuntimeError) as exc:
            pytest.skip(f"OpenCL enumeration unavailable: {exc}")
        if len(adapters) != 1:
            pytest.skip("No unique qualified RX 6650 XT OpenCL device with the pinned driver")
        try:
            yield SimpleNamespace(arena=arena, force=native_force, volume=native_volume, adapter=adapters[0])
        finally:
            for name in names:
                sys.modules.pop(name, None)


def _parity_case(seed):
    """Cloth grid plus two soft cages in solver FP32, and the CPU reference wrappers."""
    cloth, faces = _grid_cloth(5, 5, 0.02)
    a, ta = _cube_cage(np.array([0.0, 0.0, -0.15]))
    b, tb = _cube_cage(np.array([0.2, 0.0, -0.15]), size=0.08)
    nc = len(cloth)
    rest = np.concatenate([cloth, a, b]).astype(np.float32)
    tets = np.concatenate([ta + nc, tb + nc + 8]).astype(np.int32)
    model = SimpleNamespace(
        rest=torch.from_numpy(rest), tets=torch.from_numpy(tets), faces=torch.from_numpy(faces),
        config=SimpleNamespace(body_contact_radius=0.002, body_contact_stiffness=1000.),
        hybrid_info=SimpleNamespace(num_cloth_verts=nc, num_cloth_faces=len(faces),
                                    tet_cage_ids=torch.tensor([3] * 8 + [9] * 8)))
    rng = np.random.default_rng(seed)
    x = rest + (0.006 * (rng.random(rest.shape) - 0.5)).astype(np.float32)
    nodal = NodalVolumeEnergy(_ZeroEnergy(), model, 250_000.)
    surface = BodySurfaceContactEnergy(_ZeroEnergy(), model, query=_FixedPlanes(seed + 11))
    surface.update_planes(torch.from_numpy(x), None, None)
    return model, x, nodal, surface


def _run_stage(native, stage, x, base, *extra):
    ar = stage.a
    xb, bb, ob = (ar.reserve(f"io/{k}", x.nbytes) for k in ("x", "base", "out"))
    ar.write(xb, x.tobytes())
    ar.write(bb, base.tobytes())
    ar.write(stage.sticky, bytes(4))
    with ar.resident():
        stage.dispatch(xb, bb, ob, *extra)
    fault = int.from_bytes(ar.read(stage.sticky), "little")
    gradient, total = (np.frombuffer(ar.read(k), "<f4").reshape(x.shape).copy() for k in (stage.extra, ob))
    return fault, gradient, total


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rx6650xt_nodal_and_surface_kernels_match_cpu_bit_for_bit(native, seed):
    model, x, nodal, surface = _parity_case(seed)
    n = len(x)
    tets = model.tets.numpy().astype(np.int32)
    spec = native.volume.NodalVolumeSpec.from_model(
        model.rest.numpy(), tets, model.hybrid_info.num_cloth_verts, nodal.tets.numpy(),
        nodal.rest_node_volumes.numpy(), nodal.bulk_pa)
    base = np.random.default_rng(seed + 99).normal(size=(n, 3)).astype(np.float32)
    xt = torch.from_numpy(x)
    with native.arena.Arena(adapter=native.adapter) as ar:
        sticky = ar.reserve("sticky", 4)
        tet_buffer = ar.reserve("tets", tets.nbytes)
        ar.write(tet_buffer, tets.tobytes())
        stage = native.volume.NativeNodalVolume(ar, native.arena.Scalar, spec, tets, tet_buffer, n, sticky)
        fault, gradient, total = _run_stage(native, stage, x, base)
    expected = nodal.energy_gradient(xt)[1].numpy()
    assert fault == 0 and np.abs(expected).max() > 0
    assert gradient.tobytes() == expected.tobytes()
    assert total.tobytes() == (base + expected).tobytes()

    surface_spec = native.force.SurfaceContactSpec(surface.faces.numpy().astype(np.int32), 2)
    planes = (surface.plane_points.numpy(), surface.plane_normals.numpy())
    with native.arena.Arena(adapter=native.adapter) as ar:
        sticky = ar.reserve("sticky", 4)
        stage = native.force.NativeSurfaceContact(ar, native.arena.Scalar, surface_spec, n, sticky,
                                                  radius=0.002)
        stage.begin(planes)
        fault, gradient, total = _run_stage(native, stage, x, base, 1000.)
    expected = surface.energy_gradient(xt)[1].numpy()
    assert fault == 0 and np.abs(expected).max() > 0
    assert gradient.tobytes() == expected.tobytes()
    assert total.tobytes() == (base + expected).tobytes()


def _force_spec(native, model, nodal_spec, surface_spec, order):
    faces = model.faces.numpy().astype(np.int32)
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0).astype(np.int32)
    tets = model.tets.numpy().astype(np.int32)
    rest = model.rest.numpy()
    n = len(rest)
    p = rest[tets].astype(np.float64)
    dm = np.linalg.inv(np.stack([p[:, i] - p[:, 0] for i in (1, 2, 3)], axis=2)).astype(np.float32)
    volume = (np.linalg.det(p[:, 1:] - p[:, :1]) / 6).astype(np.float32)
    empty = lambda shape, dtype: np.empty(shape, dtype)
    return native.force.ForceSpec(
        n=n, mass=np.full(n, 0.01, np.float32), faces=faces, edges=edges,
        dm=np.broadcast_to(np.eye(2, dtype=np.float32), (len(faces), 2, 2)).copy(),
        area=np.full(len(faces), 2e-4, np.float32), hinges=empty((0, 4), np.int32), bw=empty(0, np.float32),
        tets=tets, tet_dm=dm, tet_vol=volume, stitch=empty((0, 3), np.int32), ratios=empty(0, np.float32),
        dt=1 / 300, gravity=9.81, cloth_mu=10., cloth_bulk=20., cloth_slope=1., tet_mu=2000., tet_lam=20000.,
        stitch_stiffness=0., body_radius=0.002, contact_radius=0.0015, body_stiffness=1000.,
        contact_stiffness=0., friction=0.3, contact_friction=0.3, epsilon=0.01 / 300, edge_epsilon=1e-5,
        elastic=False, order=order, nodal_volume=nodal_spec, surface_contact=surface_spec)


def test_rx6650xt_full_force_order_matches_cpu_composition(native):
    model, x, nodal, surface = _parity_case(4)
    n = len(x)
    nodal_spec = native.volume.NodalVolumeSpec.from_model(
        model.rest.numpy(), model.tets.numpy().astype(np.int32), model.hybrid_info.num_cloth_verts,
        nodal.tets.numpy(), nodal.rest_node_volumes.numpy(), nodal.bulk_pa)
    surface_spec = native.force.SurfaceContactSpec(surface.faces.numpy().astype(np.int32), 2)
    planes = (surface.plane_points.numpy(), surface.plane_normals.numpy())
    inertia = model.rest.numpy()
    catalogue = SimpleNamespace(counts=None, v_ids=None, f_ids=None, e_a=None, e_b=None)

    def evaluate(order, positions, plane_input=None, **specs):
        spec = _force_spec(native, model, specs.get("nodal"), specs.get("surface"), order)
        with native.arena.Arena(adapter=native.adapter) as ar:
            force = native.force.NativeForce(ar, native.arena.Scalar, spec, None, vc=0, ec=0, body_count=0)
            buffers = []
            for name, data in (("x", positions), ("inertia", inertia), ("previous", inertia)):
                buffers.append(ar.reserve("io/" + name, data.nbytes))
                ar.write(buffers[-1], data.tobytes())
            force.begin((), surface_planes=plane_input)
            with ar.resident():
                out = force.evaluate(*buffers, catalogue)
            result = np.frombuffer(ar.read(out), "<f4").reshape(n, 3).copy()
            force.check()
        return result

    base = evaluate((), x)
    combined = evaluate(("nodal_volume", "surface_contact"), x, planes,
                        nodal=nodal_spec, surface=surface_spec)
    xt = torch.from_numpy(x)
    # The CPU wrapper chain adds each correction into the physical gradient in this order.
    chain = BodySurfaceContactEnergy(nodal, model, query=surface.query)
    chain.base = NodalVolumeEnergy(SimpleNamespace(gradient=lambda *a, **k: torch.from_numpy(base.copy())),
                                   model, 250_000.)
    chain.plane_points, chain.plane_normals = surface.plane_points, surface.plane_normals
    assert combined.tobytes() == chain.gradient(xt).numpy().tobytes()
    assert not np.array_equal(combined, base)

    with pytest.raises(ValueError, match="ordered OpenCL force-stage"):
        evaluate(("surface_contact", "nodal_volume"), x, planes, nodal=nodal_spec, surface=surface_spec)
    inverted = x.copy()
    first = model.hybrid_info.num_cloth_verts
    inverted[first + 7] = inverted[first] - (inverted[first + 7] - inverted[first])
    with pytest.raises(FloatingPointError):
        nodal.energy_gradient(torch.from_numpy(inverted))
    with pytest.raises(FloatingPointError):
        evaluate(("nodal_volume",), inverted, nodal=nodal_spec)
    broken = x.copy()
    broken[0, 0] = np.nan
    with pytest.raises(FloatingPointError):
        evaluate(("surface_contact",), broken, planes, surface=surface_spec)

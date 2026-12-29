# SPDX-License-Identifier: Apache-2.0
import math
from types import SimpleNamespace

import pytest

try:
    import torch
except ImportError:
    torch = None

requires_torch = pytest.mark.skipif(torch is None, reason="Torch CPU runtime not installed in test environment")

from nedo_hybrid.cage_volume import (
    CageVolumeEnergy, attach_closeup_volume, parse_closeup_volume_bulk_pa,
    _validate_closed_connected_components,
)


def mesh(*, separate_groups=True):
    t0 = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                      dtype=torch.float64)
    rest = torch.cat([t0, t0 + torch.tensor([3., 5., 7.], dtype=t0.dtype)])
    tet = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    labels = torch.tensor([3] * 4 + ([9] if separate_groups else [3]) * 4)
    return SimpleNamespace(rest=rest, tets=tet,
                           hybrid_info=SimpleNamespace(num_cloth_verts=0, tet_cage_ids=labels))


class BaseEnergy:
    def __init__(self):
        self.calls = 0

    def gradient(self, x, *, out=None):
        self.calls += 1
        if out is not None:
            return out.fill_(42.)
        return torch.full_like(x, 42.)

    def evaluate(self, x, **kwargs):
        return x.new_tensor(2.), {"base": x.new_tensor(2.)}


@pytest.mark.parametrize("value", [0, 0.0, 250_000., 1_000_000])
def test_valid_pa(value):
    assert parse_closeup_volume_bulk_pa(value) == value


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -1, -float("inf"),
                                  1_000_001, "250000", None])
def test_reject_invalid_pa(value):
    with pytest.raises(ValueError):
        parse_closeup_volume_bulk_pa(value)


def test_disabled_no_mutation_no_model_no_wrapper():
    solver = SimpleNamespace(energy=object(), iteration_graph=object())
    before = dict(vars(solver))
    assert attach_closeup_volume(solver, 0) is solver
    assert vars(solver) == before


@requires_torch
def test_conservative_volume_gradient_is_work_derivative_and_isolated():
    model = mesh()
    energy = CageVolumeEnergy(BaseEnergy(), model, 250_000)
    assert energy.cage_ids.tolist() == [3, 9]
    assert energy.tet_cage_ids.tolist() == [0, 1]
    x = model.rest.clone()
    x[2, 1], x[3, 2] = .93, 1.04
    value, g = energy.energy_gradient(x)
    assert value > 0
    finite = torch.zeros_like(g)
    delta = 1e-6
    for i in range(len(x)):
        for j in range(3):
            lo, hi = x.clone(), x.clone()
            lo[i, j] -= delta
            hi[i, j] += delta
            finite[i, j] = (energy.energy_gradient(hi, gradient=False)[0] -
                            energy.energy_gradient(lo, gradient=False)[0]) / (2 * delta)
    torch.testing.assert_close(g, finite, atol=1e-5, rtol=1e-9)
    assert g[4:].abs().max() == 0
    assert g.sum(0).abs().max() < 1e-8
    assert torch.cross(x, g, dim=-1).sum(0).abs().max() < 1e-8
    e0, g0 = energy.energy_gradient(model.rest)
    assert e0 == 0 and g0.abs().max() == 0
    assert torch.all(energy.rest_cage_volumes > 0)
    assert energy.receipt()["contact_pipeline"] == "energy gradient before DAT"


@requires_torch
def test_preserve_base_buffer_and_energy_terms():
    model = mesh()
    base = BaseEnergy()
    solver = SimpleNamespace(model=model, energy=base, iteration_graph=object())
    assert attach_closeup_volume(solver, 1e5) is solver
    energy = solver.energy
    assert solver.iteration_graph is None
    x = model.rest.clone()
    x[2, 1] = .97
    out = torch.empty_like(x)
    got = energy.gradient(x, out=out)
    _, extra = energy.energy_gradient(x)
    assert got is out and base.calls == 1
    torch.testing.assert_close(got, 42. + extra)
    total, terms = energy.evaluate(x)
    assert terms["base"] == 2. and total == 2. + terms["closeup_cage_volume"]


@requires_torch
def test_disconnected_same_physical_cage_rejected():
    with pytest.raises(ValueError, match="face-connected"):
        CageVolumeEnergy(BaseEnergy(), mesh(separate_groups=False), 1e5)


@requires_torch
def test_positive_closed_face_connected_component():
    # Two positively oriented tets sharing one oppositely wound face.
    rest = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                         [0., 0., 1.], [0., 0., -1.]])
    tet = torch.tensor([[0, 1, 2, 3], [0, 2, 1, 4]])
    model = SimpleNamespace(rest=rest, tets=tet,
        hybrid_info=SimpleNamespace(num_cloth_verts=0, tet_cage_ids=torch.zeros(5, dtype=torch.long)))
    energy = CageVolumeEnergy(BaseEnergy(), model, 1e5)
    torch.testing.assert_close(energy.rest_cage_volumes, torch.tensor([1./3.], dtype=torch.float64))
    assert energy.energy_gradient(rest)[0] == 0


def test_repeated_vertices_bad_winding_and_nonmanifold_face_rejected():
    for bad, match in (
        ([[0, 0, 1, 2]], "repeated"),
        ([[0, 1, 2, 3], [0, 1, 2, 4]], "winding"),
        ([[0, 1, 2, 3], [0, 2, 1, 4], [0, 2, 1, 5]], "nonmanifold"),
    ):
        with pytest.raises(ValueError, match=match):
            _validate_closed_connected_components(bad, [0] * len(bad))


@requires_torch
def test_candidate_rejects_nonfinite_and_degenerate():
    model = mesh()
    energy = CageVolumeEnergy(BaseEnergy(), model, 1e5)
    for bad in (math.nan, math.inf, 0., -.1):
        x = model.rest.clone()
        x[1, 0] = bad
        with pytest.raises(FloatingPointError):
            energy.energy_gradient(x)


@requires_torch
def test_cross_domain_tets_and_bad_rest_volume_rejected():
    model = mesh()
    model.hybrid_info.tet_cage_ids[1] = 9
    with pytest.raises(ValueError, match="crosses"):
        CageVolumeEnergy(BaseEnergy(), model, 1e5)
    model = mesh()
    model.rest[1] = model.rest[0]
    with pytest.raises(ValueError, match="positive rest"):
        CageVolumeEnergy(BaseEnergy(), model, 1e5)


@requires_torch
def test_soft_only_parameter_cannot_create_cloth_only_volume():
    model = SimpleNamespace(tets=None)
    with pytest.raises(ValueError, match="requires a soft-body"):
        CageVolumeEnergy(BaseEnergy(), model, 250_000.)

@pytest.mark.parametrize("value,match", [(250000., "validated physical backend"), (True, "finite number")])
def test_signed_runner_rejects_nonzero_or_invalid_mock_job(tmp_path, value, match):
    import json
    import numpy as np
    from nedo_hybrid.manifest import save_job_npz, write_manifest
    from nedo_hybrid.runner import run_job_dir
    inbox = tmp_path / "inbox" / "volume_policy_job"
    outbox = tmp_path / "outbox"
    inbox.mkdir(parents=True)
    # The policy must reject before meshing or publishing any cloth/soft cache.
    config = {"job_id": inbox.name, "solver": {"closeup_volume_bulk_pa": value}}
    save_job_npz(inbox / "job.npz", {"body_frames": np.zeros((1, 3, 3), dtype=np.float32)}, config)
    write_manifest(inbox, ["job.npz"], job_id=inbox.name)
    (inbox / "ready.flag").write_text("ready", encoding="utf8")
    with pytest.raises(ValueError, match=match):
        run_job_dir(inbox, outbox, mock_solve=True)
    assert not (outbox / "done.flag").exists()
    assert json.loads((outbox / "status.json").read_text(encoding="utf8"))["state"] == "failed"

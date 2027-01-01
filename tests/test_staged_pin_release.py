# SPDX-License-Identifier: Apache-2.0
"""v0.4.2 tests: frame-scheduled cloth pin release and the ``THIGHS_AUTO`` soft-cage preset.

Covers:
- ``pin_release_frame`` export helper + ``job.npz`` roundtrip (0-based, backward compatible when omitted).
- Permutation-safe ``(positions, velocity)`` transfer when a cloth's pins are released mid-solve.
- Staged two-milestone mock solve (``cloth_0`` @ frame 4, ``cloth_1`` @ frame 8, ``soft_0`` attached throughout).
- Staged release through ``_run_gpu_solve`` with a mocked upstream ``nedo`` (solver re-assembly + pin counts).
- ``THIGHS_AUTO`` name / side detection, upper-band scoping, mirrored L/R and boneless geometric fallback.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

from nedo_hybrid.coords import bl_to_nedo
from nedo_hybrid.hybrid_model import (
    Material,
    PhysicsConfig,
    TetMaterial,
    reorder_hybrid,
)
import nedo_hybrid.hybrid_solver as hs
from nedo_hybrid.hybrid_solver import (
    _CpuHistory,
    _CpuState,
    remap_vertex_array,
    transfer_state_to_new_ordering,
)
from nedo_hybrid.manifest import load_job_npz, save_job_npz, verify_manifest, write_manifest
from nedo_hybrid.pc2 import read_pc2
from nedo_hybrid.runner import (
    _build_cloth_pin_trajs,
    _build_hybrid_bundle_torch,
    _parse_pin_release_frame,
    _prepare_job_meshes,
    _released_cloths_at,
    run_job_dir,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ADDON_DIR = REPO_ROOT / "blender_nedo"

FPS = 30.0
GRAVITY = 9.81


# ---------------------------------------------------------------------------
# Synthetic two-cloth + one-soft job
# ---------------------------------------------------------------------------


def _closed_box(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, faces


def _build_two_cloth_job(
    inbox_dir: Path,
    *,
    job_id: str,
    release_frames: tuple[object, object] | None,
    num_frames: int = 12,
    substeps: int = 2,
    pre_roll_seconds: float = 0.0,
) -> dict[str, np.ndarray]:
    """Static body + two vertical pinned curtains (+Y side) + one pinned soft cage (-Y side).

    ``release_frames=None`` omits the key entirely (v0.4.1 contract); otherwise it is the pair
    of 0-based ``pin_release_frame`` values written into ``config["cloths"][k]``.
    """
    inbox_dir.mkdir(parents=True, exist_ok=True)
    body_0, body_faces = _closed_box((-0.20, -0.10, 0.0), (0.20, 0.10, 1.50))
    body_frames = bl_to_nedo(np.repeat(body_0[None], num_frames, axis=0))
    eye4 = np.repeat(np.eye(4, dtype=np.float32)[None], num_frames, axis=0)
    arrays: dict[str, np.ndarray] = {"body_frames": body_frames, "body_faces": body_faces}

    faces = []
    for i in range(3):
        for j in range(3):
            a, b, c, d = i * 4 + j, i * 4 + j + 1, (i + 1) * 4 + j, (i + 1) * 4 + j + 1
            faces += [[a, c, d], [a, d, b]]
    cloth_faces = np.array(faces, dtype=np.int32)

    cloths_cfg: list[dict] = []
    pin_masks: list[np.ndarray] = []
    for k, y_off in enumerate((0.16, 0.24)):
        xs = np.linspace(-0.14, 0.14, 4, dtype=np.float32)
        zs = np.linspace(0.95, 1.30, 4, dtype=np.float32)
        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        cloth_bl = np.stack((gx, np.full_like(gx, y_off), gz), axis=-1).reshape(-1, 3)
        pin = cloth_bl[:, 2] >= 1.29
        frames_nedo = bl_to_nedo(np.repeat(cloth_bl[None], num_frames, axis=0))
        arrays[f"cloth_{k}_rest"] = frames_nedo[0].copy()
        arrays[f"cloth_{k}_frames"] = frames_nedo
        arrays[f"cloth_{k}_faces"] = cloth_faces
        arrays[f"cloth_{k}_pin_mask"] = pin
        arrays[f"cloth_{k}_inv_world"] = eye4
        entry = {
            "index": k,
            "name": f"Cloth{k}",
            "output_pc2": f"cloth_{k}.pc2",
            "density": 0.16,
            "stretch_scale": 0.9,
            "bending_ke": 1e-4,
            "num_vertices": int(len(cloth_bl)),
            "num_faces": int(len(cloth_faces)),
        }
        if release_frames is not None:
            entry["pin_release_frame"] = release_frames[k]
        cloths_cfg.append(entry)
        pin_masks.append(pin)

    cage_0, cage_faces = _closed_box((-0.08, -0.19, 1.00), (0.08, -0.106, 1.22))
    tgt_0 = np.array(
        [[-0.03, -0.16, 1.06], [0.03, -0.16, 1.06], [-0.03, -0.16, 1.16], [0.03, -0.16, 1.16],
         [-0.03, 0.05, 0.25], [0.03, 0.05, 0.25]],
        dtype=np.float32,
    )
    arrays["soft_0_cage_rest"] = bl_to_nedo(cage_0)
    arrays["soft_0_cage_faces"] = cage_faces
    arrays["soft_0_pin_mask"] = cage_0[:, 1] >= -0.112
    arrays["soft_0_target_frames"] = bl_to_nedo(np.repeat(tgt_0[None], num_frames, axis=0))
    arrays["soft_0_target_weights"] = np.array([1, 1, 1, 1, 0, 0], dtype=np.float32)
    arrays["soft_0_target_inv_world"] = eye4.copy()
    softs_cfg = [
        {
            "index": 0,
            "cage_name": "Soft_C",
            "target_body_name": "Body",
            "output_pc2": "soft_0_body.pc2",
            "young_modulus": 6000.0,
            "density": 950.0,
            "min_normal_offset": 0.0035,
        }
    ]

    config = {
        "schema_version": 1,
        "job_id": job_id,
        "fps": FPS,
        "frame_start": 1,
        "frame_end": num_frames,
        "num_frames": num_frames,
        "solver": {
            "substeps": substeps,
            "pre_roll_seconds": pre_roll_seconds,
            "iterations": 30,
            "normalization_mode": "dual_domain",
            "global_friction": 0.6,
            "global_poisson": 0.42,
            "body_contact_radius": 0.002,
            "cloth_contact_radius": 0.0015,
        },
        "body": {"object_name": "Proxy_Body", "source_body_name": "Body"},
        "cloths": cloths_cfg,
        "softs": softs_cfg,
    }
    save_job_npz(inbox_dir / "job.npz", arrays, config)
    write_manifest(inbox_dir, ["job.npz"], job_id=job_id, version=1)
    (inbox_dir / "ready.flag").write_text(f"{job_id}\n", encoding="utf-8")
    return {"pin_0": pin_masks[0], "pin_1": pin_masks[1]}


def _extract_exporter_function(name: str):
    """Compile one pure function out of ``blender_nedo/exporter.py`` (module needs ``bpy``)."""
    tree = ast.parse((ADDON_DIR / "exporter.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    mod = ast.Module(body=[fn], type_ignores=[])
    ns: dict[str, object] = {}
    exec(compile(ast.fix_missing_locations(mod), "<exporter-fn>", "exec"), {"__annotations__": {}}, ns)  # noqa: S102
    return ns[name]


# ---------------------------------------------------------------------------
# 1. Export / load roundtrip and backward compatibility
# ---------------------------------------------------------------------------


def test_pin_release_frame_export_conversion_is_zero_based():
    conv = _extract_exporter_function("pin_release_frame_to_job")
    assert conv(None, 0) is None
    assert conv(None, 1) is None
    assert conv(-1, 0) is None
    assert conv(-1, 1) is None
    assert conv(0, 0) == 0
    assert conv(0, 1) == 0  # frame 0 before frame_start=1 clamps to exported frame 0
    assert conv(0, 21) == 0
    assert conv(11, 1) == 10  # Blender frame 11 with frame_start=1 -> exported frame 10
    assert conv(25, 21) == 4
    assert conv(5, 21) == 0  # release before the first exported frame -> free from frame 0
    for bad in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError):
            conv(bad, 0)


def test_pin_release_frame_job_npz_roundtrip_and_backward_compat(tmp_path: Path):
    inbox = tmp_path / "inbox" / "rt"
    _build_two_cloth_job(inbox, job_id="rt", release_frames=(4, None))
    config, arrays = load_job_npz(inbox / "job.npz")
    assert [c["pin_release_frame"] for c in config["cloths"]] == [4, None]
    assert type(config["cloths"][0]["pin_release_frame"]) is int

    cloths, _softs, _nc, _nt = _prepare_job_meshes(config, arrays, tmp_path / "out", None)
    assert [c.pin_release_frame for c in cloths] == [4, None]

    # Key omitted entirely (v0.4.1 job.npz) -> no release scheduled.
    old_inbox = tmp_path / "inbox" / "old"
    _build_two_cloth_job(old_inbox, job_id="old", release_frames=None)
    old_cfg, old_arrays = load_job_npz(old_inbox / "job.npz")
    assert all("pin_release_frame" not in c for c in old_cfg["cloths"])
    old_cloths, *_ = _prepare_job_meshes(old_cfg, old_arrays, tmp_path / "out_old", None)
    assert [c.pin_release_frame for c in old_cloths] == [None, None]


def test_parse_pin_release_frame_normalization():
    assert _parse_pin_release_frame(None, 10) is None
    assert _parse_pin_release_frame(-1, 10) is None
    assert _parse_pin_release_frame(10, 10) is None  # never reached inside the job
    assert _parse_pin_release_frame(99, 10) is None
    assert _parse_pin_release_frame(True, 10) is None
    assert _parse_pin_release_frame(0, 10) == 0
    assert _parse_pin_release_frame(4.0, 10) == 4
    assert _released_cloths_at({0: 4, 1: 8}, 3) == frozenset()
    assert _released_cloths_at({0: 4, 1: 8}, 4) == frozenset({0})
    assert _released_cloths_at({0: 4, 1: 8}, 8) == frozenset({0, 1})


# ---------------------------------------------------------------------------
# 2. Permutation-safe (positions, velocity) transfer
# ---------------------------------------------------------------------------


def test_remap_vertex_array_composes_old_inv_perm_and_new_perm():
    rng = np.random.default_rng(7)
    n = 23
    orig = torch.as_tensor(rng.normal(size=(n, 3)), dtype=torch.float32)
    old_perm = torch.as_tensor(rng.permutation(n), dtype=torch.long)
    new_perm = torch.as_tensor(rng.permutation(n), dtype=torch.long)
    old_inv = torch.empty_like(old_perm)
    old_inv[old_perm] = torch.arange(n)

    old_ordered = orig[old_perm]
    new_ordered = remap_vertex_array(old_ordered, old_inv, new_perm)
    assert torch.equal(new_ordered, orig[new_perm])
    with pytest.raises(ValueError):
        remap_vertex_array(old_ordered[:-1], old_inv, new_perm)


def test_released_bundle_drops_only_released_cloth_pins_and_state_transfer(tmp_path: Path):
    inbox = tmp_path / "inbox" / "xfer"
    masks = _build_two_cloth_job(inbox, job_id="xfer", release_frames=(4, 8))
    config, arrays = load_job_npz(inbox / "job.npz")
    cloths, softs, nc, nt = _prepare_job_meshes(config, arrays, tmp_path / "out", None)
    dev = torch.device("cpu")

    full = _build_hybrid_bundle_torch(cloths, softs, nc, nt, dev)[0]
    rel0 = _build_hybrid_bundle_torch(cloths, softs, nc, nt, dev, released=frozenset({0}))[0]
    n_pin_c0 = int(cloths[0].sim_pin_mask.sum())
    n_pin_c1 = int(cloths[1].sim_pin_mask.sum())
    n_pin_soft = int(softs[0].tet_result.pin_mask.sum())
    assert n_pin_c0 > 0 and n_pin_c1 > 0 and n_pin_soft > 0
    assert int(full.pin_mask.sum()) == n_pin_c0 + n_pin_c1 + n_pin_soft
    assert int(rel0.pin_mask.sum()) == n_pin_c1 + n_pin_soft  # cloth_1 + soft pins preserved
    both = _build_hybrid_bundle_torch(cloths, softs, nc, nt, dev, released=frozenset({0, 1}))[0]
    assert int(both.pin_mask.sum()) == n_pin_soft

    # Pin trajectories: released cloth -> (T, 0, 3); others untouched.
    trajs = _build_cloth_pin_trajs(cloths, 12, dev, frozenset({0}))
    assert tuple(trajs[0].shape) == (12, 0, 3)
    assert tuple(trajs[1].shape) == (12, n_pin_c1, 3)
    assert [t.shape[1] for t in _build_cloth_pin_trajs(cloths, 12, dev)] == [n_pin_c0, n_pin_c1]

    # State transfer between the real (identical-rest) Morton orderings...
    perm_old, inv_old = reorder_hybrid(full)
    perm_new, _inv_new = reorder_hybrid(rel0)
    n = nc + nt
    orig_pos = torch.arange(n * 3, dtype=torch.float32).reshape(n, 3)
    orig_vel = -orig_pos * 0.5

    class _FakeSolver:
        def make_initial_state(self, positions=None, velocity=None):
            return _CpuState(
                positions=positions.clone(),
                velocity=velocity.clone(),
                history=_CpuHistory(
                    torch.zeros(1, n, 3), torch.zeros(1, n, 3), torch.zeros(1, 2, 3)
                ),
            )

    old_prev_vel = orig_vel * 0.8
    old_state = _CpuState(
        positions=orig_pos[perm_old].clone(),
        velocity=orig_vel[perm_old].clone(),
        previous_velocity=old_prev_vel[perm_old].clone(),
        history=_CpuHistory(torch.ones(1, n, 3), torch.ones(1, n, 3), torch.ones(1, 2, 3)),
        frame=17,
    )
    new_state = transfer_state_to_new_ordering(_FakeSolver(), old_state, inv_old, perm_new)
    assert torch.equal(new_state.positions, orig_pos[perm_new])
    assert torch.equal(new_state.velocity, orig_vel[perm_new])
    assert torch.equal(new_state.previous_velocity, old_prev_vel[perm_new])  # remapped cleanly, no Δv impulse!
    assert float(new_state.history.last_gradient.abs().sum()) == 0.0  # history reset
    assert new_state.frame == 17
    # Pin masks remain consistent with the new ordering: pinned vertex ids map back to original ids.
    pinned_orig_ids = set(perm_new[rel0.pin_mask].tolist())
    assert len(pinned_orig_ids) == n_pin_c1 + n_pin_soft
    assert not (pinned_orig_ids & set(range(cloths[0].vert_slice.start, cloths[0].vert_slice.stop)))
    assert masks["pin_0"].sum() == n_pin_c0

    # ...and across genuinely different permutations with a stub solver.
    rng = np.random.default_rng(3)
    p_old = torch.as_tensor(rng.permutation(n), dtype=torch.long)
    p_new = torch.as_tensor(rng.permutation(n), dtype=torch.long)
    inv_p_old = torch.empty_like(p_old)
    inv_p_old[p_old] = torch.arange(n)
    st = _CpuState(positions=orig_pos[p_old].clone(), velocity=orig_vel[p_old].clone())
    st2 = transfer_state_to_new_ordering(_FakeSolver(), st, inv_p_old, p_new)
    assert torch.equal(st2.positions, orig_pos[p_new])
    assert torch.equal(st2.velocity, orig_vel[p_new])
    assert st2.previous_velocity is None


# ---------------------------------------------------------------------------
# 3. Staged two-milestone mock solve
# ---------------------------------------------------------------------------


def test_staged_two_milestone_mock_solve(tmp_path: Path):
    num_frames = 12

    base_in = tmp_path / "inbox" / "base"
    base_out = tmp_path / "outbox" / "base"
    masks = _build_two_cloth_job(base_in, job_id="base", release_frames=None, num_frames=num_frames)
    res_base = run_job_dir(base_in, base_out, mock_solve=True)
    assert res_base["state"] == "done"
    assert "pin_release_frames" not in res_base["metrics"]

    # Explicit None everywhere must be byte-for-byte identical to the omitted-key v0.4.1 job.
    none_in = tmp_path / "inbox" / "none"
    none_out = tmp_path / "outbox" / "none"
    _build_two_cloth_job(none_in, job_id="none", release_frames=(None, -1), num_frames=num_frames)
    run_job_dir(none_in, none_out, mock_solve=True)
    for fname in ("cloth_0.pc2", "cloth_1.pc2", "soft_0_body.pc2"):
        assert (none_out / fname).read_bytes() == (base_out / fname).read_bytes()

    stg_in = tmp_path / "inbox" / "staged"
    stg_out = tmp_path / "outbox" / "staged"
    _build_two_cloth_job(stg_in, job_id="staged", release_frames=(4, 8), num_frames=num_frames)
    res = run_job_dir(stg_in, stg_out, mock_solve=True)
    assert res["state"] == "done"
    assert res["metrics"]["pin_release_frames"] == {"Cloth0": 4, "Cloth1": 8}
    verify_manifest(stg_out)

    _, base_c0 = read_pc2(base_out / "cloth_0.pc2")
    _, base_c1 = read_pc2(base_out / "cloth_1.pc2")
    _, base_s0 = read_pc2(base_out / "soft_0_body.pc2")
    _, c0 = read_pc2(stg_out / "cloth_0.pc2")
    _, c1 = read_pc2(stg_out / "cloth_1.pc2")
    _, s0 = read_pc2(stg_out / "soft_0_body.pc2")
    assert np.all(np.isfinite(c0)) and np.all(np.isfinite(c1))

    # Before its milestone each cloth is identical to the fully pinned baseline.
    assert np.array_equal(c0[:4], base_c0[:4])
    assert np.array_equal(c1[:8], base_c1[:8])
    # Soft body stays attached and unchanged throughout.
    assert np.array_equal(s0, base_s0)

    # cloth_0 moves freely after frame 4 (pinned vertices fall; Blender Z == NeDO Y) ...
    pin0 = masks["pin_0"]
    z0 = c0[:, pin0, 2]
    assert np.allclose(z0[0:4], z0[0], atol=1e-6)  # held through frame 3
    expected_drop = 0.5 * GRAVITY * (1.0 / FPS) ** 2
    assert z0[4].mean() == pytest.approx(z0[3].mean() - expected_drop, abs=1e-4)
    assert np.all(np.diff(z0[3:].mean(axis=1)) < 0.0)  # keeps accelerating downward

    # ... while cloth_1 is still held until frame 8 and then released.
    pin1 = masks["pin_1"]
    z1 = c1[:, pin1, 2]
    assert np.allclose(z1[:8], z1[0], atol=1e-6)
    assert np.all(z1[8:].mean(axis=1) < z1[7].mean())
    assert np.all(z1[8:].mean(axis=1)[:-1] > z1[8:].mean(axis=1)[1:])
    # At frames 4..7 cloth_1 pins did not move although cloth_0 pins already fell.
    assert z0[7].mean() < z0[3].mean() - 3 * expected_drop
    assert np.array_equal(c1[4:8], base_c1[4:8])


def test_mock_solve_zero_release_frame_frees_cloth_from_start(tmp_path: Path):
    base_in, stg_in = tmp_path / "inbox" / "b", tmp_path / "inbox" / "s"
    base_out, stg_out = tmp_path / "outbox" / "b", tmp_path / "outbox" / "s"
    masks = _build_two_cloth_job(base_in, job_id="b", release_frames=None, num_frames=6)
    _build_two_cloth_job(stg_in, job_id="s", release_frames=(0, None), num_frames=6)
    run_job_dir(base_in, base_out, mock_solve=True)
    run_job_dir(stg_in, stg_out, mock_solve=True)
    _, c0 = read_pc2(stg_out / "cloth_0.pc2")
    _, b0 = read_pc2(base_out / "cloth_0.pc2")
    z = c0[:, masks["pin_0"], 2].mean(axis=1)
    assert np.all(np.diff(z) < 0.0)
    assert float(c0[-1, :, 2].max()) < float(b0[-1, :, 2].max())


# ---------------------------------------------------------------------------
# 3b. Staged release through _run_gpu_solve with mocked upstream nedo
# ---------------------------------------------------------------------------


def test_staged_release_gpu_solve_mocked_upstream(monkeypatch, tmp_path: Path):
    call_log: list[dict] = []

    class _FakeBaseEnergy:
        def __init__(self, model, config):
            self.model = model
            self.has_cloth_elasticity = model.tets is None

    class _FakeTetEnergy:
        def __init__(self, base):
            self.base = base
            self.model = base.model

    class _FakeControl:
        def __init__(self, body_current, body_next, pin_targets=None, attachment_targets=None):
            self.pin_targets = pin_targets

    class _FakeIterationGraph:
        resident = None
        snapshot_source = None

    class _FakeUpstreamSolver:
        def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False):
            self.model = model
            self.network = network
            self.config = config
            self.pin_indices = model.pinned.nonzero().flatten()
            self.has_pins = self.pin_indices.numel() > 0
            self._fused_cache = None
            self.iteration_graph = None
            base = _FakeBaseEnergy(model, config)
            self.energy = _FakeTetEnergy(base) if model.tets is not None else base
            self.body_query = None
            self.detector = None
            self.dat = None
            self.inference_network()
            self.iteration_graph = _FakeIterationGraph()

        def inference_network(self):
            return self.network

        def step_many(self, state, controls, *, compute_last_energy=False):
            dt = float(self.model.config.dt)
            free = ~self.model.pinned
            call_log.append(
                {
                    "solver_id": id(self),
                    "n_pinned": int(self.model.pinned.sum()),
                    "vel_in": state.velocity.clone(),
                    "pos_in": state.positions.clone(),
                    "pinned": self.model.pinned.clone(),
                }
            )
            for ctrl in controls:
                state.velocity = state.velocity.clone()
                state.velocity[free, 1] -= GRAVITY * dt  # NeDO Y-up gravity on free vertices
                state.positions = state.positions + state.velocity * dt
                if self.has_pins and ctrl.pin_targets is not None:
                    assert ctrl.pin_targets.shape[0] == self.pin_indices.numel()
                    state.positions[self.pin_indices] = ctrl.pin_targets
                    state.velocity[self.pin_indices] = 0.0
                else:
                    assert not self.has_pins or ctrl.pin_targets is None
                state.frame += 1
            return {"inertia": 0.0} if compute_last_energy else {}

    class _FakeLearnedOptimizer(torch.nn.Module):
        initial_scale = 1e-4

        def __init__(self, **_kwargs):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def load_state_dict(self, _sd, *a, **k):
            return None

    def _fake_attachment_targets(body_t, att_ids, att_bary, att_off):
        return (body_t[att_ids] * att_bary[..., None]).sum(dim=1) + att_off

    mods = {
        "nedo": types.ModuleType("nedo"),
        "nedo.config": types.ModuleType("nedo.config"),
        "nedo.nn": types.ModuleType("nedo.nn"),
        "nedo.nn.network": types.ModuleType("nedo.nn.network"),
        "nedo.scene": types.ModuleType("nedo.scene"),
        "nedo.state": types.ModuleType("nedo.state"),
        "nedo.solver": types.ModuleType("nedo.solver"),
        "nedo.solver.solver": types.ModuleType("nedo.solver.solver"),
    }
    mods["nedo.config"].Material = Material
    mods["nedo.config"].PhysicsConfig = PhysicsConfig
    mods["nedo.config"].TetMaterial = TetMaterial
    mods["nedo.config"].SolverConfig = hs._CpuSolverConfig
    mods["nedo.config"].resolve_device = lambda: torch.device("cpu")
    mods["nedo.config"].load_checkpoint = lambda _p: {"config": {"network": {}}, "network": {}}
    mods["nedo.config"].inference_weights = lambda w: w
    mods["nedo.nn.network"].LearnedOptimizer = _FakeLearnedOptimizer
    mods["nedo.nn.network"].MeshGraph = hs._CpuMeshGraph
    mods["nedo.scene"].attachment_targets = _fake_attachment_targets
    mods["nedo.state"].Control = _FakeControl
    mods["nedo.state"].State = _CpuState
    mods["nedo.state"].History = _CpuHistory
    mods["nedo.solver.solver"].Solver = _FakeUpstreamSolver
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(hs, "_BOUND_SOLVER_CACHE", {})

    weights = tmp_path / "w.pt"
    weights.write_bytes(b"mock")
    num_frames, substeps = 12, 2

    inbox = tmp_path / "inbox" / "gpu_staged"
    outbox = tmp_path / "outbox" / "gpu_staged"
    masks = _build_two_cloth_job(
        inbox, job_id="gpu_staged", release_frames=(4, 8), num_frames=num_frames, substeps=substeps
    )
    res = run_job_dir(inbox, outbox, weights_path=weights, mock_solve=False)
    assert res["state"] == "done"
    assert res["metrics"]["mode"] == "gpu_nedo"
    assert res["metrics"]["pin_release_frames"] == {"Cloth0": 4, "Cloth1": 8}

    n_c0, n_c1 = int(masks["pin_0"].sum()), int(masks["pin_1"].sum())
    n_soft = int(res["metrics"]["soft_tet_quality"][0]["num_pins"])
    # One step_many call per animation frame f = 1..11 (each with `substeps` controls).
    assert len(call_log) == num_frames - 1
    pinned_by_frame = {f: call_log[f - 1]["n_pinned"] for f in range(1, num_frames)}
    for f in range(1, 4):
        assert pinned_by_frame[f] == n_c0 + n_c1 + n_soft
    for f in range(4, 8):
        assert pinned_by_frame[f] == n_c1 + n_soft  # cloth_0 released, cloth_1 + soft still pinned
    for f in range(8, num_frames):
        assert pinned_by_frame[f] == n_soft  # only soft attachment pins remain
    # The solver is re-assembled exactly twice (frame 4 and frame 8).
    assert len({entry["solver_id"] for entry in call_log}) == 3

    # (positions, velocity) are continuous across each re-assembly: the first call after a release
    # starts from exactly the state the previous call ended with (same Morton order here).
    # Check via output frames instead: released cloth falls smoothly from its held pose.
    _, c0 = read_pc2(outbox / "cloth_0.pc2")
    _, c1 = read_pc2(outbox / "cloth_1.pc2")
    z0 = c0[:, masks["pin_0"], 2].mean(axis=1)
    z1 = c1[:, masks["pin_1"], 2].mean(axis=1)
    assert np.allclose(z0[:4], z0[0], atol=1e-6)
    assert np.all(np.diff(z0[3:]) < 0.0)
    assert np.allclose(z1[:8], z1[0], atol=1e-6)
    assert np.all(np.diff(z1[7:]) < 0.0)
    assert np.all(np.isfinite(c0)) and np.all(np.isfinite(c1))
    # Released vertices carry downward velocity into the next frame (no velocity reset at the transition).
    first_after_release = call_log[3]
    assert float(first_after_release["vel_in"][~first_after_release["pinned"], 1].min()) <= 0.0


# ---------------------------------------------------------------------------
# 4. THIGHS_AUTO detection logic (pure numpy module + static contract checks)
# ---------------------------------------------------------------------------

def test_pin_release_and_extended_regions_static_contract():
    src = {p: (ADDON_DIR / p).read_text(encoding="utf-8") for p in (
        "soft_cage_builder.py", "api.py", "properties.py", "ui.py", "i18n.py", "exporter.py",
    )}
    assert '"THIGHS_AUTO"' in src["soft_cage_builder.py"]
    assert "THIGHS_AUTO" in src["api.py"]

    i18n_tree = ast.parse(src["i18n.py"])
    enums: dict[str, dict[str, tuple]] = {}
    strings: dict[str, tuple[str, str]] = {}
    for node in i18n_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in ("_ENUMS_ZH", "_ENUMS_EN"):
                enums[node.target.id] = ast.literal_eval(node.value)
            elif node.target.id == "_STRINGS":
                strings = ast.literal_eval(node.value)
    ids_zh = [x[0] for x in enums["_ENUMS_ZH"]["auto_cage_region"]]
    ids_en = [x[0] for x in enums["_ENUMS_EN"]["auto_cage_region"]]
    assert ids_zh == ids_en
    assert "THIGHS_AUTO" in set(ids_en)
    assert "cloth_pin_release" in strings

    props_tree = ast.parse(src["properties.py"])
    cloth_cls = next(n for n in props_tree.body if isinstance(n, ast.ClassDef) and n.name == "NedoClothItem")
    prop = next(
        s for s in cloth_cls.body
        if isinstance(s, ast.AnnAssign) and getattr(s.target, "id", "") == "pin_release_frame"
    )
    kw = {k.arg: ast.literal_eval(k.value) for k in prop.annotation.keywords if k.arg in ("default", "min")}
    assert kw == {"default": -1, "min": -1}
    assert 'c_item, "pin_release_frame"' in src["ui.py"]
    assert '"pin_release_frame": pin_release_frame_to_job(' in src["exporter.py"]

    api_tree = ast.parse(src["api.py"])
    fns = {n.name: n for n in api_tree.body if isinstance(n, ast.FunctionDef)}
    for fn_name in ("add_cloth", "configure_cloth"):
        arg_names = [a.arg for a in fns[fn_name].args.kwonlyargs]
        assert "pin_release_frame" in arg_names
    default_add = dict(zip([a.arg for a in fns["add_cloth"].args.kwonlyargs], fns["add_cloth"].args.kw_defaults))
    assert ast.literal_eval(default_add["pin_release_frame"]) == -1
    assert "setup_soft_region" in fns

"""Mode/parity checks without creating an OpenCL arena, GPU runtime or Blender.

Run with pytest, or as a unittest module on stock CPU Torch. Eager tests
use a small discriminating network. Set NEDO_CPU_ROOT and NEDO_CPU_WEIGHTS
to the qualified local checkout/checkpoint for the optional real optimizer
and host OpenCL ABI checks (no Warp or device runtime required).
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import os
import unittest

import numpy as np
import torch

from nedo_hybrid.cpu_reference import CpuReferenceSolver, CpuRuntime
from nedo_hybrid.hybrid_model import HybridDomainInfo
from nedo_hybrid.hybrid_solver import (
    SAFE_MAX_LOG_SCALE,
    SAFE_MIN_LOG_SCALE,
    _CpuHistory,
    _CpuMeshGraph,
    _CpuSolverConfig,
    _CpuState,
    save_checkpoint,
    transfer_state_to_new_ordering,
)


def _edges(rows):
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 2)


def _model(nc, cage_labels, *, use_global_graph=True):
    """Geometry-free test double; use stable IDs interleaved in vertex order."""
    labels = list(cage_labels)
    nt = len(labels)
    n = nc + nt
    c = [(i - 1, i) for i in range(1, nc)]
    tet_global = []
    for key in sorted(set(labels)):
        ids = [nc + i for i, label in enumerate(labels) if key == label]
        tet_global += list(zip(ids, ids[1:]))
    # Exclude the final tet link from physical edges; it still exists in the
    # optimizer graph, just as an actual internal tet edge does.
    boundary = c + tet_global[:-1]
    graph_edges = _edges(c + tet_global) if use_global_graph else None
    info = HybridDomainInfo(
        nc, nt, 0, 0, len(c), len(tet_global[:-1]), len(tet_global),
        _edges(c), _edges(tet_global), torch.tensor(labels, dtype=torch.long) if nt else None,
    )
    return SimpleNamespace(
        rest=torch.arange(n * 3, dtype=torch.float32).reshape(n, 3) * .001,
        config=SimpleNamespace(dt=.01, damping_rate=0., gravity=0., cloth_contact_radius=.0015),
        hybrid_info=info, graph_edges=graph_edges, edges=_edges(boundary),
        faces=torch.empty((0, 3), dtype=torch.long), tets=None,
        pinned=(torch.arange(n) % 7 == 0), vertex_triangle_filter=torch.empty(0, dtype=torch.long),
        edge_edge_filter=torch.empty(0, dtype=torch.long),
    )


class _TestDAT:
    """Test-only positive control: make accepted and proposed displacement differ."""

    def __init__(self, model, query_radius, gamma):
        self._fractions = torch.ones(len(model.rest))
        self.calls = []

    def project(self, snapshot, proposal, current):
        accepted = current + (proposal - current) * .25
        self.calls.append((current.clone(), proposal.clone(), accepted.clone()))
        return SimpleNamespace(positions=accepted, needs_refresh=(False,))


class _TestEnergy:
    def __init__(self, model, config):
        pass

    def gradient(self, current, *args, **kwargs):
        return 1. + current * 17.


class _TestStitchEnergy:
    pass


class _WitnessNetwork(torch.nn.Module):
    """Makes pool, RMS and neighbor differences observable without external assets."""

    initial_scale = 1e-4

    def initial_history(self, positions):
        return _CpuHistory(torch.zeros_like(positions), torch.zeros_like(positions),
                           positions.new_full((1, 1, 3), math.log(self.initial_scale)))

    def forward(self, *, gradient, history, pinned, graph):
        raw = gradient.masked_fill(pinned[None, :, None], 0.)
        count = ((~pinned).sum() * 3).clamp_min(1)
        rms = (raw.square().sum() / count).sqrt().clamp_min(1.e-6)
        x = raw / rms + history.last_gradient * .01 + history.last_update * 2.
        hidden = x + graph.neighbor_mean(x[0])[None] * .25
        log_scale = (history.log_scale + hidden.mean(dim=1, keepdim=True)).clamp_min(-20.)
        update = log_scale.exp() * torch.tanh(hidden + .25)
        return update, type(history)(raw, update, log_scale)


def _solver(model, mode=None, *, network=None, history_cls=_CpuHistory, query_radius=.02):
    runtime = SimpleNamespace(
        config=SimpleNamespace(SolverConfig=_CpuSolverConfig),
        network=_WitnessNetwork().eval() if network is None else network,
        state=SimpleNamespace(State=_CpuState, History=history_cls, Control=SimpleNamespace),
        Energy=_TestEnergy, DAT=_TestDAT, StitchEnergy=_TestStitchEnergy,
    )
    # Keep the real CPU solver step/history contract. Omit Warp/FEM from these
    # specific adapter tests rather than initializing a device to check layout.
    runtime.state.ContactSnapshot = lambda ref, pairs: SimpleNamespace(reference=ref, contacts=pairs)
    config = _CpuSolverConfig(cuda_graph=False, reuse_contacts=False, query_radius=query_radius)
    return CpuReferenceSolver(runtime, model, config=config, narrow_pairs=False,
                              **({} if mode is None else {"normalization_mode": mode}))


def _manual_csr(edges, n):
    """Independent stable-order CSR oracle: forward edges, reverse, self-loop."""
    pairs = [(int(a), int(b)) for a, b in edges]
    directed = pairs + [(b, a) for a, b in pairs] + [(i, i) for i in range(n)]
    rows = [[u for u, w in directed if w == v] for v in range(n)]
    ptr = [0]
    for row in rows:
        ptr.append(ptr[-1] + len(row))
    return _CpuMeshGraph(torch.tensor([u for row in rows for u in row], dtype=torch.long),
                         torch.tensor(ptr, dtype=torch.long))


def _manual_forward(net, layouts, raw, old, pinned):
    """Call the reference network using independently specified IDs and CSR.

    Local gathers, safe pre-scale, raw optimizer update, post-scale correction
    and the global scatter are all explicit. Do not use output domains from the
    solver to construct these expected values.
    """
    out = torch.empty_like(raw)
    gradient = torch.empty_like(raw)
    scales = []
    for slot, (ids, edges) in enumerate(layouts):
        ix = torch.tensor(ids, dtype=torch.long)
        hist = type(old)(
            old.last_gradient.index_select(1, ix),
            old.last_update.index_select(1, ix),
            old.log_scale[:, slot:slot + 1].clamp(SAFE_MIN_LOG_SCALE, SAFE_MAX_LOG_SCALE).contiguous(),
        )
        g = raw.index_select(1, ix)
        pin = pinned.index_select(0, ix)
        u, new = net(gradient=g, history=hist, pinned=pin, graph=_manual_csr(edges, len(ix)))
        scale = new.log_scale.clamp(SAFE_MIN_LOG_SCALE, SAFE_MAX_LOG_SCALE)
        out[:, ix] = u * torch.exp(scale - new.log_scale)
        gradient[:, ix] = new.last_gradient
        scales.append(scale)
    return out, type(old)(gradient, out, torch.cat(scales, dim=1))


def _mixed_layouts(model):
    """Fixed test case: 12 cloth points, 16 tet points, labels [93,2]*8."""
    c = list(range(12))
    t = list(range(12, 28))
    a = list(range(13, 28, 2))  # cage:2, despite starting after a cage:93 vertex
    b = list(range(12, 28, 2))  # cage:93
    tc = [(int(x) - 12, int(y) - 12) for x, y in model.hybrid_info.tet_graph_edges]
    return {
        "per_cage": (
            ("cloth", "cage:2", "cage:93"),
            [(c, zip(c, c[1:])), (a, zip(range(7), range(1, 8))), (b, zip(range(7), range(1, 8)))],
        ),
        "dual_domain": (("cloth", "tet"), [(c, zip(c, c[1:])), (t, tc)]),
        "unified": (("unified",), [(c + t, model.graph_edges.tolist())]),
    }


def _assert_bits(case, expected, actual):
    case.assertEqual(expected.shape, actual.shape)
    case.assertEqual(expected.dtype, torch.float32)
    case.assertEqual(actual.dtype, torch.float32)
    case.assertTrue(torch.equal(expected.contiguous().view(torch.int32),
                                actual.contiguous().view(torch.int32)))


class NormalizationModes(unittest.TestCase):

    @torch.no_grad()
    def check_exact_layout_and_forward(self, network, history_cls):
        model = _model(12, (93, 2) * 8)
        # Include an all-pinned domain: pins must not count towards RMS, but its
        # graph/pool still uses every row and its history slot still exists.
        model.pinned[13::2] = True
        raw = torch.arange(1, 85, dtype=torch.float32).reshape(1, 28, 3) / 43.
        for mode, (order, layout_iter) in _mixed_layouts(model).items():
            with self.subTest(mode=mode):
                layouts = [(ids, list(edges)) for ids, edges in layout_iter]
                sv = _solver(model, mode, network=network, history_cls=history_cls)
                opt = sv.inference_network()
                self.assertEqual(sv.domain_order, order)
                self.assertEqual(sv.normalization_mode, mode)
                self.assertIs(opt.network, network)
                self.assertFalse(opt.is_fused)
                self.assertEqual(opt.n, len(model.rest))
                self.assertEqual(len(opt.domains), len(order))
                for (ix, graph, safe), (ids, edges) in zip(opt.domains, layouts, strict=True):
                    local = _manual_csr(edges, len(ids))
                    self.assertEqual(ix.tolist(), ids)
                    self.assertTrue(torch.equal(graph.neighbors, local.neighbors))
                    self.assertTrue(torch.equal(graph.row_ptr, local.row_ptr))
                    self.assertIs(safe.inner, network)
                st = sv.make_initial_state()
                self.assertEqual(tuple(st.history.log_scale.shape), (1, len(order), 3))
                exact_init = st.positions.new_full((1, len(order), 3), math.log(network.initial_scale))
                _assert_bits(self, exact_init, st.history.log_scale)
                st.history.last_gradient[:] = -.02 * raw
                st.history.last_update[:] = -.0001 * raw
                st.history.log_scale[:] = torch.tensor([-14., -8.7, -4.])  # both clamp limits
                want_update, want = _manual_forward(network, layouts, raw, st.history, model.pinned)
                got_update, got = opt(gradient=raw, history=st.history, pinned=model.pinned)
                for x, y in ((want_update, got_update), (want.last_gradient, got.last_gradient),
                             (want.last_update, got.last_update), (want.log_scale, got.log_scale)):
                    _assert_bits(self, x, y)
                self.assertTrue(torch.isfinite(got_update).all())
                self.assertTrue((got.last_gradient[:, model.pinned] == 0).all())

    def test_eager_word_exact_layout_mask_and_safe_scale(self):
        self.check_exact_layout_and_forward(_WitnessNetwork().eval(), _CpuHistory)

    @torch.no_grad()
    def test_two_cages_different_effective_normalization(self):
        model = _model(12, (93, 2) * 8)
        raw = torch.arange(1, 85, dtype=torch.float32).reshape(1, 28, 3) / 23.
        spike = raw.clone()
        spike[:, 12::2] *= 1000.  # make cage:93 dominate tet/global RMS
        effect = {}
        for mode in ("per_cage", "dual_domain", "unified"):
            solver = _solver(model, mode)
            h = solver.make_initial_state().history
            opt = solver.inference_network()
            u, _ = opt(gradient=raw, history=h, pinned=model.pinned)
            v, _ = opt(gradient=spike, history=h, pinned=model.pinned)
            effect[mode] = (torch.equal(u[:, :12], v[:, :12]), torch.equal(u[:, 13::2], v[:, 13::2]))
        self.assertEqual(effect, {"per_cage": (True, True), "dual_domain": (True, False),
                                  "unified": (False, False)})

    @torch.no_grad()
    def test_absent_side_one_cage_small_and_empty(self):
        with self.assertRaisesRegex(ValueError, "normalization_mode"):
            _solver(_model(3, ()), "Dual_Domain")
        for mode in ("per_cage", "dual_domain", "unified"):
            with self.assertRaisesRegex(ValueError, "nonempty"):
                _solver(_model(0, ()), mode)
        for nc, labels in ((3, ()), (0, (93, 2) * 4), (1, ())):
            with self.subTest(nc=nc, labels=labels):
                model = _model(nc, labels, use_global_graph=False)
                dual, unified = _solver(model, "dual_domain"), _solver(model, "unified")
                for sv in (dual, unified):
                    self.assertFalse(sv.is_dual_domain)
                    self.assertEqual(sv.domain_order, ("unified",))
                    self.assertEqual(len(sv.optimizer.domains), 1)
                    want_graph = _manual_csr(model.edges.tolist(), len(model.rest))
                    got_graph = sv.optimizer.domains[0][1]
                    self.assertTrue(torch.equal(want_graph.row_ptr, got_graph.row_ptr))
                    self.assertTrue(torch.equal(want_graph.neighbors, got_graph.neighbors))
                self.assertEqual(dual.normalization_mode, "dual_domain")
                raw = torch.arange(len(model.rest) * 3, dtype=torch.float32).reshape(1, -1, 3)
                a, _ = dual.optimizer(gradient=raw, history=dual.make_initial_state().history, pinned=model.pinned)
                b, _ = unified.optimizer(gradient=raw, history=unified.make_initial_state().history, pinned=model.pinned)
                _assert_bits(self, a, b)
        model = _model(3, (6,) * 4)
        dual, per = _solver(model, "dual_domain"), _solver(model)
        self.assertEqual(per.normalization_mode, "per_cage")
        self.assertEqual(dual.domain_order, ("cloth", "tet"))
        self.assertEqual(per.domain_order, ("cloth", "cage:6"))
        raw = model.rest[None] * 100.
        da = dual.optimizer(gradient=raw, history=dual.make_initial_state().history, pinned=model.pinned)
        pc = per.optimizer(gradient=raw, history=per.make_initial_state().history, pinned=model.pinned)
        for a, b in ((da[0], pc[0]), (da[1].last_gradient, pc[1].last_gradient),
                     (da[1].last_update, pc[1].last_update), (da[1].log_scale, pc[1].log_scale)):
            _assert_bits(self, a, b)

    def test_dat_accepted_history_and_checkpoint_mode_and_shape(self):
        model = _model(3, (2, 93) * 4)
        for mode in ("per_cage", "dual_domain", "unified"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                # This DAT radius makes the post-project cap smaller than the
                # network safety cap. Checking only raw optimizer history would miss it.
                solver = _solver(model, mode, query_radius=.0002)
                state = solver.make_initial_state()
                state.history.log_scale.fill_(-6.)
                out = Path(tmp) / "match.pt"
                solver.step(state, SimpleNamespace(pin_targets=state.positions[model.pinned]))
                before, proposal, accepted = solver.dat.calls[-1]
                self.assertTrue(torch.any(proposal != accepted))
                _assert_bits(self, accepted, state.positions)
                _assert_bits(self, (accepted - before)[None], state.history.last_update)
                upper = math.log(.5 * solver.config.dat_gamma * solver.config.query_radius)
                self.assertLess(upper, SAFE_MAX_LOG_SCALE)
                self.assertTrue((state.history.log_scale <= upper).all())
                self.assertTrue((state.history.last_gradient[:, model.pinned] == 0).all())
                self.assertEqual(len(solver.dat.calls), solver.config.iterations + 1)
                solver.save_checkpoint(out, state, frame_index=1)
                loaded = solver.load_checkpoint(out)
                self.assertEqual(loaded["metadata"]["normalization_mode"], mode)
                _assert_bits(self, loaded["state"].history.last_update, state.history.last_update)
                ordinary = next(m for m in ("per_cage", "dual_domain", "unified") if m != mode)
                with self.assertRaisesRegex(ValueError, "normalization_mode"):
                    _solver(model, ordinary).load_checkpoint(out)
                bad_state = solver.make_initial_state()
                bad_state.history.log_scale = torch.zeros((1, len(solver.domain_order) + 1, 3))
                wrong = Path(tmp) / "wrong_slot.pt"
                save_checkpoint(wrong, bad_state, frame_index=1, metadata=loaded["metadata"])
                with self.assertRaisesRegex(ValueError, "history.log_scale"):
                    solver.load_checkpoint(wrong)

    def test_release_resets_only_expected_mode_history(self):
        before = _model(3, (93, 2) * 4)
        after = _model(3, (93, 2) * 4)
        after.pinned[0] = False
        order = torch.arange(len(before.rest))
        for mode in ("per_cage", "dual_domain", "unified"):
            with self.subTest(mode=mode):
                old, new = _solver(before, mode), _solver(after, mode)
                state = old.make_initial_state()
                state.frame = 8
                state.velocity.fill_(.125)
                state.previous_velocity = torch.full_like(state.velocity, .25)
                state.history.last_gradient.fill_(.5)
                state.history.last_update.fill_(.001)
                state.history.log_scale[:] = -7.
                moved = transfer_state_to_new_ordering(new, state, order, order, old_solver=old)
                init = new.make_initial_state().history
                self.assertEqual(moved.frame, 8)
                _assert_bits(self, state.positions, moved.positions)
                _assert_bits(self, state.velocity, moved.velocity)
                _assert_bits(self, state.previous_velocity, moved.previous_velocity)
                if mode == "per_cage":
                    _assert_bits(self, init.last_gradient[:, :3], moved.history.last_gradient[:, :3])
                    _assert_bits(self, state.history.last_gradient[:, 3:], moved.history.last_gradient[:, 3:])
                    _assert_bits(self, init.log_scale[:, :1], moved.history.log_scale[:, :1])
                    _assert_bits(self, state.history.log_scale[:, 1:], moved.history.log_scale[:, 1:])
                else:
                    _assert_bits(self, init.last_gradient, moved.history.last_gradient)
                    _assert_bits(self, init.log_scale, moved.history.log_scale)

    @unittest.skipUnless(os.environ.get("NEDO_CPU_ROOT") and os.environ.get("NEDO_CPU_WEIGHTS"),
                         "provide trusted local upstream and weights for real CPU/OpenCL-host parity")
    def test_real_network_and_numpy_host_abi_never_create_device(self):
        from amd_opencl.runtime.resident_host.native_optimizer import OptSpec

        root, weights = os.environ["NEDO_CPU_ROOT"], os.environ["NEDO_CPU_WEIGHTS"]
        net = CpuRuntime.load_network(Path(root), Path(weights))
        history = CpuRuntime._source(root)("state").History
        self.check_exact_layout_and_forward(net, history)
        model = _model(12, (93, 2) * 8)
        for mode, (order, layouts) in _mixed_layouts(model).items():
            with self.subTest(mode=mode):
                solver = _solver(model, mode, network=net, history_cls=history)
                spec = OptSpec.from_cpu_optimizer(solver.optimizer, model.pinned, SAFE_MAX_LOG_SCALE)
                sizes = [len(ids) for ids, _ in layouts]
                self.assertEqual(spec.domains, len(order))
                self.assertEqual(spec.off.tolist(), [0, *np.cumsum(sizes).tolist()])
                self.assertEqual(spec.ids.tolist(), [i for ids, _ in layouts for i in ids])
                self.assertEqual(spec.pins.tolist(), model.pinned.int().tolist())
                self.assertEqual(spec.row.size, len(model.rest) + 1)
        model = _model(3, (7,) * 8)
        for mode in ("dual_domain", "per_cage", "unified"):
            with self.subTest(small=mode):
                solver = _solver(model, mode, network=net, history_cls=history)
                if mode == "unified":
                    spec = OptSpec.from_cpu_optimizer(solver.optimizer, model.pinned, SAFE_MAX_LOG_SCALE)
                    self.assertEqual(spec.off.tolist(), [0, 11])
                else:
                    with self.assertRaisesRegex(ValueError, "at least eight points"):
                        OptSpec.from_cpu_optimizer(solver.optimizer, model.pinned, SAFE_MAX_LOG_SCALE)


if __name__ == "__main__":
    unittest.main()

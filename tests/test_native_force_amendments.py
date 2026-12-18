# SPDX-License-Identifier: Apache-2.0
"""Force amendment layout, boundary traffic, and the actual Torch CPU oracle.

Uses a substitute arena, never OpenCL or Blender. To include the real source
wrappers, run on the qualified torch CPU wheel. A physical adapter must still
qualify source compilation and parity before enabling these modes.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np

from amd_opencl.runtime.resident_host import force_amendments as amend

try:
    import torch
except ImportError:
    torch = None


@dataclass
class _Buffer:
    name: str
    raw: bytearray


class _FakeArena:
    """Check the device calls separately from their NumPy diagnostic equivalent."""

    def __init__(self):
        self.inside = False
        self.writes = []
        self.calls = []
        self.kernels = ()

    def reserve(self, name, n):
        if self.inside or type(n) is not int or not n > 0:
            raise RuntimeError("Not a valid static device allocation")
        return _Buffer(name, bytearray(n))

    def compile(self, src, kernels):
        if self.inside or src != amend.source_bytes():
            raise RuntimeError("Not the checked OpenCL source")
        self.kernels += kernels

    def write(self, b, raw):
        if self.inside or len(raw) != len(b.raw):
            raise RuntimeError("Not a valid boundary transfer")
        b.raw[:] = raw
        self.writes.append(b.name)

    def read(self, b):
        if self.inside:
            raise RuntimeError("Not a valid readback boundary")
        return bytes(b.raw)

    def float_buffer(self, name, source):
        b = self.reserve(name, source.nbytes)
        self.write(b, source.tobytes())
        return b

    @contextmanager
    def resident(self):
        self.inside = True
        try:
            yield self
        finally:
            self.inside = False

    def dispatch(self, name, count, *args):
        if not self.inside or name not in self.kernels or type(count) is not int or count < 1:
            raise RuntimeError("Not a valid resident dispatch")
        self.calls.append((name, count))
        ids = np.frombuffer(args[0].raw, dtype="<i4")
        assert ids.size == count
        with np.errstate(over="ignore", invalid="ignore"):
            if name == amend.GRAVITY_KERNEL:
                comp, gradient, status = args[1:]
                g = np.frombuffer(gradient.raw, dtype="<f4").reshape(-1, 3)
                r = np.subtract(g[ids, 1], np.frombuffer(comp.raw, dtype="<f4"), dtype=np.float32)
                g[ids, 1] = r
            else:
                tgt, kg, pos, gradient, status = args[1:]
                g = np.frombuffer(gradient.raw, dtype="<f4").reshape(-1, 3)
                x = np.frombuffer(pos.raw, dtype="<f4").reshape(-1, 3)
                t = np.frombuffer(tgt.raw, dtype="<f4").reshape(-1, 3)
                w = np.frombuffer(kg.raw, dtype="<f4").reshape(-1, 3)
                delta = np.subtract(x[ids], t, dtype=np.float32)
                spring = np.multiply(w, delta, dtype=np.float32)
                r = np.add(g[ids], spring, dtype=np.float32)
                g[ids] = r
        if not np.isfinite(r).all():
            status.raw[:] = (int.from_bytes(status.raw, "little") | 0x80000000).to_bytes(4, "little")


def _case():
    grav = SimpleNamespace(
        free_indices=np.array([7, 11, 9], dtype="<i8"),
        comp_force_y=np.array([.145, .64, .31], dtype="<f4"),
    )
    pins = SimpleNamespace(
        indices=np.array([4, 0, 3], dtype="<i8"),
        targets=np.array([[2., .5, 0.], [-3., .3, 1.], [1., -2., 0.]], dtype="<f4"),
        weights=np.array([[0., 300., 0.], [450., 0., 450.], [0., 0., 0.]], dtype="<f4"),
    )
    mask = np.zeros(12, dtype=np.bool_)
    mask[[1, 8]] = True
    return grav, pins, mask


class ForceAmendmentTests(unittest.TestCase):

    def test_typed_preserved_rows_and_only_boundary_transfers(self):
        grav, pin, mask = _case()
        spec = amend.ForceAmendmentSpec.from_wrappers(12, 6, mask, soft_gravity=grav, compliant_pins=pin)
        self.assertEqual(spec.pin_ids.dtype, np.dtype("<i4"))
        self.assertEqual(spec.pin_ids.tolist(), [4, 0, 3])
        self.assertEqual(spec.gravity_ids.tolist(), [7, 11, 9])
        self.assertFalse(spec.pin_ids.flags.writeable)
        self.assertEqual(spec.gravity_force_y.tobytes(), grav.comp_force_y.tobytes())
        arena = _FakeArena()
        fault = arena.reserve("shared_force_status", 4)
        stage = amend.NativeForceAmendments(arena, None, spec, fault=fault)
        x = np.zeros((12, 3), dtype="<f4")
        g = np.full((12, 3), -0., dtype="<f4")
        pos, grad = arena.float_buffer("position", x), arena.float_buffer("grad", g)
        initial_writes = len(arena.writes)
        snap = amend.PinAmendmentBoundary.from_wrapper(pin)
        pin.targets.fill(0.)
        self.assertNotEqual(snap.targets.tobytes(), pin.targets.tobytes())
        stage.begin(snap)
        self.assertEqual(arena.writes[initial_writes:], [
            "force/amend/compliant_targets", "force/amend/compliant_axis_weights",
        ])
        with arena.resident():
            stage.gravity(grad)
            stage.compliant(pos, grad)
        got = np.frombuffer(arena.read(grad), dtype="<f4").reshape(12, 3).copy()
        # Disabled axes still execute the separate signed-zero addition.
        expected = g.copy()
        expected[spec.gravity_ids, 1] -= spec.gravity_force_y
        expected[spec.pin_ids] += snap.axis_weights * (x[spec.pin_ids] - snap.targets)
        self.assertEqual(got.tobytes(), expected.tobytes())
        self.assertTrue(np.signbit(got[4, 0]))
        self.assertFalse(np.signbit(got[3, 1]))
        self.assertEqual(arena.calls, [(amend.GRAVITY_KERNEL, 3), (amend.COMPLIANT_PIN_KERNEL, 3)])
        self.assertEqual(arena.read(fault), bytes(4))
        self.assertIn(b"#pragma OPENCL FP_CONTRACT OFF", amend.source_bytes())

    def test_gravity_only_and_absent_have_no_pin_transfer(self):
        grav, _, mask = _case()
        for wrapper in (None, grav):
            with self.subTest(present=wrapper is not None):
                arena = _FakeArena()
                spec = amend.ForceAmendmentSpec.from_wrappers(12, 6, mask, soft_gravity=wrapper)
                step = amend.NativeForceAmendments(arena, None, spec)
                grad = arena.float_buffer("grad", np.zeros((12, 3), dtype="<f4"))
                writes = len(arena.writes)
                step.begin(None)
                with arena.resident():
                    step.gravity(grad)
                    step.compliant(grad, grad)
                step.check()
                self.assertEqual(len(arena.writes), writes)
                self.assertEqual(arena.calls, [(amend.GRAVITY_KERNEL, 3)] if wrapper else [])

    def test_bad_topology_or_boundary_rejected_before_enqueue(self):
        grav, pin, mask = _case()
        for bad in ([4, 4, 3], [4, 1, 3], [4, 6, 3], [4, (1 << 32), 3], [-1, 0, 3]):
            bad_pin = SimpleNamespace(indices=np.array(bad, dtype="<i8"))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                amend.ForceAmendmentSpec.from_wrappers(12, 6, mask, compliant_pins=bad_pin)
        for bad in ([7, 8, 9], [7, 5, 9], [7, 11, 12]):
            bad_grav = SimpleNamespace(
                free_indices=np.array(bad, dtype="<i8"), comp_force_y=grav.comp_force_y,
            )
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                amend.ForceAmendmentSpec.from_wrappers(12, 6, mask, soft_gravity=bad_grav)
        spec = amend.ForceAmendmentSpec.from_wrappers(12, 6, mask, compliant_pins=pin)
        arena = _FakeArena()
        stage = amend.NativeForceAmendments(arena, None, spec)
        saved = tuple(arena.writes)
        for bad in (
            None,
            amend.PinAmendmentBoundary(np.zeros((2, 3), dtype="<f4"), pin.weights),
            amend.PinAmendmentBoundary(pin.targets.astype("<f8"), pin.weights),
            amend.PinAmendmentBoundary(pin.targets, -pin.weights),
            amend.PinAmendmentBoundary(np.full((3, 3), np.nan, dtype="<f4"), pin.weights),
        ):
            with self.assertRaises(ValueError):
                stage.begin(bad)
        self.assertEqual(arena.writes, list(saved))
        self.assertEqual(arena.calls, [])

    def test_nonfinite_probe_uses_a_sticky_fault_and_poison(self):
        _, pin, mask = _case()
        pin.targets[0, 1] = np.finfo(np.float32).max
        pos = np.zeros((12, 3), dtype="<f4")
        pos[pin.indices[0], 1] = -np.finfo(np.float32).max
        grad = np.zeros_like(pos)
        arena = _FakeArena()
        spec = amend.ForceAmendmentSpec.from_wrappers(12, 6, mask, compliant_pins=pin)
        stage = amend.NativeForceAmendments(arena, None, spec)
        p, g = arena.float_buffer("p", pos), arena.float_buffer("g", grad)
        stage.begin(amend.PinAmendmentBoundary.from_wrapper(pin))
        with arena.resident():
            stage.compliant(p, g)
        self.assertEqual(int.from_bytes(arena.read(stage.fault), "little"), 0x80000000)
        with self.assertRaisesRegex(FloatingPointError, "Nonfinite"):
            stage.check()
        with self.assertRaisesRegex(RuntimeError, "Discard failed"):
            stage.begin(amend.PinAmendmentBoundary.from_wrapper(pin))

    @unittest.skipIf(torch is None, "Stock CPU torch with the actual wrappers is required")
    def test_real_cpu_pin_axis_interpolation_release_and_one_cage_gravity(self):
        from nedo_hybrid.cloth_controls import ClothControls, CompliantPinEnergy, parse_pin_axes
        from nedo_hybrid.runner import _enable_soft_gravity

        nc, n = 8, 24
        # Global Morton order has interleaved cage labels, not contiguous cage offsets.
        perm = torch.tensor([2, 4, 1, 7, 3, 5, 6, 0] + [k for i in range(8) for k in (8 + i, 16 + i)])
        rng = torch.Generator().manual_seed(88147)
        pos = torch.rand((n, 3), generator=rng) * .8 - .3
        initial = torch.rand((n, 3), generator=rng) * 73 - 45
        mass = torch.rand(n, generator=rng) * 1.3 + .1
        pinned = torch.zeros(n, dtype=torch.bool)
        pinned[[1, 8, 13]] = True

        class BaseEnergy:
            def gradient(self, _p):
                return initial.clone()

        solver = SimpleNamespace(
            model=SimpleNamespace(pinned=pinned, vertex_mass=mass, config=SimpleNamespace(gravity=9.81)),
            energy=BaseEnergy(), iteration_graph=object(),
        )
        softs = [
            SimpleNamespace(index=18, vert_slice=slice(0, 8), gravity_scale=.37),
            SimpleNamespace(index=42, vert_slice=slice(8, 16), gravity_scale=1.),
        ]
        _enable_soft_gravity(solver, softs, nc, perm)
        grav = solver.energy
        expect_gids = [10, 12, 14, 16, 18, 20, 22]
        self.assertEqual(grav.free_indices.tolist(), expect_gids)
        self.assertEqual(grav.scale_by_cage, {18: .37, 42: 1.})

        ids = torch.tensor([4, 0, 3, 5, 2, 6, 7])
        self.assertEqual(parse_pin_axes("Z"), (False, True, False))
        self.assertEqual(parse_pin_axes("XY"), (True, False, True))
        kz = torch.tensor(parse_pin_axes("Z"), dtype=torch.float32).expand(3, -1) * 720.65
        kxy = torch.tensor(parse_pin_axes("XY"), dtype=torch.float32).expand(4, -1) * 347.3
        paths = (torch.rand((3, 3, 3), generator=rng) - .5, torch.rand((3, 4, 3), generator=rng) - .5)
        pins = CompliantPinEnergy(grav, ids, torch.cat([p[0] for p in paths]), torch.cat((kz, kxy)))
        controls = SimpleNamespace(_pin_energy=pins, _compliant_buffers=[
            (slice(0, 3), paths[0], kz, 2),
            (slice(3, 7), paths[1], kxy, None),
        ])
        spec = amend.ForceAmendmentSpec.from_wrappers(n, nc, pinned, soft_gravity=grav, compliant_pins=pins)
        arena = _FakeArena()
        stage = amend.NativeForceAmendments(arena, None, spec)
        pos_b = arena.float_buffer("p", pos.numpy())
        fma_counterexample = 0
        for frame, alpha in ((0, 1.), (1, .25), (1, .75), (2, 1.)):
            with self.subTest(frame=frame, alpha=alpha):
                ClothControls._update_pins(controls, frame, alpha)
                boundary = amend.PinAmendmentBoundary.from_wrapper(pins)
                self.assertEqual(boundary.targets.tobytes(), pins.targets.numpy().tobytes())
                self.assertEqual(boundary.axis_weights.tobytes(), pins.weights.numpy().tobytes())
                if frame == 2:
                    self.assertTrue((boundary.axis_weights[:3] == 0.).all())
                    self.assertTrue((boundary.axis_weights[3:, 1] == 0.).all())
                w = len(arena.writes)
                stage.begin(boundary)
                self.assertEqual(len(arena.writes) - w, 2)
                grad_b = arena.float_buffer("g", initial.numpy())
                with arena.resident():
                    stage.gravity(grad_b)
                    stage.compliant(pos_b, grad_b)
                stage.check()
                want = pins.gradient(pos).numpy()
                got = np.frombuffer(arena.read(grad_b), dtype="<f4").reshape(n, 3)
                self.assertEqual(want.tobytes(), got.tobytes())
                affected = np.r_[spec.gravity_ids, spec.pin_ids]
                outside = ~np.isin(np.arange(n), affected)
                self.assertEqual(got[outside].tobytes(), initial.numpy()[outside].tobytes())
                # Positive discriminator: algebraically fusing mul+add is not
                # equivalent to the actual reference even with these small arrays.
                delta = (pos[ids] - pins.targets).numpy()
                fused = (delta.astype("f8") * boundary.axis_weights + initial[ids].numpy()).astype("<f4")
                fma_counterexample += int(np.count_nonzero(fused.view("<u4") != want[ids].view("<u4")))
        self.assertGreater(fma_counterexample, 0)

    def test_source_uses_no_relaxed_math_and_keeps_declared_stages(self):
        raw = amend.source_bytes().decode()
        self.assertIn("const float result = gradient[y] - compensation_y[row];", raw)
        self.assertIn("const float delta = positions[v + k] - target[a + k];", raw)
        self.assertIn("const float spring = axis_weight[a + k] * delta;", raw)
        self.assertIn("const float result = gradient[v + k] + spring;", raw)
        self.assertNotIn("fma(", raw)
        self.assertNotIn("fast", raw)


if __name__ == "__main__":
    unittest.main()

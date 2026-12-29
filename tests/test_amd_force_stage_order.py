import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from nedo_hybrid.cloth_controls import (
    CompliantPinEnergy, _GroundComplementarity, _GroundEnergy, _GroundStitchGradient,
)
from nedo_hybrid.soft_gravity import SoftGravityCompensationEnergy


@pytest.fixture(scope="module")
def bridge():
    # Test the real stage parser without loading the Windows OpenCL driver.
    # Only native_epoch (unused by _wrappers) and hardware imports are replaced.
    class UnusedEpoch:
        def __init__(self, *args, **kwargs):
            raise AssertionError("wrapper inspection must not create an OpenCL epoch")

    epoch = ModuleType("native_epoch")
    epoch.Epoch = epoch.EpochSpec = UnusedEpoch
    path = Path(__file__).resolve().parents[1] / "amd_opencl/runtime/resident_host/solver_bridge.py"
    name = "_nedo_test_force_stage_bridge"
    helpers = ("legacy_vml_tables_221", "native_force", "native_optimizer", "resident_contact_glue")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        # The real adapter prepends paths for its standalone sibling modules.
        patch.setattr(sys, "path", sys.path[:])
        patch.setitem(sys.modules, name, module)
        patch.setitem(sys.modules, "native_epoch", epoch)
        for forbidden in ("arena", "opencl_resident_fp32"):
            patch.setitem(sys.modules, forbidden, None)
        for helper in helpers:
            patch.delitem(sys.modules, helper, raising=False)
        try:
            spec.loader.exec_module(module)
        finally:
            for helper in helpers:
                sys.modules.pop(helper, None)
    return module.OpenCLBridge


class E:
    pass


class Tet(E):
    pass


class Stitch:
    def __init__(self, base):
        self.base = base
        self.indices = [[1, 2, 2]]
        self.attachment_ids = []

    def gradient(self, x):
        return x


def build(layout):
    tet = Tet()
    grav = SoftGravityCompensationEnergy(tet, [2], [3], {2: .8})
    pins = CompliantPinEnergy(grav, [0], [[0, 0, 0]], [[0, 2, 0]])
    mask = [True, True]
    m = NS(vertex_mass=[1, 1, 1], config=NS(dt=.1, gravity=9, friction_eps=.01))
    g = _GroundEnergy(pins, m, mask, .1, .6)
    s = Stitch(g)
    if layout == "plain":
        en = g
    elif layout == "closed":
        g.apply_kkt = False
        en = _GroundComplementarity(s, mask, .1)
    elif layout == "tag":
        g.apply_kkt = False
        s.gradient = _GroundStitchGradient(s.gradient, mask, .1)
        en = s
    elif layout == "double":
        en = _GroundComplementarity(s, mask, .1)
    elif layout == "foreign":
        s.gradient = lambda x: x
        en = s
    else:
        raise AssertionError(layout)
    return NS(energy=en, runtime=NS(Energy=E, TetEnergy=Tet, StitchEnergy=Stitch))


@pytest.mark.parametrize(("layout", "tail"), [
    ("plain", ("ground_kkt",)),
    ("closed", ("stitch", "ground_kkt")),
    ("tag", ("stitch", "ground_kkt")),
    ("double", ("ground_kkt", "stitch", "ground_kkt")),
])
def test_explicit_cpu_stage_composition(bridge, layout, tail):
    core, stages, ground, stitch, pins, grav, tags = bridge._wrappers(build(layout))
    assert type(core) is Tet
    assert stages == ("soft_gravity", "compliant", "ground_friction") + tail
    assert len(tags) == (layout != "plain")


def test_unknown_gradient_override_fails_closed(bridge):
    with pytest.raises(ValueError, match="Unverified stitched"):
        bridge._wrappers(build("foreign"))


def test_cage_volume_stage_must_wrap_tetra_energy(bridge):
    from nedo_hybrid.cage_volume import CageVolumeEnergy
    tet=Tet()
    volume=object.__new__(CageVolumeEnergy)
    volume.base=tet
    gravity=SoftGravityCompensationEnergy(volume,[2],[3],{2:.8})
    sv=NS(energy=gravity,runtime=NS(Energy=E,TetEnergy=Tet,StitchEnergy=Stitch))
    core, stages, *_ = bridge._wrappers(sv)
    assert core is tet and stages==("cage_volume","soft_gravity")
    assert bridge._cage_volume_wrapper(sv,stages) is volume
    volume.base=SoftGravityCompensationEnergy(tet,[2],[3],{2:.8})
    with pytest.raises(ValueError,match="directly wrap"):
        bridge._wrappers(sv)

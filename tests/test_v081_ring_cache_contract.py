# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("nedo_ring_recipe", Path(__file__).parents[1] / "blender_nedo" / "cloth_proxy.py")
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)
_RING_TRANSPORT_VERSION = proxy._RING_TRANSPORT_VERSION
_same_visual_recipe = proxy._same_visual_recipe


def test_ring_algorithm_upgrade_keeps_old_visual_until_new_bake_commits():
    opts = {"follower_names": ["piping"]}
    old = {"options": opts, "signature": ["same geometry", "same driver"]}
    assert not _same_visual_recipe(old, opts, old["signature"])
    assert old == {"options": opts, "signature": ["same geometry", "same driver"]}
    old["ring_transport_version"] = _RING_TRANSPORT_VERSION
    assert _same_visual_recipe(old, opts, old["signature"])
    assert not _same_visual_recipe(old, opts, ["updated cache"])
    assert not _same_visual_recipe(old, {"follower_names": ["other"]}, old["signature"])


def test_non_tubular_previous_visual_is_not_invalidated_by_ring_upgrade():
    opts = {"follower_names": [], "soft_tie_names": ["cord"]}
    assert _same_visual_recipe({"options": opts, "signature": None}, opts, None)


def test_visual_receipt_reuse_checks_payload_path_and_modifiers(tmp_path):
    import types
    import pytest
    fp = tmp_path / "ring.pc2"
    fp.write_bytes(b"complete visual")
    mod = types.SimpleNamespace(name="NeDO_Ring_test", filepath=str(fp), show_viewport=True,
                                show_render=True, frame_scale=4., frame_start=4., factor=1.)
    abs_path = lambda p: p
    row = {"disk_cache": True}
    old = {"options": {"follower_names": ["tube"], "soft_tie_names": []},
           "created": [row], "result": {"status": "BOUND"}}
    existing = [(None, mod)]
    assert not proxy._validate_visual_outputs(old, existing, abs_path)
    row["visual_seal"] = proxy._visual_file_seal(mod, abs_path)
    assert proxy._validate_visual_outputs(old, existing, abs_path)
    for attribute, change in (("show_render", False), ("show_viewport", False), ("frame_scale", 1.),
                              ("frame_start", 1.), ("factor", .5), ("filepath", str(tmp_path / "unrelated"))):
        before = getattr(mod, attribute)
        setattr(mod, attribute, change)
        with pytest.raises(ValueError, match="path or playback"):
            proxy._validate_visual_outputs(old, existing, abs_path)
        setattr(mod, attribute, before)
    fp.write_bytes(b"replaced visual")
    with pytest.raises(ValueError, match="content changed"):
        proxy._validate_visual_outputs(old, existing, abs_path)
    fp.unlink()
    with pytest.raises(ValueError, match="unavailable"):
        proxy._validate_visual_outputs(old, existing, abs_path)

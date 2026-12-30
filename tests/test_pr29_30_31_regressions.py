# SPDX-License-Identifier: Apache-2.0
"""Concise regression checks for integrated fixes (#29, #30, #31)."""
from __future__ import annotations

import ast
from pathlib import Path
import types


REPO = Path(__file__).resolve().parents[1]


def _parse(rel_path: str) -> ast.Module:
    return ast.parse((REPO / rel_path).read_text(encoding="utf-8"), filename=rel_path)


def _prop_has_skip_save(ann: ast.AnnAssign) -> bool:
    if not isinstance(ann.annotation, ast.Call):
        return False
    for kw in ann.annotation.keywords:
        if kw.arg == "options" and isinstance(kw.value, ast.Set):
            if any(isinstance(elt, ast.Constant) and elt.value == "SKIP_SAVE" for elt in kw.value.elts):
                return True
    return False


def test_pr29_scene_synced_operator_properties_declare_skip_save():
    tree = _parse("blender_nedo/operators.py")
    classes = {
        node.name: {
            stmt.target.id: stmt
            for stmt in node.body
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
        }
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }

    for prop in ("use_strict_rest_clearance", "minimum_rest_clearance_mm"):
        assert _prop_has_skip_save(classes["NEDO_OT_build_cloth_sim_proxy"][prop]), prop

    for prop in (
        "body_name",
        "followers",
        "soft_ties",
        "skin_conform_names",
        "rigid_accessories_json",
        "soft_tie_anchors_json",
        "poke_group",
        "clearance_mm",
        "local_smooth_iterations",
        "allow_visual_self_intersection",
    ):
        assert _prop_has_skip_save(classes["NEDO_OT_bind_cloth_followers"][prop]), prop


def test_pr30_subprocess_text_calls_specify_utf8_encoding():
    targets = {
        "blender_nedo/gpudock_client.py": {"probe_local_env", "_run_bridge_json_command"},
        "blender_nedo/live_preview_probe.py": {
            "_probe_python_capabilities",
            "_resolve_py_launcher_exe",
        },
        "blender_nedo/live_preview.py": {
            "_run_prepare_worker_subprocess",
        },
        "nedo_hybrid/live_protocol.py": {"probe_worker_env"},
    }
    checked = 0
    for rel_path, fn_names in targets.items():
        tree = _parse(rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                for call in ast.walk(node):
                    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                        continue
                    if not (isinstance(call.func.value, ast.Name) and call.func.value.id == "subprocess"):
                        continue
                    kws = {kw.arg: kw.value for kw in call.keywords if kw.arg}
                    if isinstance(kws.get("text"), ast.Constant) and kws["text"].value is True:
                        checked += 1
                        assert isinstance(kws.get("encoding"), ast.Constant) and kws["encoding"].value == "utf-8", (
                            rel_path,
                            node.name,
                        )
                        assert isinstance(kws.get("errors"), ast.Constant) and kws["errors"].value == "replace", (
                            rel_path,
                            node.name,
                        )
    assert checked == 6


def test_pr31_anti_poke_local_smooth_normalization_and_reset():
    # Execute _on_follower_anti_poke_update directly from source without bpy.
    props_tree = _parse("blender_nedo/properties.py")
    fn_node = next(
        n for n in props_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_on_follower_anti_poke_update"
    )
    ns: dict[str, object] = {}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "properties.py", "exec"), ns)
    on_update = ns["_on_follower_anti_poke_update"]

    st = types.SimpleNamespace(
        follower_anti_poke_group="chest_protect",
        follower_clearance_mm=1.5,
        local_smooth_iterations=12,
    )
    on_update(st, None)
    assert st.local_smooth_iterations == 12

    st.follower_clearance_mm = 0.0
    on_update(st, None)
    assert st.local_smooth_iterations == 0

    st.follower_clearance_mm = 1.5
    st.local_smooth_iterations = 8
    st.follower_anti_poke_group = "   "
    on_update(st, None)
    assert st.local_smooth_iterations == 0

    # Verify serialize_scene_follower_config normalizes disabled anti-poke to 0.
    et_tree = _parse("blender_nedo/express_tools.py")
    ser_node = next(
        n for n in et_tree.body if isinstance(n, ast.FunctionDef) and n.name == "serialize_scene_follower_config"
    )
    ser_ns: dict[str, object] = {
        "json": __import__("json"),
        "split_semicolon_names": lambda s: [p.strip() for p in str(s or "").split(";") if p.strip()],
    }
    exec(compile(ast.Module(body=[ser_node], type_ignores=[]), "express_tools.py", "exec"), ser_ns)
    serialize = ser_ns["serialize_scene_follower_config"]

    base = types.SimpleNamespace(
        follower_body_override=None,
        skin_conform_items=(),
        rigid_accessory_items=(),
        follower_soft_tie_names="",
        soft_tie_anchor_items=(),
        follower_ring_names="",
        follower_anti_poke_group="",
        follower_clearance_mm=1.5,
        local_smooth_iterations=25,
        follower_allow_visual_self_intersection=False,
    )
    assert serialize(base)["local_smooth_iterations"] == 0

    base.follower_anti_poke_group = "chest"
    base.follower_clearance_mm = 0.0
    assert serialize(base)["local_smooth_iterations"] == 0

    base.follower_clearance_mm = 1.2
    assert serialize(base)["local_smooth_iterations"] == 25

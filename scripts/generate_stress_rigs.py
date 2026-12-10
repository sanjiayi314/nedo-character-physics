# SPDX-License-Identifier: Apache-2.0
"""Generate zero-copyright multi-archetype character stress rigs for NeDO testing.

Builds 4 challenging Blender rig & garment archetypes atop the Apache-2.0 procedural
figure (`scripts/generate_demo_character.py`) without any third-party assets:

1. `stress_kkbp_koikatsu.blend`:
   Koikatsu / KKBP bone & vertex-group naming (`cf_j_spine03`, `cf_j_hips`,
   multi-chain `cf_j_bust01_L/R` + `cf_j_bust02_L/R` + nipple tip `cf_j_bnip02_L/R`,
   and Japanese Romaji glutes `cf_j_siri_L/R`).
2. `stress_rigify_thick_sk.blend`:
   Rigify `ORG-`/`MCH-`/`DEF-` deform hierarchy (`ORG-spine.003` with
   `use_deform=False`), active relative Shape Keys (`Bust_Enhance`, `Waist_Slim`),
   and a baked double-sided Solidify thick garment (`3 mm` wall thickness).
3. `stress_mixamo_yup_cm.blend`:
   Mixamo FBX-style `mixamorig:*` naming with Y-up 90-deg X rotation and `0.01`
   centimeter object scaling on both armature and meshes.
4. `stress_mmd_tight_cleavage.blend`:
   MMD Japanese bone naming (`上半身2`, `下半身`, `左胸`, `右胸`, `左尻`, `右尻`)
   with enlarged, close-set bust (~4 mm medial cleavage gap) to stress L/R cage
   separation and sternum clearance.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_demo_character as demo_gen  # noqa: E402


def _rename_rig_and_vgroups(
    rig_obj: bpy.types.Object,
    mesh_objs: list[bpy.types.Object],
    bone_map: dict[str, str],
) -> None:
    """Rename armature bones, F-Curve data_paths, and mesh vertex groups consistently."""
    arm = rig_obj.data
    # Rename bones in Edit Mode so Blender updates bone hierarchy cleanly
    bpy.context.view_layer.objects.active = rig_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for old_name, new_name in bone_map.items():
            eb = arm.edit_bones.get(old_name)
            if eb is not None:
                eb.name = new_name
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Rename vertex groups on every skinned mesh
    for obj in mesh_objs:
        for old_name, new_name in bone_map.items():
            vg = obj.vertex_groups.get(old_name)
            if vg is not None:
                vg.name = new_name

    # Update animation action F-Curve data paths (Blender 4.2 - 5.x compatible)
    ad = rig_obj.animation_data
    action = ad.action if ad is not None else None
    if action is not None:
        fcurves = []
        if hasattr(action, "fcurves") and action.fcurves is not None:
            fcurves.extend(list(action.fcurves))
        if hasattr(action, "layers"):
            for layer in action.layers:
                for strip in getattr(layer, "strips", []):
                    for bag in getattr(strip, "channelbags", []):
                        fcurves.extend(list(getattr(bag, "fcurves", [])))
        for fc in fcurves:
            dp = fc.data_path
            for old_name, new_name in bone_map.items():
                token = f'pose.bones["{old_name}"]'
                if token in dp:
                    fc.data_path = dp.replace(token, f'pose.bones["{new_name}"]')
                    break


def _split_kkbp_bust_chain(
    body_obj: bpy.types.Object,
    rig_obj: bpy.types.Object,
) -> None:
    """Split each `cf_j_bust01_L/R` group into base (`bust01`), mid (`bust02`), and nipple tip (`bnip02`)."""
    mesh = body_obj.data
    verts = mesh.vertices

    for side in ("L", "R"):
        base_name = f"cf_j_bust01_{side}"
        mid_name = f"cf_j_bust02_{side}"
        nip_name = f"cf_j_bnip02_{side}"
        base_vg = body_obj.vertex_groups.get(base_name)
        if base_vg is None:
            continue

        # Add matching deform bones under cf_j_bust01_{side}
        bpy.context.view_layer.objects.active = rig_obj
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            eb1 = rig_obj.data.edit_bones.get(base_name)
            if eb1 is not None:
                eb2 = rig_obj.data.edit_bones.new(mid_name)
                eb2.head = eb1.tail.copy()
                eb2.tail = eb1.tail + Vector((0.0, -0.025, -0.004))
                eb2.parent = eb1
                eb2.use_deform = True

                eb3 = rig_obj.data.edit_bones.new(nip_name)
                eb3.head = eb2.tail.copy()
                eb3.tail = eb2.tail + Vector((0.0, -0.015, 0.0))
                eb3.parent = eb2
                eb3.use_deform = True
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

        mid_vg = body_obj.vertex_groups.new(name=mid_name)
        nip_vg = body_obj.vertex_groups.new(name=nip_name)

        # Find frontmost (-Y) bust vertices to assign 100% of their bust weight to `cf_j_bnip02_{side}`
        bust_verts: list[tuple[int, float, float]] = []
        b_idx = base_vg.index
        for v in verts:
            for g in v.groups:
                if g.group == b_idx and g.weight > 0.02:
                    bust_verts.append((v.index, float(v.co.y), float(g.weight)))
                    break
        if not bust_verts:
            continue

        min_y = min(item[1] for item in bust_verts)
        max_y = max(item[1] for item in bust_verts)
        span = max(max_y - min_y, 1.0e-4)

        for vi, vy, w in bust_verts:
            # 0 at chest root (max_y), 1 at front nipple apex (min_y)
            t_front = (max_y - vy) / span
            if t_front > 0.78:
                # Realistic KKBP gotcha: nipple tip vertices weighted ONLY to `cf_j_bnip02_{side}`!
                base_vg.remove([vi])
                nip_vg.add([vi], w, "REPLACE")
            elif t_front > 0.42:
                base_vg.add([vi], w * 0.35, "REPLACE")
                mid_vg.add([vi], w * 0.65, "REPLACE")


def build_kkbp_koikatsu_rig(out_path: Path, *, frames: int = 48) -> dict[str, object]:
    """Stress archetype 1: Koikatsu / KKBP `cf_j_*` bones + nipple tip + `cf_j_siri` glutes."""
    res = demo_gen.build_demo_scene(frames=frames, with_rest_overlap=True, run_nedo_setup=False)
    body_obj = res["body_obj"]
    rig_obj = res["rig_obj"]
    dress_obj = res["dress_obj"]

    kk_map = {
        "pelvis": "cf_j_hips",
        "spine_01": "cf_j_waist01",
        "spine_02": "cf_j_spine01",
        "spine_03": "cf_j_spine03",
        "neck_01": "cf_j_neck",
        "head": "cf_j_head",
        "clavicle_l": "cf_j_shoulder_L",
        "upperarm_l": "cf_j_arm00_L",
        "lowerarm_l": "cf_j_forearm01_L",
        "hand_l": "cf_j_hand_L",
        "clavicle_r": "cf_j_shoulder_R",
        "upperarm_r": "cf_j_arm00_R",
        "lowerarm_r": "cf_j_forearm01_R",
        "hand_r": "cf_j_hand_R",
        "thigh_l": "cf_j_thigh00_L",
        "calf_l": "cf_j_leg01_L",
        "foot_l": "cf_j_foot_L",
        "thigh_r": "cf_j_thigh00_R",
        "calf_r": "cf_j_leg01_R",
        "foot_r": "cf_j_foot_R",
        "breast_l": "cf_j_bust01_L",
        "breast_r": "cf_j_bust01_R",
        "glute_l": "cf_j_siri_L",
        "glute_r": "cf_j_siri_R",
    }
    _rename_rig_and_vgroups(rig_obj, [body_obj, dress_obj], kk_map)
    _split_kkbp_bust_chain(body_obj, rig_obj)

    body_obj.name = "KK_Body"
    dress_obj.name = "KK_Outfit"
    rig_obj.name = "KK_Rig"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    return {"path": str(out_path), "body": body_obj.name, "dress": dress_obj.name}


def build_rigify_thick_shapekey_rig(out_path: Path, *, frames: int = 48) -> dict[str, object]:
    """Stress archetype 2: Rigify ORG/MCH/DEF + active Shape Keys + double-layer Solidify thick garment."""
    res = demo_gen.build_demo_scene(frames=frames, with_rest_overlap=True, run_nedo_setup=False)
    body_obj = res["body_obj"]
    rig_obj = res["rig_obj"]
    dress_obj = res["dress_obj"]

    rigify_map = {
        "pelvis": "DEF-spine",
        "spine_01": "DEF-spine.001",
        "spine_02": "DEF-spine.002",
        "spine_03": "DEF-spine.003",
        "neck_01": "DEF-spine.004",
        "head": "DEF-spine.006",
        "clavicle_l": "DEF-shoulder.L",
        "upperarm_l": "DEF-upper_arm.L",
        "lowerarm_l": "DEF-forearm.L",
        "hand_l": "DEF-hand.L",
        "clavicle_r": "DEF-shoulder.R",
        "upperarm_r": "DEF-upper_arm.R",
        "lowerarm_r": "DEF-forearm.R",
        "hand_r": "DEF-hand.R",
        "thigh_l": "DEF-thigh.L",
        "calf_l": "DEF-shin.L",
        "foot_l": "DEF-foot.L",
        "thigh_r": "DEF-thigh.R",
        "calf_r": "DEF-shin.R",
        "foot_r": "DEF-foot.R",
        "breast_l": "DEF-breast.L",
        "breast_r": "DEF-breast.R",
        "glute_l": "DEF-glute.L",
        "glute_r": "DEF-glute.R",
    }
    _rename_rig_and_vgroups(rig_obj, [body_obj, dress_obj], rigify_map)

    # Add non-deform Rigify ORG-spine.003 / MCH-torso bones as parent traps (classic Rigify structure)
    bpy.context.view_layer.objects.active = rig_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        def_s3 = rig_obj.data.edit_bones.get("DEF-spine.003")
        def_bl = rig_obj.data.edit_bones.get("DEF-breast.L")
        def_br = rig_obj.data.edit_bones.get("DEF-breast.R")
        if def_s3 is not None:
            org_s3 = rig_obj.data.edit_bones.new("ORG-spine.003")
            org_s3.head = def_s3.head.copy()
            org_s3.tail = def_s3.tail.copy()
            org_s3.parent = def_s3.parent
            org_s3.use_deform = False
            if def_bl is not None:
                def_bl.parent = org_s3
            if def_br is not None:
                def_br.parent = org_s3
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Add active relative Shape Keys on BOTH body and dress (bust enlargement -> creates stronger overlap!)
    body_obj.shape_key_add(name="Basis", from_mix=False)
    sk_bust = body_obj.shape_key_add(name="Bust_Enhance", from_mix=False)
    bl_idx = body_obj.vertex_groups["DEF-breast.L"].index
    br_idx = body_obj.vertex_groups["DEF-breast.R"].index
    for v in body_obj.data.vertices:
        bw = 0.0
        for g in v.groups:
            if g.group in (bl_idx, br_idx):
                bw = max(bw, float(g.weight))
        if bw > 0.02:
            co = v.co.copy()
            co.y -= 0.012 * bw  # push forward (-Y) by up to 12 mm
            co.z -= 0.003 * bw
            sk_bust.data[v.index].co = co
    sk_bust.value = 0.85

    # Bake a 3.5 mm Solidify wall onto Dress so it becomes a genuine double-layer thick garment!
    bpy.context.view_layer.objects.active = dress_obj
    sol = dress_obj.modifiers.new("ThickWall", "SOLIDIFY")
    sol.thickness = 0.0035
    sol.offset = 1.0  # grow outward from inner lining
    sol.use_rim = True
    # Move Solidify above Armature before applying
    bpy.ops.object.modifier_move_to_index(modifier=sol.name, index=0)
    bpy.ops.object.modifier_apply(modifier=sol.name)

    # Also add a relative Shape Key on Dress to test Shape-Key-aware rest clearance!
    dress_obj.shape_key_add(name="Basis", from_mix=False)
    sk_fit = dress_obj.shape_key_add(name="Tight_Fit", from_mix=False)
    for v in dress_obj.data.vertices:
        co = v.co.copy()
        if 1.12 < co.z < 1.36 and co.y < -0.05:
            co.y += 0.004  # pull chest bodice 4 mm inward -> heavy overlap with Bust_Enhance!
        sk_fit.data[v.index].co = co
    sk_fit.value = 0.80

    body_obj.name = "Rigify_Body"
    dress_obj.name = "Rigify_ThickDress"
    rig_obj.name = "Rigify_Rig"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    return {"path": str(out_path), "body": body_obj.name, "dress": dress_obj.name}


def build_mixamo_yup_cm_rig(out_path: Path, *, frames: int = 48) -> dict[str, object]:
    """Stress archetype 3: Mixamo Y-up 0.01 cm FBX scale & 90-deg X object rotation."""
    res = demo_gen.build_demo_scene(frames=frames, with_rest_overlap=True, run_nedo_setup=False)
    body_obj = res["body_obj"]
    rig_obj = res["rig_obj"]
    dress_obj = res["dress_obj"]

    mix_map = {
        "pelvis": "mixamorig:Hips",
        "spine_01": "mixamorig:Spine",
        "spine_02": "mixamorig:Spine1",
        "spine_03": "mixamorig:Spine2",
        "neck_01": "mixamorig:Neck",
        "head": "mixamorig:Head",
        "clavicle_l": "mixamorig:LeftShoulder",
        "upperarm_l": "mixamorig:LeftArm",
        "lowerarm_l": "mixamorig:LeftForeArm",
        "hand_l": "mixamorig:LeftHand",
        "clavicle_r": "mixamorig:RightShoulder",
        "upperarm_r": "mixamorig:RightArm",
        "lowerarm_r": "mixamorig:RightForeArm",
        "hand_r": "mixamorig:RightHand",
        "thigh_l": "mixamorig:LeftUpLeg",
        "calf_l": "mixamorig:LeftLeg",
        "foot_l": "mixamorig:LeftFoot",
        "thigh_r": "mixamorig:RightUpLeg",
        "calf_r": "mixamorig:RightLeg",
        "foot_r": "mixamorig:RightFoot",
        "breast_l": "mixamorig:LeftBreast",
        "breast_r": "mixamorig:RightBreast",
        "glute_l": "mixamorig:LeftGlute",
        "glute_r": "mixamorig:RightGlute",
    }
    _rename_rig_and_vgroups(rig_obj, [body_obj, dress_obj], mix_map)

    # Convert local geometry + bones into Y-up centimeter local space with M_obj = Rx(+90) * S(0.01)
    # so world positions remain identical (1.68 m Z-up), mimicking standard FBX/Mixamo imports!
    m_obj = Euler((math.pi / 2.0, 0.0, 0.0), "XYZ").to_matrix().to_4x4() @ Matrix.Scale(0.01, 4)
    m_inv = m_obj.inverted()

    for m_obj_item in (body_obj, dress_obj):
        m_obj_item.data.transform(m_inv)
        m_obj_item.data.update()
        m_obj_item.matrix_world = m_obj.copy()

    bpy.context.view_layer.objects.active = rig_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for eb in rig_obj.data.edit_bones:
            eb.head = m_inv @ eb.head
            eb.tail = m_inv @ eb.tail
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    rig_obj.matrix_world = m_obj.copy()

    # Re-create clean animation after Y-up cm local transform? Simply scale/rotate pose translation F-curves
    ad = rig_obj.animation_data
    action = ad.action if ad is not None else None
    if action is not None:
        fcurves = []
        if hasattr(action, "fcurves") and action.fcurves is not None:
            fcurves.extend(list(action.fcurves))
        if hasattr(action, "layers"):
            for layer in action.layers:
                for strip in getattr(layer, "strips", []):
                    for bag in getattr(strip, "channelbags", []):
                        fcurves.extend(list(getattr(bag, "fcurves", [])))
        for fc in fcurves:
            if fc.data_path.endswith(".location"):
                for kp in fc.keyframe_points:
                    kp.co.y *= 100.0
                    kp.handle_left.y *= 100.0
                    kp.handle_right.y *= 100.0

    body_obj.name = "Mixamo_Body"
    dress_obj.name = "Mixamo_Dress"
    rig_obj.name = "Mixamo_Rig"
    bpy.context.view_layer.update()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    return {"path": str(out_path), "body": body_obj.name, "dress": dress_obj.name}


def build_mmd_tight_cleavage_rig(out_path: Path, *, frames: int = 48) -> dict[str, object]:
    """Stress archetype 4: MMD Japanese bone names + enlarged close-set bust (~4 mm sternum gap)."""
    res = demo_gen.build_demo_scene(frames=frames, with_rest_overlap=True, run_nedo_setup=False)
    body_obj = res["body_obj"]
    rig_obj = res["rig_obj"]
    dress_obj = res["dress_obj"]

    # Sculpt bust slightly fuller and closer to the sternum (X=0) to stress L/R cage separation!
    bl_idx = body_obj.vertex_groups["breast_l"].index
    br_idx = body_obj.vertex_groups["breast_r"].index
    for v in body_obj.data.vertices:
        wl = 0.0
        wr = 0.0
        for g in v.groups:
            if g.group == bl_idx:
                wl = float(g.weight)
            elif g.group == br_idx:
                wr = float(g.weight)
        w = max(wl, wr)
        if w > 0.05:
            sign = 1.0 if v.co.x >= 0.0 else -1.0
            # Pull inner chest medially while respecting a 2 mm sternum half-gap, and project slightly forward
            med_pull = min(abs(v.co.x) - 0.0022, 0.016 * w)
            if med_pull > 0.0:
                v.co.x -= sign * med_pull
            v.co.y -= 0.014 * w
    body_obj.data.update()

    mmd_map = {
        "pelvis": "下半身",
        "spine_01": "上半身",
        "spine_02": "上半身1",
        "spine_03": "上半身2",
        "neck_01": "首",
        "head": "頭",
        "clavicle_l": "左肩",
        "upperarm_l": "左腕",
        "lowerarm_l": "左ひじ",
        "hand_l": "左手首",
        "clavicle_r": "右肩",
        "upperarm_r": "右腕",
        "lowerarm_r": "右ひじ",
        "hand_r": "右手首",
        "thigh_l": "左足",
        "calf_l": "左ひざ",
        "foot_l": "左足首",
        "thigh_r": "右足",
        "calf_r": "右ひざ",
        "foot_r": "右足首",
        "breast_l": "左胸",
        "breast_r": "右胸",
        "glute_l": "左尻",
        "glute_r": "右尻",
    }
    _rename_rig_and_vgroups(rig_obj, [body_obj, dress_obj], mmd_map)

    body_obj.name = "MMD_Body"
    dress_obj.name = "MMD_Dress"
    rig_obj.name = "MMD_Rig"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    return {"path": str(out_path), "body": body_obj.name, "dress": dress_obj.name}


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="Generate 4 multi-archetype NeDO stress test .blend rigs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "m4_multimodel_test" / "rigs",
        help="Directory to write generated stress .blend files (gitignored).",
    )
    parser.add_argument("--frames", type=int, default=48, help="Animation length in frames.")
    args = parser.parse_args(raw_argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = [
        ("stress_kkbp_koikatsu.blend", build_kkbp_koikatsu_rig),
        ("stress_rigify_thick_sk.blend", build_rigify_thick_shapekey_rig),
        ("stress_mixamo_yup_cm.blend", build_mixamo_yup_cm_rig),
        ("stress_mmd_tight_cleavage.blend", build_mmd_tight_cleavage_rig),
    ]
    for fname, fn in builders:
        info = fn(out_dir / fname, frames=args.frames)
        print(f"[stress_rigs] Generated {info['path']} (body={info['body']}, dress={info['dress']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

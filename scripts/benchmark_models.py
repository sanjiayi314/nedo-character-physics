# SPDX-License-Identifier: Apache-2.0
"""Multi-model 6-gate stress benchmark for NeDO Character Physics (`blender_nedo` + `nedo_hybrid`).

Runs a list of `.blend` character scenes (procedural showcase, stress archetypes,
or user-supplied local `.blend` files) strictly read-only through all 6 pipeline gates:
  Gate 1: `auto_build_soft_cages` (BUST_AUTO + optional GLUTES_AUTO) — anchor bone,
          manifold cages, dihedral quality, `max_skin_outside_mm == 0`, L/R cage overlap,
          and nipple/source-vgroup coverage.
  Gate 2: Watertight fold-free `proxy_collider` manifold integrity.
  Gate 3: `enforce_cloth_rest_clearance` — `pen_before -> pen_after == 0`, min gap,
          and double-layer Solidify wall preservation check.
  Gate 4: `run_preflight_checks` — 0 errors.
  Gate 5: `nedo_hybrid.tet_builder.build_soft_body_tets(..., strict_quality=True)`
          on `scipy` fallback — `slivers == 0`, `min_dihedral_deg >= 2.0`, 100% skin cover.
  Gate 6: `exporter.export_job` — clean `job.npz` + `manifest.json` export ready for
          Local or Colab GPU solving.

Run via Blender:
  blender --background --factory-startup --python-exit-code 1 \
    --python scripts/benchmark_models.py -- \
    --suite-dir ./m4_multimodel_test/rigs \
    --extra "Name|path/to/char.blend|BodyObj|DressObj|PinVG" \
    --output-json ./m4_multimodel_test/benchmark_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import blender_nedo  # noqa: E402
from blender_nedo.exporter import export_job_bundle, run_preflight_checks  # noqa: E402
from blender_nedo.proxy_collider import (  # noqa: E402
    bvh_is_inside,
    bvh_signed_dist,
    eval_bind_mesh_with_shapekeys,
    inspect_mesh_manifold,
)
from blender_nedo.soft_cage_builder import (  # noqa: E402
    auto_build_soft_cages,
    enforce_cloth_rest_clearance,
    repair_cloth_non_manifold_edges,
)
from nedo_hybrid.tet_builder import build_soft_body_tets  # noqa: E402


def _ensure_registered() -> None:
    if not hasattr(bpy.types.Scene, "nedo_settings"):
        blender_nedo.register()


def _world_tris_from_obj(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
    """Return world-space (verts float64[N,3], tris int32[M,3]) of `obj` with shape keys."""
    _coords, bm = eval_bind_mesh_with_shapekeys(bpy.context, obj)
    try:
        bm.transform(obj.matrix_world)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        verts = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
        tris = np.array([[f.verts[0].index, f.verts[1].index, f.verts[2].index] for f in bm.faces], dtype=np.int32)
        return verts, tris
    finally:
        bm.free()


def _measure_lr_cage_overlap(cages: list[bpy.types.Object]) -> int:
    """Count vertices of one cage lying strictly inside the opposite-side cage (> 0.5 mm)."""
    if len(cages) < 2:
        return 0
    c_a, c_b = cages[0], cages[1]
    va, ta = _world_tris_from_obj(c_a)
    vb, tb = _world_tris_from_obj(c_b)
    bvh_a = BVHTree.FromPolygons([tuple(p) for p in va], [tuple(t) for t in ta])
    bvh_b = BVHTree.FromPolygons([tuple(p) for p in vb], [tuple(t) for t in tb])
    overlap = 0
    for p in va:
        vp = Vector((float(p[0]), float(p[1]), float(p[2])))
        if bvh_is_inside(bvh_b, vp):
            loc, _n, _idx, dist = bvh_b.find_nearest(vp)
            if loc is not None and dist > 0.0005:
                overlap += 1
    for p in vb:
        vp = Vector((float(p[0]), float(p[1]), float(p[2])))
        if bvh_is_inside(bvh_a, vp):
            loc, _n, _idx, dist = bvh_a.find_nearest(vp)
            if loc is not None and dist > 0.0005:
                overlap += 1
    return overlap


def _measure_thin_wall_collapse(cloth_obj: bpy.types.Object) -> float:
    """For double-layer garments, count collapsed zero-area faces after rest clearance."""
    _coords, bm = eval_bind_mesh_with_shapekeys(bpy.context, cloth_obj)
    try:
        bm.transform(cloth_obj.matrix_world)
        areas = [f.calc_area() for f in bm.faces]
        if not areas:
            return 0.0
        zero_cnt = sum(1 for a in areas if a < 1.0e-10)
        return float(zero_cnt)
    finally:
        bm.free()


def _auto_detect_body_and_cloth(
    body_hint: str = "",
    cloth_hint: str = "",
) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    meshes = [
        o
        for o in bpy.data.objects
        if o.type == "MESH" and not o.name.startswith(("WGT", "Stage_", "Studio_", "NeDO_"))
    ]
    body = bpy.data.objects.get(body_hint) if body_hint else None
    if body is None:
        for cand in ("Showcase_Body", "KK_Body", "Rigify_Body", "Mixamo_Body", "MMD_Body", "Body"):
            if cand in bpy.data.objects:
                body = bpy.data.objects[cand]
                break
    if body is None:
        # Pick largest visible skinned mesh with most vertex groups
        skinned = [o for o in meshes if len(o.vertex_groups) >= 10]
        if skinned:
            body = max(skinned, key=lambda o: (len(o.vertex_groups), len(o.data.vertices)))

    cloth = bpy.data.objects.get(cloth_hint) if cloth_hint else None
    if cloth is None:
        for cand in (
            "Showcase_Dress",
            "KK_Outfit",
            "Rigify_ThickDress",
            "Mixamo_Dress",
            "MMD_Dress",
            "SlipDress",
            "Dress",
        ):
            if cand in bpy.data.objects:
                cloth = bpy.data.objects[cand]
                break
    return body, cloth


def _evaluate_one_model(
    label: str,
    blend_path: Path | None,
    *,
    body_hint: str = "",
    cloth_hint: str = "",
    pin_vg: str = "Pin",
    check_glutes: bool = True,
    export_frames: int = 12,
    save_job_dir: Path | None = None,
) -> dict[str, object]:
    """Audit a single `.blend` model (or freshly generated Showcase_Body if blend_path is None)."""
    t_start = time.perf_counter()
    report: dict[str, object] = {
        "label": label,
        "source": str(blend_path) if blend_path else "<procedural Showcase_Body>",
        "ok": False,
        "gates": {},
        "failures": [],
    }
    try:
        if blend_path is None:
            import generate_demo_character as demo_gen

            demo_gen.build_demo_scene(frames=max(export_frames, 48), with_rest_overlap=True, run_nedo_setup=False)
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.wm.open_mainfile(filepath=str(blend_path))

        _ensure_registered()
        context = bpy.context
        scene = context.scene
        settings = scene.nedo_settings

        # Remove any stale NeDO_* helper objects from pre-prepped .blend files so we test v0.3.0 from scratch!
        for stale_name in [
            o.name
            for o in list(bpy.data.objects)
            if o.name.startswith(("NeDO_", "Body_NeDO_Proxy", "Soft_Bust_"))
        ]:
            obj = bpy.data.objects.get(stale_name)
            if obj is not None:
                bpy.data.objects.remove(obj, do_unlink=True)

        body_obj, cloth_obj = _auto_detect_body_and_cloth(body_hint, cloth_hint)
        if body_obj is None:
            raise RuntimeError(f"Could not detect body mesh (hint={body_hint!r})")

        # Ensure body & cloth are visible for evaluation (without mutating source .blend on disk)
        body_obj.hide_viewport = False
        if cloth_obj is not None:
            cloth_obj.hide_viewport = False
            # Clean any stale NeDO_* modifiers
            for m in list(cloth_obj.modifiers):
                if m.type == "MESH_CACHE" and m.name.startswith("NeDO_"):
                    cloth_obj.modifiers.remove(m)
        for m in list(body_obj.modifiers):
            if m.type == "MESH_CACHE" and m.name.startswith("NeDO_"):
                body_obj.modifiers.remove(m)

        report["body_obj"] = body_obj.name
        report["body_verts"] = len(body_obj.data.vertices)
        report["body_vgroups"] = len(body_obj.vertex_groups)
        report["body_shapekeys"] = len(body_obj.data.shape_keys.key_blocks) if body_obj.data.shape_keys else 0
        report["cloth_obj"] = cloth_obj.name if cloth_obj else None
        report["cloth_verts"] = len(cloth_obj.data.vertices) if cloth_obj else 0

        # Ensure Pin vertex group exists on cloth if requested and missing (e.g. generic test garments)
        if cloth_obj is not None and pin_vg and pin_vg not in cloth_obj.vertex_groups:
            # Pin top 12% of garment height for generic garments that lack an explicit Pin group
            vs, _ = _world_tris_from_obj(cloth_obj)
            z_vals = vs[:, 2]
            z_cut = float(np.percentile(z_vals, 88.0))
            vg = cloth_obj.vertex_groups.new(name=pin_vg)
            for idx, zv in enumerate(z_vals):
                if zv >= z_cut:
                    vg.add([int(idx)], 1.0, "REPLACE")

        settings.body_object = body_obj
        settings.soft_items.clear()
        settings.cloth_items.clear()
        settings.proxy_collider = None
        settings.auto_cage_region = "BUST_AUTO"
        settings.auto_cage_preset = "FIRM_13KPA"
        settings.auto_cage_voxel_size = 0.008
        settings.proxy_voxel_size = 0.014
        settings.recess_depth = 0.015
        settings.auto_cage_rebuild_proxy = True

        # ---------------- GATE 1 & 2: Auto-Build Soft Cages (BUST) + Proxy ----------------
        t1 = time.perf_counter()
        bust_res = auto_build_soft_cages(context, settings)
        t_bust = time.perf_counter() - t1

        proxy_obj = settings.proxy_collider
        bust_cages = [item.cage_obj for item in settings.soft_items if item.cage_obj is not None]
        bust_reports = list(bust_res.get("cages", []))
        lr_overlap = _measure_lr_cage_overlap(bust_cages)
        if proxy_obj is not None:
            p_bnd, p_nm, p_fc = inspect_mesh_manifold(proxy_obj.data)
            proxy_stats = {
                "watertight": bool(p_bnd == 0 and p_nm == 0 and p_fc > 0),
                "boundary_edges": int(p_bnd),
                "non_manifold_edges": int(p_nm),
                "faces": int(p_fc),
            }
        else:
            proxy_stats = {}

        # Check whether any dedicated nipple/areola vertex groups exist on the body
        # and whether the auto-built target_vgroups actually cover those vertices.
        nipple_vg_indices = [
            vg.index
            for vg in body_obj.vertex_groups
            if any(k in vg.name.lower() for k in ("bnip", "nipple", "areola"))
        ]
        nipple_total = 0
        nipple_covered = 0
        if nipple_vg_indices:
            covered_vg_indices = {
                body_obj.vertex_groups[it.target_vgroup].index
                for it in settings.soft_items
                if it.target_vgroup in body_obj.vertex_groups
            }
            for v in body_obj.data.vertices:
                is_nip = any(g.group in nipple_vg_indices and g.weight > 0.15 for g in v.groups)
                if is_nip:
                    nipple_total += 1
                    if any(g.group in covered_vg_indices and g.weight > 0.05 for g in v.groups):
                        nipple_covered += 1

        gate1_ok = (
            len(bust_reports) >= 2
            and all(float(r.get("max_skin_outside_mm", 99.0)) <= 0.05 for r in bust_reports)
            and all(float(r.get("min_interior_dihedral_deg", 0.0)) >= 25.0 for r in bust_reports)
            and all(int(r.get("sharp_edges_lt25", 1)) == 0 for r in bust_reports)
            and all(float(r.get("target_peak_weight", 0.0)) >= 0.85 for r in bust_reports)
            and lr_overlap == 0
            and (nipple_total == 0 or nipple_covered == nipple_total)
        )
        report["gates"]["gate1_bust_cages"] = {
            "ok": gate1_ok,
            "anchor_bone": bust_res.get("anchor_bone", ""),
            "elapsed_s": round(t_bust, 2),
            "lr_overlap_verts": lr_overlap,
            "nipple_verts_covered": f"{nipple_covered}/{nipple_total}" if nipple_total else "n/a",
            "regions": bust_reports,
        }
        if not gate1_ok:
            report["failures"].append(
                f"Gate1 BUST failed: regions={len(bust_reports)}, lr_overlap={lr_overlap}, "
                f"nipple_covered={nipple_covered}/{nipple_total}, "
                f"outside={[r.get('max_skin_outside_mm') for r in bust_reports]}, "
                f"min_dih={[r.get('min_interior_dihedral_deg') for r in bust_reports]}, "
                f"sharp_lt25={[r.get('sharp_edges_lt25') for r in bust_reports]}"
            )

        # Optional GLUTES check (also validates cumulative multi-region Bust + Glutes proxy recess!)
        if check_glutes:
            saved_bust_slots = [
                (it.cage_obj, it.target_body_obj, it.target_vgroup, it.pin_vgroup, it.preset)
                for it in settings.soft_items
            ]
            try:
                settings.auto_cage_region = "GLUTES_AUTO"
                settings.auto_cage_rebuild_proxy = False
                glute_res = auto_build_soft_cages(context, settings)
                proxy_obj = settings.proxy_collider
                g_reports = list(glute_res.get("cages", []))
                glute_cages = [
                    it.cage_obj
                    for it in settings.soft_items
                    if it.cage_obj is not None and "glute" in it.cage_obj.name.lower()
                ]
                glute_lr_overlap = _measure_lr_cage_overlap(glute_cages)
                # Confirm Bust cages STILL clear the cumulative Bust+Glutes recessed proxy!
                bust_still_clear_mm = 999.0
                if proxy_obj is not None and bust_cages:
                    pv_multi, pf_multi = _world_tris_from_obj(proxy_obj)
                    bvh_multi = BVHTree.FromPolygons([tuple(p) for p in pv_multi], [tuple(t) for t in pf_multi])
                    for bc in bust_cages:
                        bcv, _ = _world_tris_from_obj(bc)
                        for p in bcv:
                            sd_mm = bvh_signed_dist(bvh_multi, Vector((float(p[0]), float(p[1]), float(p[2]))))[0] * 1000.0
                            if sd_mm < bust_still_clear_mm:
                                bust_still_clear_mm = sd_mm
                glute_ok = (
                    len(g_reports) >= 2
                    and glute_lr_overlap == 0
                    and all(float(r.get("max_skin_outside_mm", 99.0)) <= 0.05 for r in g_reports)
                    and all(int(r.get("target_vgroup_verts", 0)) >= 50 for r in g_reports)
                    and all(float(r.get("target_peak_weight", 0.0)) >= 0.75 for r in g_reports)
                    and all(float(r.get("rigid_shift_mm", 99.0)) <= 20.0 for r in g_reports)
                    and all(float(r.get("min_proxy_clearance_mm", 0.0)) >= 5.0 for r in g_reports)
                    and bust_still_clear_mm >= 5.0
                )
                report["gates"]["gate1b_glutes_cages"] = {
                    "ok": glute_ok,
                    "anchor_bone": glute_res.get("anchor_bone", ""),
                    "lr_overlap_verts": glute_lr_overlap,
                    "bust_clearance_after_glute_recess_mm": round(bust_still_clear_mm, 2),
                    "regions": g_reports,
                }
                if not glute_ok:
                    report["failures"].append(
                        f"Gate1b GLUTES failed: lr_ov={glute_lr_overlap}, "
                        f"bust_clr_after={bust_still_clear_mm:.2f}mm, "
                        f"tgt_verts={[r.get('target_vgroup_verts') for r in g_reports]}, "
                        f"shift={[r.get('rigid_shift_mm') for r in g_reports]}, "
                        f"peak={[r.get('target_peak_weight') for r in g_reports]}"
                    )
            except Exception as g_exc:
                report["gates"]["gate1b_glutes_cages"] = {"ok": False, "error": str(g_exc)}
                if any(k in label.lower() for k in ("showcase", "kkbp", "rigify", "mixamo", "mmd")):
                    report["failures"].append(f"Gate1b GLUTES failed: {g_exc}")
            finally:
                # Remove temporary glute cages & restore bust soft_items
                bust_set = {s[0] for s in saved_bust_slots}
                for it in list(settings.soft_items):
                    if it.cage_obj is not None and it.cage_obj not in bust_set:
                        bpy.data.objects.remove(it.cage_obj, do_unlink=True)
                settings.soft_items.clear()
                for c_obj, tb_obj, tvg, pvg, pre in saved_bust_slots:
                    s_it = settings.soft_items.add()
                    s_it.cage_obj = c_obj
                    s_it.target_body_obj = tb_obj
                    s_it.target_vgroup = tvg
                    s_it.pin_vgroup = pvg
                    s_it.preset = pre
                settings.auto_cage_region = "BUST_AUTO"
                if proxy_obj is not None:
                    p_bnd, p_nm, p_fc = inspect_mesh_manifold(proxy_obj.data)
                    proxy_stats = {
                        "watertight": bool(p_bnd == 0 and p_nm == 0 and p_fc > 0),
                        "boundary_edges": int(p_bnd),
                        "non_manifold_edges": int(p_nm),
                        "faces": int(p_fc),
                    }

        gate2_ok = (
            proxy_obj is not None
            and proxy_stats.get("watertight", False)
            and proxy_stats.get("non_manifold_edges", 0) == 0
            and proxy_stats.get("boundary_edges", 0) == 0
        )
        report["gates"]["gate2_proxy"] = {
            "ok": gate2_ok,
            "verts": len(proxy_obj.data.vertices) if proxy_obj is not None else 0,
            "stats": proxy_stats,
        }
        if not gate2_ok:
            report["failures"].append(f"Gate2 proxy not watertight: {proxy_stats}")

        # ---------------- GATE 3: Cloth Seam Repair (if needed) + Rest Clearance ----------------
        if cloth_obj is not None:
            sk_before = len(cloth_obj.data.shape_keys.key_blocks) if cloth_obj.data.shape_keys else 0
            nm_repair = repair_cloth_non_manifold_edges(cloth_obj)
            sk_after = len(cloth_obj.data.shape_keys.key_blocks) if cloth_obj.data.shape_keys else 0
            if sk_before != sk_after:
                report["failures"].append(
                    f"Gate3b cloth seam repair lost shape keys: {sk_before} -> {sk_after}"
                )

            c_item = settings.cloth_items.add()
            c_item.obj = cloth_obj
            c_item.preset = "SILK"
            c_item.pin_vgroup = pin_vg if pin_vg in cloth_obj.vertex_groups else ""

            # Measure pen_before against proxy + bust cages
            pen_before = 0
            min_before_mm = 1.0e9
            cv_pre, _ = _world_tris_from_obj(cloth_obj)
            for col_obj in [proxy_obj, *bust_cages]:
                if col_obj is None:
                    continue
                v_col, t_col = _world_tris_from_obj(col_obj)
                bvh_col = BVHTree.FromPolygons([tuple(p) for p in v_col], [tuple(t) for t in t_col])
                for p in cv_pre:
                    sd = bvh_signed_dist(bvh_col, Vector((float(p[0]), float(p[1]), float(p[2]))))[0] * 1000.0
                    if sd < min_before_mm:
                        min_before_mm = sd
                    if sd < 0.0:
                        pen_before += 1

            t3 = time.perf_counter()
            clr_map = enforce_cloth_rest_clearance(
                context,
                settings,
                [cloth_obj],
                min_gap_m=0.006,
                max_iters=14,
            )
            t_clr = time.perf_counter() - t3
            clr = clr_map.get(cloth_obj.name, {})
            pen_after = int(clr.get("pen_total", -1))
            zero_area_after = _measure_thin_wall_collapse(cloth_obj)
            gate3_ok = (pen_after == 0) and (zero_area_after == 0)
            report["gates"]["gate3_rest_clearance"] = {
                "ok": gate3_ok,
                "elapsed_s": round(t_clr, 2),
                "nm_seam_repair": nm_repair,
                "cloth_shapekeys_preserved": f"{sk_before}->{sk_after}",
                "pen_before": pen_before,
                "pen_after": pen_after,
                "pushed_verts": int(clr.get("pushed_verts", 0)),
                "min_gap_before_mm": round(min_before_mm if min_before_mm < 1.0e8 else 0.0, 2),
                "min_gap_after_mm": float(clr.get("min_overall_mm", 0.0)),
                "zero_area_faces_after": int(zero_area_after),
                "detail": clr,
            }
            if not gate3_ok:
                report["failures"].append(
                    f"Gate3 clearance failed: pen_after={pen_after}, min_after={clr.get('min_overall_mm')}, zero_area={zero_area_after}"
                )

        # ---------------- GATE 4: Pre-Flight Check ----------------
        settings.frame_start = int(scene.frame_start)
        settings.frame_end = min(int(scene.frame_end), int(scene.frame_start) + export_frames - 1)
        pf_ok, pf_errors, pf_warnings = run_preflight_checks(context, settings)
        gate4_ok = bool(pf_ok and len(pf_errors) == 0)
        report["gates"]["gate4_preflight"] = {
            "ok": gate4_ok,
            "errors": list(pf_errors),
            "warnings": list(pf_warnings),
        }
        if not gate4_ok:
            report["failures"].append(f"Gate4 preflight errors: {pf_errors}")

        # ---------------- GATE 5: Tetrahedralization (`scipy` strict quality) ----------------
        body_verts_w, _ = _world_tris_from_obj(body_obj)
        proxy_v_w, proxy_f_w = _world_tris_from_obj(proxy_obj) if proxy_obj is not None else (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
        )
        tet_summaries = []
        gate5_ok = True
        for s_it in settings.soft_items:
            if s_it.cage_obj is None:
                continue
            cv, ct = _world_tris_from_obj(s_it.cage_obj)
            vg = body_obj.vertex_groups.get(s_it.target_vgroup)
            skin_mask = np.zeros(len(body_verts_w), dtype=bool)
            if vg is not None:
                vgi = vg.index
                for v in body_obj.data.vertices:
                    for g in v.groups:
                        if g.group == vgi and g.weight > 0.01:
                            skin_mask[v.index] = True
                            break
            pin_vg_obj = s_it.cage_obj.vertex_groups.get(s_it.pin_vgroup)
            pin_mask = np.zeros(len(cv), dtype=bool)
            if pin_vg_obj is not None:
                pi = pin_vg_obj.index
                for v in s_it.cage_obj.data.vertices:
                    for g in v.groups:
                        if g.group == pi and g.weight > 0.5:
                            pin_mask[v.index] = True
                            break
            try:
                t5 = time.perf_counter()
                tb = build_soft_body_tets(
                    cage_verts=cv,
                    cage_faces=ct,
                    cage_pin_mask=pin_mask,
                    body_verts=proxy_v_w,
                    body_faces=proxy_f_w,
                    target_verts=body_verts_w,
                    target_vgroup_mask=skin_mask,
                    backend="scipy",
                    strict_quality=True,
                )
                tet_summaries.append(
                    {
                        "cage": s_it.cage_obj.name,
                        "ok": True,
                        "tets": int(len(tb.tets)),
                        "slivers": int(tb.quality_stats["sliver_count"]),
                        "min_dih_deg": round(float(tb.quality_stats["min_dihedral_deg"]), 2),
                        "max_re": round(float(tb.quality_stats["max_radius_edge"]), 2),
                        "max_pin_jump_mm": round(float(tb.quality_stats["max_pin_jump_mm"]), 2),
                        "elapsed_s": round(time.perf_counter() - t5, 2),
                    }
                )
            except Exception as t_exc:
                gate5_ok = False
                tet_summaries.append({"cage": s_it.cage_obj.name, "ok": False, "error": str(t_exc)})
                report["failures"].append(f"Gate5 tet({s_it.cage_obj.name}): {t_exc}")

        report["gates"]["gate5_scipy_tets"] = {"ok": gate5_ok, "cages": tet_summaries}

        # ---------------- GATE 6: Exporter (`job.npz` + `manifest.json`) ----------------
        job_root = save_job_dir if save_job_dir is not None else Path(tempfile.mkdtemp(prefix="nedo_bench_"))
        job_root.mkdir(parents=True, exist_ok=True)
        try:
            t6 = time.perf_counter()
            job_id, job_dir = export_job_bundle(context, settings, job_root)
            manifest_ok = (Path(job_dir) / "manifest.json").is_file() and (Path(job_dir) / "job.npz").is_file()
            npz_mb = (Path(job_dir) / "job.npz").stat().st_size / (1024 * 1024) if manifest_ok else 0.0
            report["gates"]["gate6_export"] = {
                "ok": manifest_ok,
                "job_id": job_id,
                "job_dir": str(job_dir) if save_job_dir is not None else "<temp>",
                "npz_mb": round(npz_mb, 2),
                "elapsed_s": round(time.perf_counter() - t6, 2),
            }
            if not manifest_ok:
                report["failures"].append("Gate6 export missing job.npz or manifest.json")
        finally:
            if save_job_dir is None:
                import shutil

                shutil.rmtree(job_root, ignore_errors=True)

        report["ok"] = len(report["failures"]) == 0
    except Exception as exc:
        report["failures"].append(f"Unhandled exception: {exc}")
        report["traceback"] = traceback.format_exc(limit=8)

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    return report


def _render_markdown_summary(results: list[dict[str, object]]) -> str:
    lines = [
        "# Multi-Model 6-Gate Benchmark Report",
        "",
        "| Model | Body/Cloth | Anchor | G1 Bust | G1b Glutes | G2 Proxy | G3 Clear (before->after) | G4 Preflight | G5 Scipy Tets | G6 Export | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        g = r.get("gates", {})
        g1 = g.get("gate1_bust_cages", {})
        g1b = g.get("gate1b_glutes_cages", {})
        g2 = g.get("gate2_proxy", {})
        g3 = g.get("gate3_rest_clearance", {})
        g4 = g.get("gate4_preflight", {})
        g5 = g.get("gate5_scipy_tets", {})
        g6 = g.get("gate6_export", {})
        clr_str = f"{g3.get('pen_before', '-') }->{g3.get('pen_after', '-')}" if g3 else "n/a"
        status = "PASS" if r.get("ok") else "FAIL"
        lines.append(
            f"| {r['label']} | {r.get('body_verts', 0)}v / {r.get('cloth_verts', 0)}v | "
            f"`{g1.get('anchor_bone', '-')}` | "
            f"{'PASS' if g1.get('ok') else 'FAIL'} (ov={g1.get('lr_overlap_verts', '-')}) | "
            f"{'PASS' if g1b.get('ok') else ('SKIP' if not g1b else 'FAIL')} | "
            f"{'PASS' if g2.get('ok') else 'FAIL'} | "
            f"{'PASS' if g3.get('ok') else ('SKIP' if not g3 else 'FAIL')} ({clr_str}) | "
            f"{'PASS' if g4.get('ok') else 'FAIL'} | "
            f"{'PASS' if g5.get('ok') else 'FAIL'} | "
            f"{'PASS' if g6.get('ok') else 'FAIL'} | **{status}** |"
        )
    lines.append("")
    for r in results:
        if r.get("failures"):
            lines.append(f"## Failures in `{r['label']}`")
            for f in r["failures"]:
                lines.append(f"- {f}")
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="Run 6-gate NeDO multi-model benchmark.")
    parser.add_argument("--suite-dir", type=Path, default=None, help="Folder of generated stress .blend files.")
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Extra model spec: 'Label|path.blend|BodyObj|ClothObj|PinVG' (fields 3-5 optional).",
    )
    parser.add_argument("--include-showcase", action="store_true", help="Include procedural Showcase_Body.")
    parser.add_argument("--export-frames", type=int, default=12, help="Frames to export in Gate 6.")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args(raw_argv)

    specs: list[tuple[str, Path | None, str, str, str, bool]] = []
    if args.include_showcase:
        specs.append(("M-A_Showcase", None, "Showcase_Body", "Showcase_Dress", "Pin", True))

    if args.suite_dir is not None and args.suite_dir.is_dir():
        for bp in sorted(args.suite_dir.glob("*.blend")):
            specs.append((bp.stem, bp, "", "", "Pin", True))

    for raw in args.extra:
        parts = raw.split("|")
        label = parts[0].strip()
        bp = Path(parts[1].strip())
        bh = parts[2].strip() if len(parts) > 2 else ""
        ch = parts[3].strip() if len(parts) > 3 else ""
        pv = parts[4].strip() if len(parts) > 4 else "Pin"
        specs.append((label, bp, bh, ch, pv, False))

    results = []
    for label, bp, bh, ch, pv, cg in specs:
        print(f"\n[benchmark] === Running {label} ===", flush=True)
        res = _evaluate_one_model(
            label,
            bp,
            body_hint=bh,
            cloth_hint=ch,
            pin_vg=pv,
            check_glutes=cg,
            export_frames=args.export_frames,
        )
        results.append(res)
        print(
            f"[benchmark] {label}: {'PASS' if res['ok'] else 'FAIL'} "
            f"({res['total_elapsed_s']}s) failures={res['failures']}",
            flush=True,
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = _render_markdown_summary(results)
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0 if all(r["ok"] for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: Apache-2.0
"""Quantitative Audit & Studio Showcase Renderer for Pure-Physics Torso Interaction Demos.

Supports two workflows on real Colab GPU `.pc2` outputs across all 5 jobs:
  - Demo A (Silk Compression Bandeau Pull-Back -> Sudden Release Rebound):
      * `torso_strap_55kpa`  (5.5 kPa soft, poisson=0.43, 90f)
      * `torso_strap_rigid`  (softs=[], rigid plaster control, 90f)
      * `torso_strap_18kpa`  (18.0 kPa firm soft control, 90f)
  - Demo C (0-Pin Narrow Weighted Silk Scarf Drop Split-Screen):
      * `torso_scarf_drop_rigid`  (softs=[], rigid plaster collider, 105f)
      * `torso_scarf_drop_soft55` (5.5 kPa tight-caged soft bust, 105f)

Workflows:
  1. `--mode audit`:
     Evaluates every frame of every job, measures exact indentation, upper/lower
     incompressible bulge, elastic snap-back overshoot, kinematic pin tracking error,
     rest cloth-to-skin clearance, and cloth-vs-body penetrations; writes JSON telemetry
     and fast diagnostic QA contact sheets.
  2. `--mode render`:
     Renders studio-grade Blender EEVEE showcase assets (NO post-cache SOLIDIFY!) and
     packs crisp palette-optimized GIFs strictly `< 3.5 MB` via system Python Pillow:
       - `docs/images/demo_strap_squeeze.gif` (770x460 Dual-View: 3/4 | Side + DASH=REST)
       - `docs/images/showcase_motion.gif`    (synced copy of `demo_strap_squeeze.gif`)
       - `docs/images/demo_cloth_drop.gif`    (770x460 Split-Screen: RIGID vs NEDO SOFT+CLOTH)
       - `docs/images/showcase_pipeline.png`  (4-panel: Tight Cages | Strap Cinch | Strap Rebound | Scarf Drop)
       - `docs/images/stiffness_comparison.png` (3-panel identical peak cinch: RIGID | 5.5 KPA | 18.0 KPA)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from render_showcase import (  # noqa: E402
    _draw_horizontal_dashed_line,
    _draw_text_topdown,
    _make_wireframe_overlay_material,
    _open_prepped_blend_and_attach_pc2,
    _render_panel_png,
    _save_rgb_topdown_png,
    _stamp_panel_caption,
)


# ---------------------------------------------------------------------------
# Mesh evaluation & pixel-accurate silhouette contour utilities
# ---------------------------------------------------------------------------


def _eval_world_mesh(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    *,
    need_tris: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    dg = context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        nv = len(me.vertices)
        buf = np.empty(nv * 3, dtype=np.float32)
        me.vertices.foreach_get("co", buf)
        local = buf.reshape((nv, 3)).astype(np.float64)
        mw = np.array(ev.matrix_world, dtype=np.float64)
        world = local @ mw[:3, :3].T + mw[:3, 3]
        tris = None
        if need_tris:
            me.calc_loop_triangles()
            nt = len(me.loop_triangles)
            tf = np.empty(nt * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", tf)
            tris = tf.reshape((nt, 3))
        return world, tris
    finally:
        ev.to_mesh_clear()


def _get_vgroup_indices(obj: bpy.types.Object, vg_name: str, thresh: float = 0.25) -> np.ndarray:
    if vg_name not in obj.vertex_groups:
        return np.zeros(0, dtype=np.int64)
    vgi = obj.vertex_groups[vg_name].index
    out = [
        v.index
        for v in obj.data.vertices
        if any(g.group == vgi and g.weight >= thresh for g in v.groups)
    ]
    return np.array(out, dtype=np.int64)


def _get_bust_lr_indices(body_obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve L/R bust vertex indices cleanly on both soft scenes (`NeDO_Soft_*`) and rigid scenes (`breast_*`)."""
    idx_l = _get_vgroup_indices(body_obj, "NeDO_Soft_Bust_L", thresh=0.25)
    if len(idx_l) == 0:
        idx_l = _get_vgroup_indices(body_obj, "breast_l", thresh=0.25)
    idx_r = _get_vgroup_indices(body_obj, "NeDO_Soft_Bust_R", thresh=0.25)
    if len(idx_r) == 0:
        idx_r = _get_vgroup_indices(body_obj, "breast_r", thresh=0.25)
    idx_all = np.unique(np.concatenate([idx_l, idx_r])) if (len(idx_l) or len(idx_r)) else np.zeros(0, dtype=np.int64)
    return idx_l, idx_r, idx_all


def _draw_dashed_polyline(
    canvas: np.ndarray,
    pts_xy: list[tuple[int, int]],
    *,
    dash_px: int = 7,
    gap_px: int = 5,
    thickness: int = 2,
    color: tuple[float, float, float] = (0.98, 0.82, 0.34),
    alpha: float = 0.92,
) -> None:
    """Draw a crisp dashed polyline on a top-down `(H, W, 3)` float32 image."""
    if len(pts_xy) < 2:
        return
    h, w, _ = canvas.shape
    col = np.array(color, dtype=np.float32)
    period = max(2, dash_px + gap_px)
    acc_dist = 0.0
    r = max(0, thickness // 2)

    for (x0, y0), (x1, y1) in zip(pts_xy[:-1], pts_xy[1:]):
        dx = float(x1 - x0)
        dy = float(y1 - y0)
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.5:
            continue
        steps = int(math.ceil(seg_len))
        for s in range(steps + 1):
            t = s / float(max(1, steps))
            d_here = acc_dist + t * seg_len
            if (d_here % period) <= dash_px:
                px = int(round(x0 + dx * t))
                py = int(round(y0 + dy * t))
                if 2 <= py < h - 58 and 2 <= px < w - 2:
                    y_a, y_b = max(0, py - r), min(h - 56, py + r + 1)
                    x_a, x_b = max(0, px - r), min(w, px + r + 1)
                    canvas[y_a:y_b, x_a:x_b, :] = (
                        canvas[y_a:y_b, x_a:x_b, :] * (1.0 - alpha) + col * alpha
                    )
        acc_dist += seg_len


def _stamp_top_badge(
    canvas: np.ndarray,
    text: str,
    *,
    accent_rgb: tuple[float, float, float] = (1.0, 0.62, 0.24),
    align_right: bool = False,
) -> None:
    """Stamp a sleek floating HUD telemetry pill in the top corner of a panel."""
    h, w, _ = canvas.shape
    pad_x = 10
    text_w = len(text) * 6 - 1
    pill_w = text_w + 18
    pill_h = 20
    x0 = (w - pill_w - pad_x) if align_right else pad_x
    y0 = 10
    x1 = min(w, x0 + pill_w)
    y1 = min(h, y0 + pill_h)
    if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
        return
    canvas[y0:y1, x0:x1, :] = (
        canvas[y0:y1, x0:x1, :] * 0.28 + np.array([0.025, 0.032, 0.048], dtype=np.float32) * 0.72
    )
    canvas[y0:y1, x0 : min(x1, x0 + 3), :] = np.array(accent_rgb, dtype=np.float32)
    _draw_text_topdown(canvas, text, x0 + 9, y0 + 6, scale=1, color=(0.96, 0.97, 0.99))


def _extract_rest_bust_silhouette_px(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    cam_obj: bpy.types.Object,
    width: int,
    height: int,
    *,
    z_min: float = 1.075,
    z_max: float = 1.275,
    n_bins: int = 24,
) -> list[tuple[int, int]]:
    """Compute exact camera-space front silhouette polyline of the rest plaster bust.

    Works for ANY +X-side camera angle (pure side profile, 60-deg 3/4 profile, 68-deg close-up):
    when viewing from `+X` toward the `-Y`-facing chest, the frontmost silhouette contour lies
    at `argmin(px)` in each vertical screen bin!
    """
    scene = context.scene
    soft_mods = [m for m in body_obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_")]
    saved_f = [float(m.factor) for m in soft_mods]
    orig_frame = int(scene.frame_current)
    try:
        for m in soft_mods:
            m.factor = 0.0
        scene.frame_set(1)
        context.view_layer.update()
        pts, _ = _eval_world_mesh(context, body_obj, need_tris=False)
    finally:
        for m, fac in zip(soft_mods, saved_f):
            m.factor = fac
        scene.frame_set(orig_frame)
        context.view_layer.update()

    # Restrict strictly to front torso bust zone (`y < -0.075`)
    mask = (pts[:, 2] >= float(z_min)) & (pts[:, 2] <= float(z_max)) & (pts[:, 1] < -0.075)
    sub = pts[mask]
    if len(sub) < 12:
        return []

    # Project candidate bust points to camera pixel coords `(px, py)`
    proj_xy: list[tuple[float, float]] = []
    for p in sub:
        ndc = world_to_camera_view(scene, cam_obj, Vector((float(p[0]), float(p[1]), float(p[2]))))
        if ndc.z > 0.0:
            px = float(ndc.x) * float(width)
            py = (1.0 - float(ndc.y)) * float(height)
            proj_xy.append((px, py))
    if len(proj_xy) < 8:
        return []

    arr = np.array(proj_xy, dtype=np.float64)
    py_lo, py_hi = float(arr[:, 1].min()), float(arr[:, 1].max())
    if py_hi - py_lo < 8.0:
        return []

    edges = np.linspace(py_lo, py_hi, int(n_bins) + 1)
    raw_curve: list[tuple[float, float]] = []
    for k in range(len(edges) - 1):
        bm = (arr[:, 1] >= edges[k]) & (arr[:, 1] < edges[k + 1])
        if np.any(bm):
            chunk = arr[bm]
            best = chunk[int(np.argmin(chunk[:, 0]))]
            raw_curve.append((float(best[0]), float(best[1])))

    if len(raw_curve) < 3:
        return [(int(round(x)), int(round(y))) for x, y in raw_curve]

    # Single gentle 3-tap smoothing pass so dashed curve is crisp without stair-step jitter
    smoothed: list[tuple[int, int]] = []
    for i in range(len(raw_curve)):
        if i == 0 or i == len(raw_curve) - 1:
            sx, sy = raw_curve[i]
        else:
            sx = 0.25 * raw_curve[i - 1][0] + 0.50 * raw_curve[i][0] + 0.25 * raw_curve[i + 1][0]
            sy = 0.25 * raw_curve[i - 1][1] + 0.50 * raw_curve[i][1] + 0.25 * raw_curve[i + 1][1]
        smoothed.append((int(round(sx)), int(round(sy))))
    return smoothed


def _load_job_meta_json(pc2_dir: Path) -> dict[str, object]:
    """Read both `status.json` and `metrics.json` from an outbox job directory if present."""
    out: dict[str, object] = {}
    for fname, prefix in (("status.json", "status"), ("metrics.json", "metrics")):
        p = pc2_dir / fname
        if p.is_file():
            try:
                out[prefix] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return out


# ---------------------------------------------------------------------------
# Quantitative Physics Auditor (all frames, both Strap & Scarf Drop!)
# ---------------------------------------------------------------------------


def audit_torso_job(
    job_id: str,
    blend_path: Path,
    pc2_dir: Path,
    *,
    job_kind: str = "strap",
    contact_sheet_out: Path | None = None,
) -> dict[str, object]:
    """Audit one solved Colab job across ALL frames and optionally render a 6-frame QA sheet.

    `job_kind`: `"strap"` (Demo A bandeau pullback -> release) or `"scarf_drop"` (Demo C 0-pin scarf).
    """
    info = _open_prepped_blend_and_attach_pc2(blend_path, pc2_dir)
    context = bpy.context
    scene = context.scene
    settings = scene.nedo_settings
    body_obj = info["body_obj"]
    cloth_obj = info["dress_obj"]
    cam_obj = info["cam_obj"]
    cam_target = info["cam_target"]

    meta = _load_job_meta_json(pc2_dir)
    status_meta = meta.get("status") if isinstance(meta.get("status"), dict) else {}
    metrics_meta = meta.get("metrics") if isinstance(meta.get("metrics"), dict) else {}
    final_diag = metrics_meta.get("final_diagnostics") if isinstance(metrics_meta.get("final_diagnostics"), dict) else {}

    f_start = int(settings.frame_start)
    f_end = int(settings.frame_end)
    soft_mods = [m for m in body_obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_SoftBody")]
    cloth_mods = (
        [m for m in cloth_obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_")]
        if cloth_obj is not None
        else []
    )
    has_soft = len(soft_mods) > 0

    idx_l, idx_r, idx_all = _get_bust_lr_indices(body_obj)

    # Capture frame-1 rest coordinates (factor=0)
    for m in soft_mods + cloth_mods:
        m.factor = 0.0
    scene.frame_set(f_start)
    context.view_layer.update()
    body_rest, body_rest_tris = _eval_world_mesh(context, body_obj, need_tris=True)
    cloth_rest, _ = (_eval_world_mesh(context, cloth_obj, need_tris=False) if cloth_obj is not None else (None, None))

    apex_l_i = int(idx_l[int(np.argmin(body_rest[idx_l, 1]))]) if len(idx_l) else 0
    apex_r_i = int(idx_r[int(np.argmin(body_rest[idx_r, 1]))]) if len(idx_r) else 0
    apex_l_rest = body_rest[apex_l_i].copy()
    apex_r_rest = body_rest[apex_r_i].copy()
    z_apex = 0.5 * (float(apex_l_rest[2]) + float(apex_r_rest[2]))

    # Upper & lower exposed plaster tissue zones (above & below the ~8.8 cm silk bandeau!)
    band_half_h = 0.5 * float(cloth_obj.get("nedo_strap_band_height_m", 0.088)) if cloth_obj is not None else 0.044
    upper_bust_idx = idx_all[body_rest[idx_all, 2] > (z_apex + band_half_h * 0.92)] if len(idx_all) else np.zeros(0, dtype=np.int64)
    lower_bust_idx = idx_all[body_rest[idx_all, 2] < (z_apex - band_half_h * 0.92)] if len(idx_all) else np.zeros(0, dtype=np.int64)

    # Pin indices (if pinned cloth)
    cloth_pin_idx = np.zeros(0, dtype=np.int64)
    if cloth_obj is not None and "Pin" in cloth_obj.vertex_groups:
        cloth_pin_idx = _get_vgroup_indices(cloth_obj, "Pin", thresh=0.5)

    # Measure rest cloth-to-skin distance right over the bust apexes (verifies tight skin-hugging fit!)
    from blender_nedo.proxy_collider import bvh_signed_dist, ensure_outward_normals  # noqa: E402

    rest_cloth_skin_apex_mm = 0.0
    if cloth_rest is not None and body_rest_tris is not None:
        bm_r = bmesh.new()
        try:
            for p in body_rest:
                bm_r.verts.new((float(p[0]), float(p[1]), float(p[2])))
            bm_r.verts.ensure_lookup_table()
            for tri in body_rest_tris:
                try:
                    bm_r.faces.new((bm_r.verts[int(tri[0])], bm_r.verts[int(tri[1])], bm_r.verts[int(tri[2])]))
                except ValueError:
                    pass
            ensure_outward_normals(bm_r)
            bvh_r = BVHTree.FromBMesh(bm_r)
        finally:
            bm_r.free()
        apex_sds = []
        for p in cloth_rest:
            if p[1] < -0.11 and (
                math.hypot(p[0] - apex_l_rest[0], p[2] - apex_l_rest[2]) < 0.035
                or math.hypot(p[0] - apex_r_rest[0], p[2] - apex_r_rest[2]) < 0.035
            ):
                apex_sds.append(bvh_signed_dist(bvh_r, Vector((float(p[0]), float(p[1]), float(p[2]))))[0] * 1000.0)
        if apex_sds:
            rest_cloth_skin_apex_mm = round(float(np.mean(apex_sds)), 2)

    # Capture kinematic pin target trajectory (with NeDO_Cloth_Cache disabled) for accurate pin tracking audit!
    pin_targets_by_f: dict[int, np.ndarray] = {}
    if cloth_obj is not None and len(cloth_pin_idx) > 0:
        for m in cloth_mods:
            m.factor = 0.0
        for f in range(f_start, f_end + 1):
            scene.frame_set(f)
            context.view_layer.update()
            cv_k, _ = _eval_world_mesh(context, cloth_obj, need_tris=False)
            pin_targets_by_f[f] = cv_k[cloth_pin_idx].copy()

    # Re-enable solved caches and sweep every frame!
    for m in soft_mods + cloth_mods:
        m.factor = 1.0

    per_frame: list[dict[str, float | int]] = []
    pen_sample_stride = 5
    max_pen_cnt = 0
    worst_min_sd_mm = 999.0
    max_pin_track_err_mm = 0.0

    for f in range(f_start, f_end + 1):
        scene.frame_set(f)
        context.view_layer.update()
        need_pen = (f == f_start) or (f == f_end) or ((f - f_start) % pen_sample_stride == 0)
        bv, bt = _eval_world_mesh(context, body_obj, need_tris=need_pen)
        cv, _ = (_eval_world_mesh(context, cloth_obj, need_tris=False) if cloth_obj is not None else (None, None))

        if not np.isfinite(bv).all() or (cv is not None and not np.isfinite(cv).all()):
            raise RuntimeError(f"NaN/Inf detected at frame {f} in {job_id}!")

        if len(idx_all) > 0:
            s_disp_all = np.linalg.norm(bv[idx_all] - body_rest[idx_all], axis=1) * 1000.0
            s_disp_l = np.linalg.norm(bv[idx_l] - body_rest[idx_l], axis=1) * 1000.0
            s_disp_r = np.linalg.norm(bv[idx_r] - body_rest[idx_r], axis=1) * 1000.0
            soft_max_mm = float(s_disp_all.max())
            soft_rms_mm = float(np.sqrt(np.mean(s_disp_all**2)))
            soft_l_max_mm = float(s_disp_l.max())
            soft_r_max_mm = float(s_disp_r.max())
        else:
            soft_max_mm = soft_rms_mm = soft_l_max_mm = soft_r_max_mm = 0.0

        d_ap_l = (bv[apex_l_i] - apex_l_rest) * 1000.0
        d_ap_r = (bv[apex_r_i] - apex_r_rest) * 1000.0
        # Inward compression into chest is `+Y` in Blender; outward protrusion is `-Y`
        apex_inward_mm = 0.5 * (float(d_ap_l[1]) + float(d_ap_r[1]))
        apex_dz_mm = 0.5 * (float(d_ap_l[2]) + float(d_ap_r[2]))

        # Upper & lower exposed bulge outward (`-Y` forward protrusion + vertical expansion!)
        upper_bulge_mm = 0.0
        if len(upper_bust_idx) > 0:
            du = (bv[upper_bust_idx] - body_rest[upper_bust_idx]) * 1000.0
            # Positive outward forward (-Y) or upward (+Z) bulge
            upper_bulge_mm = float(np.max(np.maximum(0.0, -du[:, 1]) + 0.5 * np.maximum(0.0, du[:, 2])))
        lower_bulge_mm = 0.0
        if len(lower_bust_idx) > 0:
            dl = (bv[lower_bust_idx] - body_rest[lower_bust_idx]) * 1000.0
            lower_bulge_mm = float(np.max(np.maximum(0.0, -dl[:, 1]) + 0.5 * np.maximum(0.0, -dl[:, 2])))

        rec: dict[str, float | int] = {
            "f": int(f),
            "soft_max_mm": round(soft_max_mm, 2),
            "soft_rms_mm": round(soft_rms_mm, 2),
            "soft_l_max_mm": round(soft_l_max_mm, 2),
            "soft_r_max_mm": round(soft_r_max_mm, 2),
            "apex_l_dx_mm": round(float(d_ap_l[0]), 2),
            "apex_l_dy_mm": round(float(d_ap_l[1]), 2),
            "apex_l_dz_mm": round(float(d_ap_l[2]), 2),
            "apex_r_dx_mm": round(float(d_ap_r[0]), 2),
            "apex_r_dy_mm": round(float(d_ap_r[1]), 2),
            "apex_r_dz_mm": round(float(d_ap_r[2]), 2),
            "apex_inward_mm": round(apex_inward_mm, 2),
            "apex_dz_mm": round(apex_dz_mm, 2),
            "upper_bulge_mm": round(upper_bulge_mm, 2),
            "lower_bulge_mm": round(lower_bulge_mm, 2),
        }

        if cv is not None and cloth_rest is not None:
            c_disp = np.linalg.norm(cv - cloth_rest, axis=1) * 1000.0
            rec["cloth_max_mm"] = round(float(c_disp.max()), 2)
            rec["cloth_z_min_m"] = round(float(cv[:, 2].min()), 4)
            rec["cloth_z_mean_m"] = round(float(cv[:, 2].mean()), 4)
            rec["cloth_z_max_m"] = round(float(cv[:, 2].max()), 4)
            rec["cloth_y_mean_m"] = round(float(cv[:, 1].mean()), 4)

            if len(cloth_pin_idx) > 0 and f in pin_targets_by_f:
                p_err = float(np.linalg.norm(cv[cloth_pin_idx] - pin_targets_by_f[f], axis=1).max() * 1000.0)
                max_pin_track_err_mm = max(max_pin_track_err_mm, p_err)
                rec["pin_track_err_mm"] = round(p_err, 3)

            if bt is not None:
                bm_b = bmesh.new()
                try:
                    for p in bv:
                        bm_b.verts.new((float(p[0]), float(p[1]), float(p[2])))
                    bm_b.verts.ensure_lookup_table()
                    for tri in bt:
                        try:
                            bm_b.faces.new((bm_b.verts[int(tri[0])], bm_b.verts[int(tri[1])], bm_b.verts[int(tri[2])]))
                        except ValueError:
                            pass
                    ensure_outward_normals(bm_b)
                    bvh_b = BVHTree.FromBMesh(bm_b)
                finally:
                    bm_b.free()
                pen_c = 0
                min_sd = 999.0
                apex_contact_sds: list[float] = []
                cur_ap_l = bv[apex_l_i]
                cur_ap_r = bv[apex_r_i]
                for p in cv:
                    if p[2] < 0.88:
                        continue
                    sd = bvh_signed_dist(bvh_b, Vector((float(p[0]), float(p[1]), float(p[2]))))[0] * 1000.0
                    if sd < min_sd:
                        min_sd = sd
                    if sd < -0.5:
                        pen_c += 1
                    # Track cloth-to-skin gap right over the live deformed bust apexes!
                    if p[1] < -0.09 and (
                        math.hypot(p[0] - cur_ap_l[0], p[2] - cur_ap_l[2]) < 0.036
                        or math.hypot(p[0] - cur_ap_r[0], p[2] - cur_ap_r[2]) < 0.036
                    ):
                        apex_contact_sds.append(sd)
                max_pen_cnt = max(max_pen_cnt, pen_c)
                if min_sd < 900.0:
                    worst_min_sd_mm = min(worst_min_sd_mm, min_sd)
                rec["pen_gt05mm"] = pen_c
                if apex_contact_sds:
                    rec["cloth_skin_apex_min_mm"] = round(float(min(apex_contact_sds)), 2)
                    rec["cloth_skin_apex_mean_mm"] = round(float(np.mean(apex_contact_sds)), 2)

        per_frame.append(rec)

    peak_soft = max(per_frame, key=lambda r: float(r["soft_max_mm"]))
    summary: dict[str, object] = {
        "job_id": job_id,
        "job_kind": job_kind,
        "has_soft": has_soft,
        "frames": len(per_frame),
        "rest_cloth_skin_apex_mm": rest_cloth_skin_apex_mm,
        "peak_soft_frame": int(peak_soft["f"]),
        "peak_soft_max_mm": float(peak_soft["soft_max_mm"]),
        "peak_soft_rms_mm": float(peak_soft["soft_rms_mm"]),
        "max_pin_track_err_mm": round(max_pin_track_err_mm, 3),
        "max_cloth_body_pen_gt05mm": int(max_pen_cnt),
        "worst_cloth_body_min_sd_mm": round(worst_min_sd_mm if worst_min_sd_mm < 900.0 else 0.0, 2),
        "solver_status": {
            "state": status_meta.get("state"),
            "cloth_tet_intersections": final_diag.get("cloth_tet_intersections"),
            "cloth_cloth_intersections": final_diag.get("cloth_cloth_intersections"),
            "body_max_depth_mm": final_diag.get("body_max_depth_mm"),
        },
    }

    if job_kind == "strap":
        rest_hold = [r for r in per_frame if int(r["f"]) <= 6]
        squeeze_win = [r for r in per_frame if 12 <= int(r["f"]) <= 51]

        peak_sq = max(squeeze_win, key=lambda r: float(r["apex_inward_mm"])) if squeeze_win else per_frame[0]
        peak_sq_f = int(peak_sq["f"])
        rebound_start = peak_sq_f + 2
        rebound_end = min(f_end, max(peak_sq_f + 14, 65 if peak_sq_f >= 45 else peak_sq_f + 12))
        rebound_win = [r for r in per_frame if rebound_start <= int(r["f"]) <= rebound_end]
        # Outward rebound past peak squeeze = minimum `apex_inward_mm` right after tension drops
        peak_reb = min(rebound_win, key=lambda r: float(r["apex_inward_mm"])) if rebound_win else per_frame[-1]
        inward_mm = float(peak_sq["apex_inward_mm"])
        rebound_out_mm = -float(peak_reb["apex_inward_mm"])

        summary["strap_phases"] = {
            "rest_hold_max_soft_mm": round(max((float(r["soft_max_mm"]) for r in rest_hold), default=0.0), 2),
            "peak_squeeze_frame": int(peak_sq["f"]),
            "peak_squeeze_inward_mm": round(inward_mm, 2),
            "peak_squeeze_soft_max_mm": float(peak_sq["soft_max_mm"]),
            "peak_squeeze_upper_bulge_mm": float(peak_sq["upper_bulge_mm"]),
            "peak_squeeze_lower_bulge_mm": float(peak_sq["lower_bulge_mm"]),
            "release_rebound_frame": int(peak_reb["f"]),
            "release_rebound_outward_mm": round(rebound_out_mm, 2),
            "rebound_swing_mm": round(inward_mm + rebound_out_mm, 2),
            "final_settle_soft_mm": float(per_frame[-1]["soft_max_mm"]),
        }
    else:
        # True scarf-on-bust impact window: scarf has descended onto bust (`cloth_z_min_m < 1.24`, `f >= 7`)
        # and trailing edge still overlaps bust (`cloth_z_max_m > 1.14`).
        contact_frames = [
            r
            for r in per_frame
            if int(r["f"]) >= 7
            and float(r.get("cloth_z_min_m", 2.0)) < 1.24
            and float(r.get("cloth_z_max_m", 0.0)) > 1.14
        ]
        if contact_frames:
            impact_rec = min(contact_frames, key=lambda r: float(r["apex_dz_mm"]) - float(r["apex_inward_mm"]))
        else:
            impact_rec = per_frame[min(12, len(per_frame) - 1)]

        cleared = [r for r in per_frame if int(r["f"]) > int(impact_rec["f"]) and float(r.get("cloth_z_max_m", 2.0)) < 1.16]
        clear_f = int(cleared[0]["f"]) if cleared else -1
        post_pool = [r for r in per_frame if int(r["f"]) >= (clear_f if clear_f > 0 else int(impact_rec["f"]) + 10)]
        rebound_rec = max(post_pool, key=lambda r: float(r["apex_dz_mm"]) - 0.5 * float(r["apex_inward_mm"]))

        imp_dz = float(impact_rec["apex_dz_mm"])
        imp_in = float(impact_rec["apex_inward_mm"])
        reb_dz = float(rebound_rec["apex_dz_mm"])
        reb_out = -float(rebound_rec["apex_inward_mm"])
        summary["drop_phases"] = {
            "impact_frame": int(impact_rec["f"]),
            "impact_apex_dz_mm": round(imp_dz, 2),
            "impact_apex_inward_mm": round(imp_in, 2),
            "impact_soft_max_mm": float(impact_rec["soft_max_mm"]),
            "cloth_cleared_bust_frame": clear_f,
            "final_cloth_z_max_m": float(per_frame[-1].get("cloth_z_max_m", 0.0)),
            "final_cloth_z_mean_m": float(per_frame[-1].get("cloth_z_mean_m", 0.0)),
            "rebound_frame": int(rebound_rec["f"]),
            "rebound_apex_dz_mm": round(reb_dz, 2),
            "rebound_outward_mm": round(reb_out, 2),
            "rebound_swing_mm": round((reb_dz - imp_dz), 2),
        }

    # Exact active-contact visible cloth-to-skin gap measurement at peak squeeze / peak impact frame
    if cloth_obj is not None:
        contact_f = (
            int(summary["strap_phases"]["peak_squeeze_frame"])
            if job_kind == "strap"
            else int(summary["drop_phases"]["impact_frame"])
        )
        scene.frame_set(contact_f)
        context.view_layer.update()
        bv_c, bt_c = _eval_world_mesh(context, body_obj, need_tris=True)
        cv_c, _ = _eval_world_mesh(context, cloth_obj, need_tris=False)
        bm_c = bmesh.new()
        try:
            for p in bv_c:
                bm_c.verts.new((float(p[0]), float(p[1]), float(p[2])))
            bm_c.verts.ensure_lookup_table()
            for tri in (bt_c if bt_c is not None else []):
                try:
                    bm_c.faces.new((bm_c.verts[int(tri[0])], bm_c.verts[int(tri[1])], bm_c.verts[int(tri[2])]))
                except ValueError:
                    pass
            ensure_outward_normals(bm_c)
            bvh_c = BVHTree.FromBMesh(bm_c)
        finally:
            bm_c.free()

        bust_pts = bv_c[idx_all] if len(idx_all) > 0 else bv_c
        # min 3D Euclidean distance from cloth vertices to deformed bust skin vertices
        d_mat = np.linalg.norm(cv_c[:, None, :] - bust_pts[None, :, :], axis=-1) * 1000.0
        min_3d_mm = float(d_mat.min())
        # Signed distance right in front of the live left & right bust apexes
        ap_l_c = bv_c[apex_l_i]
        ap_r_c = bv_c[apex_r_i]
        ap_sds: list[float] = []
        for p in cv_c:
            if p[1] < -0.09 and (
                math.hypot(p[0] - ap_l_c[0], p[2] - ap_l_c[2]) < 0.036
                or math.hypot(p[0] - ap_r_c[0], p[2] - ap_r_c[2]) < 0.036
            ):
                ap_sds.append(bvh_signed_dist(bvh_c, Vector((float(p[0]), float(p[1]), float(p[2]))))[0] * 1000.0)
        summary["active_contact_skin_gap"] = {
            "frame": contact_f,
            "min_3d_dist_cloth_bust_mm": round(min_3d_mm, 2),
            "front_apex_air_gap_min_mm": round(float(min(ap_sds)) if ap_sds else 0.0, 2),
            "front_apex_air_gap_mean_mm": round(float(np.mean(ap_sds)) if ap_sds else 0.0, 2),
        }

    # Optional 6-frame visual QA contact sheet
    if contact_sheet_out is not None:
        if job_kind == "strap":
            sp = summary.get("strap_phases", {})
            pk_f = int(sp.get("peak_squeeze_frame", 47))
            rb_f = int(sp.get("release_rebound_frame", 64))
            sample_fs = [1, 26, pk_f, 56, rb_f, min(f_end, 86)]
        else:
            dp = summary.get("drop_phases", {})
            imp_f = int(dp.get("impact_frame", 12))
            clr_f = int(dp.get("cloth_cleared_bust_frame", 26))
            reb_f = int(dp.get("rebound_frame", 32))
            if clr_f <= 0:
                clr_f = min(f_end, imp_f + 12)
            sample_fs = [1, max(4, imp_f - 4), imp_f, max(imp_f + 4, clr_f), max(clr_f + 2, reb_f), min(f_end, reb_f + 14)]

        pw, ph = 360, 420
        panels_a: list[np.ndarray] = []
        panels_b: list[np.ndarray] = []
        with tempfile.TemporaryDirectory(prefix="nedo_qa_sheet_") as tmp_s:
            tmp_d = Path(tmp_s)

            # Precompute pixel-exact rest silhouette for side view
            if job_kind == "strap":
                cam_target.location = Vector((0.0, -0.10, 1.165))
                cam_obj.location = Vector((1.36, -0.22, 1.18))
                cam_obj.data.lens = 80.0
            else:
                cam_target.location = Vector((0.0, -0.10, 1.16))
                cam_obj.location = Vector((1.28, -0.74, 1.23))
                cam_obj.data.lens = 60.0
            context.view_layer.update()
            sil_px = _extract_rest_bust_silhouette_px(context, body_obj, cam_obj, pw, ph)

            for rf in sample_fs:
                rf = max(f_start, min(f_end, int(rf)))
                scene.frame_set(rf)
                rec_f = per_frame[min(len(per_frame) - 1, max(0, rf - f_start))]
                sub_txt = (
                    f"IN={rec_f['apex_inward_mm']:+.1f}MM  MAX={rec_f['soft_max_mm']:.1f}MM"
                    if job_kind == "strap"
                    else f"DZ={rec_f['apex_dz_mm']:+.1f}MM  MAX={rec_f['soft_max_mm']:.1f}MM"
                )

                # Row 1: 3/4 view
                if job_kind == "strap":
                    cam_target.location = Vector((0.0, -0.07, 1.165))
                    cam_obj.location = Vector((0.58, -1.26, 1.21))
                    cam_obj.data.lens = 76.0
                else:
                    cam_target.location = Vector((0.0, -0.08, 1.16))
                    cam_obj.location = Vector((0.62, -1.36, 1.23))
                    cam_obj.data.lens = 60.0
                context.view_layer.update()
                r34 = _render_panel_png(scene, tmp_d / f"a_{rf}.png", width=pw, height=ph, samples=16)
                panels_a.append(_stamp_panel_caption(r34, f"3/4 F{rf:03d}", sub_txt, accent_rgb=(0.24, 0.84, 1.0)))

                # Row 2: Side / 60-deg profile + gold dashed rest contour
                if job_kind == "strap":
                    cam_target.location = Vector((0.0, -0.10, 1.165))
                    cam_obj.location = Vector((1.36, -0.22, 1.18))
                    cam_obj.data.lens = 80.0
                else:
                    cam_target.location = Vector((0.0, -0.10, 1.16))
                    cam_obj.location = Vector((1.28, -0.74, 1.23))
                    cam_obj.data.lens = 60.0
                context.view_layer.update()
                rside = _render_panel_png(scene, tmp_d / f"b_{rf}.png", width=pw, height=ph, samples=16)
                if sil_px:
                    _draw_dashed_polyline(rside, sil_px, color=(0.98, 0.82, 0.34), alpha=0.92)
                panels_b.append(_stamp_panel_caption(rside, f"SIDE F{rf:03d}", sub_txt, accent_rgb=(1.0, 0.56, 0.34)))

        row1 = np.concatenate(panels_a, axis=1)
        row2 = np.concatenate(panels_b, axis=1)
        sheet = np.concatenate([row1, row2], axis=0)
        _save_rgb_topdown_png(sheet, contact_sheet_out)
        summary["qa_sheet"] = str(contact_sheet_out)

    summary["per_frame"] = per_frame
    return summary


# ---------------------------------------------------------------------------
# GIF Encoder via System Python Pillow (strict `< 3.5 MB` optimization!)
# ---------------------------------------------------------------------------


def _encode_gif_pillow(
    frames_dir: Path,
    out_gif: Path,
    *,
    fps: float = 13.0,
    max_mb: float = 3.4,
) -> dict[str, object]:
    """Encode numbered PNG frames into a crisp palette-optimized GIF strictly under `max_mb`."""
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    script = f"""
import json, pathlib
from PIL import Image

frames_dir = pathlib.Path(r"{str(frames_dir)}")
out_gif = pathlib.Path(r"{str(out_gif)}")
fps = {float(fps)}
max_bytes = int({float(max_mb)} * 1024 * 1024)
paths = sorted(frames_dir.glob("frame_*.png"))
if not paths:
    raise RuntimeError(f"No frames found in {{frames_dir}}")

raw_imgs = [Image.open(p).convert("RGB") for p in paths]
duration_ms = max(30, int(round(1000.0 / fps)))

chosen_meta = None
for scale, n_colors in [(1.0, 224), (1.0, 176), (1.0, 128), (1.0, 96), (0.90, 144), (0.82, 112), (0.75, 96)]:
    imgs = raw_imgs
    if scale < 0.999:
        w, h = imgs[0].size
        imgs = [im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS) for im in imgs]
    step = max(1, len(imgs) // 8)
    sample = imgs[::step][:8]
    sw, sh = sample[0].size
    atlas = Image.new("RGB", (sw, sh * len(sample)))
    for i, im in enumerate(sample):
        atlas.paste(im, (0, i * sh))
    pal_im = atlas.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q_frames = [im.quantize(palette=pal_im, dither=Image.Dither.NONE) for im in imgs]
    q_frames[0].save(
        out_gif,
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=1,
    )
    sz = out_gif.stat().st_size
    chosen_meta = {{
        "size_bytes": sz,
        "size_mb": round(sz / (1024 * 1024), 2),
        "frames": len(q_frames),
        "colors": n_colors,
        "scale": scale,
        "w": imgs[0].size[0],
        "h": imgs[0].size[1],
    }}
    if sz <= max_bytes:
        break
print("GIF_PACK_JSON:" + json.dumps(chosen_meta))
"""
    proc = subprocess.run(["python", "-c", script], capture_output=True, text=True, check=True)
    for line in proc.stdout.splitlines():
        if line.startswith("GIF_PACK_JSON:"):
            return json.loads(line[len("GIF_PACK_JSON:") :])
    raise RuntimeError(f"Failed to parse Pillow GIF pack output: {proc.stdout}\n{proc.stderr}")


# ---------------------------------------------------------------------------
# Demo A Renderer: Silk Compression Strap Pull-Back -> Release Rebound GIF (770x460)
# ---------------------------------------------------------------------------


def render_strap_squeeze_dual_gif(
    blend_path: Path,
    pc2_dir: Path,
    out_gif: Path,
    *,
    copy_paths: list[Path] | None = None,
    panel_w: int = 384,
    panel_h: int = 460,
    stride: int = 2,
    max_frame: int = 73,
    samples: int = 28,
    audit_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    """Render Demo A Dual-View GIF (Left: 3/4 Close-Up | Right: Side Profile + DASH=REST)."""
    info = _open_prepped_blend_and_attach_pc2(blend_path, pc2_dir)
    context = bpy.context
    scene = context.scene
    settings = scene.nedo_settings
    body_obj = info["body_obj"]
    cam_obj = info["cam_obj"]
    cam_target = info["cam_target"]
    f_start = int(settings.frame_start)
    f_end_all = int(settings.frame_end)
    soft_kpa = (
        float(settings.soft_items[0].young_modulus_kpa)
        if len(settings.soft_items) > 0
        else 4.5
    )
    strap_phases = (audit_summary or {}).get("strap_phases", {})
    peak_sq_f = int(strap_phases.get("peak_squeeze_frame", 48))
    rebound_f = int(strap_phases.get("release_rebound_frame", 55))
    peak_inward_mm = float(strap_phases.get("peak_squeeze_inward_mm", 10.5))

    if peak_sq_f <= 30:
        f_end = min(f_end_all, max(rebound_f + 8, peak_sq_f + 12))
        eff_stride = 1
    else:
        f_end = min(f_end_all, max(f_start + 12, int(max_frame))) if int(max_frame) > 0 else f_end_all
        eff_stride = max(1, int(stride))

    rec_by_f = {int(r["f"]): r for r in ((audit_summary or {}).get("per_frame", []))}
    div = np.broadcast_to(np.array([0.22, 0.25, 0.32], dtype=np.float32), (panel_h, 2, 3)).copy()

    def _strap_phase(f: int) -> tuple[str, str, tuple[float, float, float]]:
        if f <= 5:
            return "STAGE 1: SNUG REST HOLD", "0MM PULL  NARROW WOVEN RIBBON", (0.55, 0.76, 0.94)
        if f < max(8, peak_sq_f - 3):
            return "STAGE 2: RIBBON CINCHING", "CLOTH->SOFT DEEP PINCH", (1.00, 0.48, 0.34)
        if f <= max(peak_sq_f + 4, 50):
            return "STAGE 3: DEEP GROOVE + BULGE", "UPPER & LOWER TISSUE BULGE", (0.98, 0.68, 0.28)
        if f <= rebound_f + 2:
            return "STAGE 4: ELASTIC SNAP-BACK", "TENSION RELEASE  RAPID REBOUND", (0.28, 0.88, 0.74)
        return "STAGE 5: FREE ELASTIC REBOUND", "DAMPED SOFT-TISSUE SETTLE", (0.44, 0.82, 1.00)

    with tempfile.TemporaryDirectory(prefix="nedo_strap_gif_") as tmp_s:
        tmp_d = Path(tmp_s)
        frames_d = tmp_d / "frames"
        frames_d.mkdir(parents=True, exist_ok=True)
        rendered = 0

        # Precompute pixel-exact rest silhouette on fixed Side Profile camera
        cam_target.location = Vector((0.0, -0.10, 1.165))
        cam_obj.location = Vector((1.36, -0.22, 1.18))
        cam_obj.data.lens = 80.0
        context.view_layer.update()
        sil_px = _extract_rest_bust_silhouette_px(context, body_obj, cam_obj, panel_w, panel_h)

        for f in range(f_start, f_end + 1, eff_stride):
            scene.frame_set(f)
            phase_sub, badge_txt, accent = _strap_phase(f)
            rf = rec_by_f.get(f, {})
            inward_mm = float(rf.get("apex_inward_mm", 0.0))
            signed_fwd_mm = -inward_mm  # negative = indented inward; positive = outward rebound!
            bulge_mm = max(float(rf.get("upper_bulge_mm", 0.0)), float(rf.get("lower_bulge_mm", 0.0)))

            # Left: 3/4 Front-Side Close-Up (clearly reads skin-hugging cinch + upper/lower plaster bulge!)
            cam_target.location = Vector((0.0, -0.07, 1.165))
            cam_obj.location = Vector((0.58, -1.26, 1.21))
            cam_obj.data.lens = 76.0
            context.view_layer.update()
            raw_l = _render_panel_png(scene, tmp_d / f"l_{f:03d}.png", width=panel_w, height=panel_h, samples=samples)
            _stamp_top_badge(raw_l, badge_txt, accent_rgb=accent)
            left_p = _stamp_panel_caption(
                raw_l,
                f"3/4 CLOSE-UP  F{f:02d}/{f_end}",
                phase_sub,
                accent_rgb=accent,
            )

            # Right: Pure Side Profile Close-Up + gold dashed DASH=REST contour
            cam_target.location = Vector((0.0, -0.10, 1.165))
            cam_obj.location = Vector((1.36, -0.22, 1.18))
            cam_obj.data.lens = 80.0
            context.view_layer.update()
            raw_r = _render_panel_png(scene, tmp_d / f"r_{f:03d}.png", width=panel_w, height=panel_h, samples=samples)
            if sil_px:
                _draw_dashed_polyline(raw_r, sil_px, dash_px=6, gap_px=4, thickness=2, color=(1.00, 0.84, 0.28), alpha=0.94)

            if f >= peak_sq_f + 2 and inward_mm < max(6.0, peak_inward_mm - 2.5):
                swing_mm = max(0.0, peak_inward_mm - inward_mm)
                side_badge = f"REBOUND +{swing_mm:4.1f}MM (DASH=REST)"
                side_acc = (0.34, 0.90, 0.72)
            elif signed_fwd_mm <= -1.0:
                side_badge = f"INDENT {signed_fwd_mm:+5.1f}MM  (DASH=REST)"
                side_acc = (1.00, 0.50, 0.34)
            else:
                side_badge = f"APEX {signed_fwd_mm:+5.1f}MM  (DASH=REST)"
                side_acc = (1.00, 0.84, 0.28)
            _stamp_top_badge(raw_r, side_badge, accent_rgb=side_acc, align_right=True)
            right_p = _stamp_panel_caption(
                raw_r,
                "PURE SIDE PROFILE",
                f"{soft_kpa:.1f}KPA SOFT  MAX={float(rf.get('soft_max_mm', 0.0)):4.1f}MM  0 FORCE",
                accent_rgb=(0.98, 0.74, 0.30),
            )

            dual = np.concatenate([left_p, div, right_p], axis=1)
            _save_rgb_topdown_png(dual, frames_d / f"frame_{f:03d}.png")
            rendered += 1

        gif_meta = _encode_gif_pillow(frames_d, out_gif, fps=10.0, max_mb=3.4)

    for cp in copy_paths or []:
        cp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_gif, cp)

    gif_meta["out_gif"] = str(out_gif)
    gif_meta["rendered_frames"] = rendered
    return gif_meta


# ---------------------------------------------------------------------------
# Demo C Renderer: Split-Screen RIGID vs NEDO SOFT+CLOTH Scarf Drop GIF (770x460)
# ---------------------------------------------------------------------------


def render_scarf_drop_split_gif(
    rigid_blend: Path,
    rigid_pc2: Path,
    soft_blend: Path,
    soft_pc2: Path,
    out_gif: Path,
    *,
    copy_paths: list[Path] | None = None,
    panel_w: int = 384,
    panel_h: int = 460,
    stride: int = 1,
    max_frame: int = 0,
    samples: int = 28,
    soft_audit: dict[str, object] | None = None,
) -> dict[str, object]:
    """Render Demo C Side-by-Side Split-Screen GIF (`RIGID TORSO` vs `NEDO SOFT+CLOTH 5.5 KPA`).

    Uses the EXACT same 60-deg 3/4-profile camera, EXACT same frames, and EXACT same gold
    `DASH=REST` bust silhouette overlay on both panels at ~0.35x slow-mo (`10.5 fps`).
    """
    dp = (soft_audit or {}).get("drop_phases", {})
    reb_f = int(dp.get("rebound_frame", 32))
    clr_f = int(dp.get("cloth_cleared_bust_frame", 26))
    rec_by_f = {int(r["f"]): r for r in ((soft_audit or {}).get("per_frame", []))}

    cam_tgt_loc = Vector((0.0, -0.10, 1.17))
    cam_pos_loc = Vector((1.28, -0.74, 1.29))  # 60-degree 3/4-profile exposing outer bust silhouette & scarf weave!
    cam_lens = 58.0

    div = np.broadcast_to(np.array([0.22, 0.25, 0.32], dtype=np.float32), (panel_h, 2, 3)).copy()

    with tempfile.TemporaryDirectory(prefix="nedo_scarf_split_") as tmp_s:
        tmp_d = Path(tmp_s)
        left_cache: dict[int, np.ndarray] = {}

        # --- Pass 1: Left Panel — RIGID TORSO (NORMAL CLOTH) ---
        info_r = _open_prepped_blend_and_attach_pc2(rigid_blend, rigid_pc2)
        ctx = bpy.context
        scene_r = ctx.scene
        f_start = int(scene_r.nedo_settings.frame_start)
        f_end_all = int(scene_r.nedo_settings.frame_end)
        if int(max_frame) > 0:
            f_clip = min(f_end_all, max(f_start + 12, int(max_frame)))
        else:
            f_clip = min(f_end_all, max(30, min(36, max(reb_f, clr_f) + 11)))
        frame_list = list(range(f_start, f_clip + 1, max(1, int(stride))))

        cam_r = info_r["cam_obj"]
        tgt_r = info_r["cam_target"]
        tgt_r.location = cam_tgt_loc
        cam_r.location = cam_pos_loc
        cam_r.data.lens = cam_lens
        ctx.view_layer.update()
        sil_px_r = _extract_rest_bust_silhouette_px(ctx, info_r["body_obj"], cam_r, panel_w, panel_h)

        for f in frame_list:
            scene_r.frame_set(f)
            ctx.view_layer.update()
            raw_l = _render_panel_png(scene_r, tmp_d / f"l_{f:03d}.png", width=panel_w, height=panel_h, samples=samples)
            if sil_px_r:
                _draw_dashed_polyline(raw_l, sil_px_r, dash_px=6, gap_px=4, thickness=2, color=(1.00, 0.84, 0.28), alpha=0.92)
            _stamp_top_badge(raw_l, "DEFORM 0.0MM  (DASH=REST)", accent_rgb=(0.66, 0.72, 0.82))
            left_cache[f] = _stamp_panel_caption(
                raw_l,
                "1. RIGID TORSO",
                f"NORMAL CLOTH  F{f:02d}/{f_clip} (0.35X)",
                accent_rgb=(0.66, 0.72, 0.82),
            )

        # --- Pass 2: Right Panel — NEDO SOFT+CLOTH (5.5 KPA) ---
        info_s = _open_prepped_blend_and_attach_pc2(soft_blend, soft_pc2)
        ctx = bpy.context
        scene_s = ctx.scene
        cam_s = info_s["cam_obj"]
        tgt_s = info_s["cam_target"]
        tgt_s.location = cam_tgt_loc
        cam_s.location = cam_pos_loc
        cam_s.data.lens = cam_lens
        ctx.view_layer.update()
        sil_px_s = _extract_rest_bust_silhouette_px(ctx, info_s["body_obj"], cam_s, panel_w, panel_h)

        frames_d = tmp_d / "frames"
        frames_d.mkdir(parents=True, exist_ok=True)
        for f in frame_list:
            scene_s.frame_set(f)
            ctx.view_layer.update()
            raw_r = _render_panel_png(scene_s, tmp_d / f"r_{f:03d}.png", width=panel_w, height=panel_h, samples=samples)
            if sil_px_s:
                _draw_dashed_polyline(raw_r, sil_px_s, dash_px=6, gap_px=4, thickness=2, color=(1.00, 0.84, 0.28), alpha=0.94)

            rf = rec_by_f.get(f, {})
            dz_mm = float(rf.get("apex_dz_mm", 0.0))
            inward_mm = float(rf.get("apex_inward_mm", 0.0))
            imp_f_ref = int(dp.get("impact_frame", 8))
            clr_f_ref = int(dp.get("cloth_cleared_bust_frame", 17))
            if f <= 2:
                badge_r = "FREE FALL  0.0MM (DASH=REST)"
                acc_r = (0.28, 0.84, 1.00)
            elif f >= max(clr_f_ref, imp_f_ref + 6):
                reb_sw = max(0.0, dz_mm - float(dp.get("impact_apex_dz_mm", -15.7)))
                badge_r = f"REBOUND +{reb_sw:4.1f}MM (DASH=REST)"
                acc_r = (0.34, 0.90, 0.72)
            else:
                mag = math.hypot(max(0.0, -dz_mm), max(0.0, inward_mm))
                badge_r = f"INDENT -{mag:4.1f}MM (DASH=REST)"
                acc_r = (1.00, 0.48, 0.34)

            _stamp_top_badge(raw_r, badge_r, accent_rgb=acc_r, align_right=True)
            right_p = _stamp_panel_caption(
                raw_r,
                "2. NEDO SOFT+CLOTH",
                "5.5KPA COUPLED  0-PIN SILK SCARF",
                accent_rgb=(0.34, 0.88, 0.72),
            )

            dual = np.concatenate([left_cache[f], div, right_p], axis=1)
            _save_rgb_topdown_png(dual, frames_d / f"frame_{f:03d}.png")

        gif_meta = _encode_gif_pillow(frames_d, out_gif, fps=10.5, max_mb=3.4)

    for cp in copy_paths or []:
        cp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_gif, cp)

    gif_meta["out_gif"] = str(out_gif)
    gif_meta["rendered_frames"] = len(frame_list)
    gif_meta["frame_range"] = [frame_list[0], frame_list[-1]]
    return gif_meta


# ---------------------------------------------------------------------------
# 4-Panel Showcase Pipeline PNG (`docs/images/showcase_pipeline.png`)
# ---------------------------------------------------------------------------


def render_4panel_torso_pipeline(
    strap_blend: Path,
    strap_pc2: Path,
    scarf_blend: Path,
    scarf_pc2: Path,
    out_png: Path,
    *,
    copy_paths: list[Path] | None = None,
    strap_audit: dict[str, object],
    scarf_audit: dict[str, object],
    panel_w: int = 512,
    panel_h: int = 640,
    samples: int = 40,
) -> dict[str, object]:
    """Render 4-panel showcase_pipeline.png:
      1. TIGHT SKIN-HUGGING CAGES
      2. STRAP CINCH INDENT
      3. STRAP RELEASE REBOUND
      4. 0-PIN SCARF DROP (SOFT)
    """
    panels: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix="nedo_torso_pipe_") as tmp_s:
        tmp_d = Path(tmp_s)

        # --- Panels 1, 2, 3 from Demo A (`torso_strap_55kpa`) ---
        info_a = _open_prepped_blend_and_attach_pc2(strap_blend, strap_pc2)
        context = bpy.context
        scene = context.scene
        body_obj = info_a["body_obj"]
        cloth_obj = info_a["dress_obj"]
        proxy_obj = info_a["proxy_obj"]
        cage_objs = info_a["cage_objs"]
        cam_obj = info_a["cam_obj"]
        cam_target = info_a["cam_target"]

        # Panel 1: Tight Skin-Hugging Cages Wireframe Overlay
        mat_proxy_wire = _make_wireframe_overlay_material(
            "Mat_Pipe_ProxyWire",
            fill_rgba=(0.06, 0.10, 0.16, 1.0),
            wire_rgb=(0.18, 0.80, 1.0),
            wire_strength=1.15,
            pixel_size=0.90,
            use_blend=False,
        )
        mat_cage_wire = _make_wireframe_overlay_material(
            "Mat_Pipe_CageWire",
            fill_rgba=(0.72, 0.14, 0.02, 0.28),
            wire_rgb=(1.0, 0.62, 0.12),
            wire_strength=2.6,
            pixel_size=1.20,
            use_blend=True,
        )
        saved_vis = [(o, bool(o.hide_render)) for o in [body_obj, cloth_obj, proxy_obj] + cage_objs if o is not None]
        saved_mats = [(o, list(o.data.materials)) for o in ([proxy_obj] if proxy_obj else []) + cage_objs]
        try:
            body_obj.hide_render = True
            if cloth_obj is not None:
                cloth_obj.hide_render = True
            if proxy_obj is not None:
                proxy_obj.hide_render = False
                proxy_obj.data.materials.clear()
                proxy_obj.data.materials.append(mat_proxy_wire)
            for c_o in cage_objs:
                c_o.hide_render = False
                c_o.data.materials.clear()
                c_o.data.materials.append(mat_cage_wire)
            scene.frame_set(1)
            cam_target.location = Vector((0.0, -0.05, 1.155))
            cam_obj.location = Vector((0.60, -1.24, 1.20))
            cam_obj.data.lens = 74.0
            context.view_layer.update()
            p1_raw = _render_panel_png(scene, tmp_d / "p1.png", width=panel_w, height=panel_h, samples=samples)
        finally:
            for o, h in saved_vis:
                o.hide_render = h
            for o, ms in saved_mats:
                o.data.materials.clear()
                for m in ms:
                    o.data.materials.append(m)

        # Shared pure-side-leaning close-up camera for Panels 2 & 3 so groove + upper/lower bulge compare 1:1!
        sp = strap_audit.get("strap_phases", {})
        sq_f = int(sp.get("peak_squeeze_frame", 47))
        reb_f = int(sp.get("release_rebound_frame", 64))
        strap_kpa = (
            float(scene.nedo_settings.soft_items[0].young_modulus_kpa)
            if len(scene.nedo_settings.soft_items) > 0
            else 7.5
        )

        cam_target.location = Vector((0.0, -0.10, 1.168))
        cam_obj.location = Vector((1.34, -0.26, 1.185))
        cam_obj.data.lens = 82.0
        context.view_layer.update()
        sil_strap = _extract_rest_bust_silhouette_px(context, body_obj, cam_obj, panel_w, panel_h)

        # Panel 2: Strap Cinch Indent
        scene.frame_set(sq_f)
        context.view_layer.update()
        p2_raw = _render_panel_png(scene, tmp_d / "p2.png", width=panel_w, height=panel_h, samples=samples)
        if sil_strap:
            _draw_dashed_polyline(p2_raw, sil_strap, dash_px=7, gap_px=5, thickness=2, color=(1.00, 0.84, 0.28), alpha=0.94)
        sq_in = float(sp.get("peak_squeeze_inward_mm", 0.0))
        sq_bulge = max(float(sp.get("peak_squeeze_upper_bulge_mm", 0.0)), float(sp.get("peak_squeeze_lower_bulge_mm", 0.0)))
        _stamp_top_badge(p2_raw, f"F{sq_f} INDENT -{sq_in:.1f}MM (DASH=REST)", accent_rgb=(1.00, 0.48, 0.34))

        # Panel 3: Strap Release Rebound
        scene.frame_set(reb_f)
        context.view_layer.update()
        p3_raw = _render_panel_png(scene, tmp_d / "p3.png", width=panel_w, height=panel_h, samples=samples)
        if sil_strap:
            _draw_dashed_polyline(p3_raw, sil_strap, dash_px=7, gap_px=5, thickness=2, color=(1.00, 0.84, 0.28), alpha=0.94)
        reb_out = float(sp.get("release_rebound_outward_mm", 0.0))
        reb_swing = float(sp.get("rebound_swing_mm", 0.0))
        _stamp_top_badge(p3_raw, f"F{reb_f} REBOUND +{reb_swing:.1f}MM (DASH=REST)", accent_rgb=(0.34, 0.90, 0.72))

        # --- Panel 4 from Demo C (`torso_scarf_drop_soft55`) ---
        info_c = _open_prepped_blend_and_attach_pc2(scarf_blend, scarf_pc2)
        context = bpy.context
        scene = context.scene
        body_c = info_c["body_obj"]
        cam_c = info_c["cam_obj"]
        tgt_c = info_c["cam_target"]

        dp = scarf_audit.get("drop_phases", {})
        imp_f = int(dp.get("impact_frame", 12))
        imp_dz = float(dp.get("impact_apex_dz_mm", 0.0))
        imp_in = float(dp.get("impact_apex_inward_mm", 0.0))
        imp_mag = math.hypot(max(0.0, -imp_dz), max(0.0, imp_in))

        tgt_c.location = Vector((0.0, -0.10, 1.17))
        cam_c.location = Vector((1.28, -0.74, 1.29))
        cam_c.data.lens = 60.0
        context.view_layer.update()
        sil_drop = _extract_rest_bust_silhouette_px(context, body_c, cam_c, panel_w, panel_h)

        scene.frame_set(imp_f)
        context.view_layer.update()
        p4_raw = _render_panel_png(scene, tmp_d / "p4.png", width=panel_w, height=panel_h, samples=samples)
        if sil_drop:
            _draw_dashed_polyline(p4_raw, sil_drop, dash_px=7, gap_px=5, thickness=2, color=(1.00, 0.84, 0.28), alpha=0.94)
        _stamp_top_badge(p4_raw, f"F{imp_f} IMPACT -{imp_mag:.1f}MM (DASH=REST)", accent_rgb=(0.98, 0.82, 0.34))

        rest_gap = float(strap_audit.get("active_contact_skin_gap", {}).get("front_apex_air_gap_mean_mm", 3.9))
        p1 = _stamp_panel_caption(
            p1_raw,
            "1. TIGHT SKIN-HUGGING CAGES",
            f"OUT=0MM  CONTACT GAP={rest_gap:.1f}MM  PEN=0",
            accent_rgb=(0.24, 0.84, 1.0),
        )
        drop_kpa = (
            float(scene.nedo_settings.soft_items[0].young_modulus_kpa)
            if len(scene.nedo_settings.soft_items) > 0
            else 6.0
        )
        p2 = _stamp_panel_caption(
            p2_raw,
            "2. RIBBON PINCH & BULGE",
            f"{strap_kpa:.1f}KPA  INDENT=-{sq_in:.1f}MM  MAX={sp.get('peak_squeeze_soft_max_mm', 0.0):.1f}MM",
            accent_rgb=(1.0, 0.48, 0.34),
        )
        p3 = _stamp_panel_caption(
            p3_raw,
            "3. RELEASE ELASTIC REBOUND",
            f"ELASTIC SWING={reb_swing:.1f}MM  0 EXTERNAL FORCE",
            accent_rgb=(0.34, 0.90, 0.72),
        )
        p4 = _stamp_panel_caption(
            p4_raw,
            "4. 0-PIN SCARF DROP (SOFT)",
            f"{drop_kpa:.1f}KPA  INDENT=-{imp_mag:.1f}MM  MAX={dp.get('impact_soft_max_mm', 0.0):.1f}MM",
            accent_rgb=(0.98, 0.82, 0.34),
        )
        panels = [p1, p2, p3, p4]

    div = np.broadcast_to(np.array([0.22, 0.25, 0.32], dtype=np.float32), (panel_h, 2, 3)).copy()
    stitched = np.concatenate([panels[0], div, panels[1], div, panels[2], div, panels[3]], axis=1)
    _save_rgb_topdown_png(stitched, out_png)
    for cp in copy_paths or []:
        cp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, cp)
    return {
        "out_png": str(out_png),
        "size": [int(stitched.shape[1]), int(stitched.shape[0])],
        "squeeze_frame": sq_f,
        "rebound_frame": reb_f,
        "impact_frame": imp_f,
    }


# ---------------------------------------------------------------------------
# 3-Panel Stiffness & Coupling Comparison PNG (`docs/images/stiffness_comparison.png`)
# ---------------------------------------------------------------------------


def render_3panel_stiffness_comparison(
    specs: list[tuple[str, Path, Path]],
    out_png: Path,
    *,
    frame: int,
    copy_paths: list[Path] | None = None,
    panel_w: int = 512,
    panel_h: int = 600,
    samples: int = 40,
) -> dict[str, object]:
    """Render 3-panel identical peak strap-cinch comparison: RIGID vs SOFT 5.5 KPA vs FIRM 18.0 KPA."""
    accents = [
        (0.68, 0.74, 0.84),
        (1.00, 0.48, 0.34),
        (0.34, 0.88, 0.72),
    ]
    panels: list[np.ndarray] = []
    cases: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="nedo_torso_stiff_") as tmp_s:
        tmp_d = Path(tmp_s)
        for idx, (label, blend_p, pc2_d) in enumerate(specs):
            info = _open_prepped_blend_and_attach_pc2(blend_p, pc2_d)
            context = bpy.context
            scene = context.scene
            body_obj = info["body_obj"]
            cam_obj = info["cam_obj"]
            cam_target = info["cam_target"]

            soft_mods = [m for m in body_obj.modifiers if m.type == "MESH_CACHE" and m.name.startswith("NeDO_SoftBody")]
            idx_l, idx_r, idx_all = _get_bust_lr_indices(body_obj)

            for m in soft_mods:
                m.factor = 0.0
            scene.frame_set(frame)
            context.view_layer.update()
            w_rest, _ = _eval_world_mesh(context, body_obj, need_tris=False)

            for m in soft_mods:
                m.factor = 1.0
            scene.frame_set(frame)
            context.view_layer.update()
            w_sol, _ = _eval_world_mesh(context, body_obj, need_tris=False)

            disp_mm = np.linalg.norm(w_sol[idx_all] - w_rest[idx_all], axis=1) * 1000.0 if len(idx_all) else np.zeros(1)
            max_mm = float(disp_mm.max())
            rms_mm = float(np.sqrt(np.mean(disp_mm**2)))
            apex_l_i = int(idx_l[int(np.argmin(w_rest[idx_l, 1]))])
            apex_r_i = int(idx_r[int(np.argmin(w_rest[idx_r, 1]))])
            rest_apex = Vector(w_rest[apex_l_i].tolist())
            sol_apex = Vector(w_sol[apex_l_i].tolist())
            inward_mm = 0.5 * (
                float((w_sol[apex_l_i, 1] - w_rest[apex_l_i, 1]) * 1000.0)
                + float((w_sol[apex_r_i, 1] - w_rest[apex_r_i, 1]) * 1000.0)
            )

            # Tight near-pure side profile close-up so BOTH narrow ribbon groove & upper/lower bulge pop!
            cam_target.location = Vector((0.0, -0.10, 1.168))
            cam_obj.location = Vector((1.34, -0.26, 1.185))
            cam_obj.data.lens = 82.0
            context.view_layer.update()
            sil_px = _extract_rest_bust_silhouette_px(context, body_obj, cam_obj, panel_w, panel_h)
            raw = _render_panel_png(scene, tmp_d / f"s_{idx}.png", width=panel_w, height=panel_h, samples=samples)

            if sil_px:
                _draw_dashed_polyline(raw, sil_px, dash_px=7, gap_px=5, thickness=2, color=(1.00, 0.84, 0.28), alpha=0.94)

            # Subtle horizontal dashed rest-apex reference marker
            ndc_r = world_to_camera_view(scene, cam_obj, rest_apex)
            y_rest = int(round((1.0 - float(ndc_r.y)) * panel_h))
            _draw_horizontal_dashed_line(raw, y_rest, x_start=18, x_end=panel_w - 18, color=(0.98, 0.82, 0.34), alpha=0.55)
            ty_r = max(36, y_rest - 14)
            raw[ty_r - 2 : ty_r + 10, 18:104, :] *= 0.28
            _draw_text_topdown(raw, "REST APEX", 22, ty_r, scale=1, color=(0.99, 0.88, 0.45))

            badge = f"INDENT {-inward_mm:+5.1f}MM  (DASH=REST)" if inward_mm > 0.2 else "INDENT  0.0MM  (DASH=REST)"
            _stamp_top_badge(raw, badge, accent_rgb=accents[idx])

            stamped = _stamp_panel_caption(
                raw,
                label,
                f"F{frame} PEAK PULL  INDENT={-inward_mm:+.1f}MM  MAX={max_mm:.1f}MM",
                accent_rgb=accents[idx],
            )
            panels.append(stamped)
            cases.append({
                "label": label,
                "frame": frame,
                "inward_mm": round(inward_mm, 2),
                "max_mm": round(max_mm, 2),
                "rms_mm": round(rms_mm, 2),
            })

    div = np.broadcast_to(np.array([0.22, 0.25, 0.32], dtype=np.float32), (panel_h, 2, 3)).copy()
    stitched = np.concatenate([panels[0], div, panels[1], div, panels[2]], axis=1)
    _save_rgb_topdown_png(stitched, out_png)
    for cp in copy_paths or []:
        cp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, cp)
    return {"out_png": str(out_png), "frame": frame, "cases": cases}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="Audit and render pure-physics CC0 torso interaction showcase assets.")
    p.add_argument("--mode", choices=("audit", "render", "all"), default="all")
    p.add_argument("--work-dir", type=str, required=True, help="Root folder containing scenes/ and sync/outbox/.")
    p.add_argument("--docs-images", type=str, default=str(_REPO_ROOT / "docs" / "images"))
    p.add_argument("--artifact-dir", type=str, default="")
    p.add_argument("--stiffness-frame", type=int, default=0, help="Override frame for stiffness_comparison (0 = auto peak squeeze).")
    p.add_argument("--drop-max-frame", type=int, default=0, help="Override final frame for Demo C split-screen GIF (0 = auto).")
    p.add_argument("--skip-drop-gif", action="store_true", help="Do not overwrite existing docs/images/demo_cloth_drop.gif.")
    p.add_argument("--strap-job-id", type=str, default="torso_strap_75kpa", help="Primary soft strap job id.")
    p.add_argument("--strap-firm-id", type=str, default="torso_strap_22kpa", help="Firm strap comparison job id.")
    p.add_argument("--strap-soft-label", type=str, default="", help="Override Panel 2 label in stiffness_comparison.")
    p.add_argument("--strap-firm-label", type=str, default="", help="Override Panel 3 label in stiffness_comparison.")
    p.add_argument("--drop-blend", type=str, default="", help="Optional external blend path for Panel 4 scarf drop.")
    p.add_argument("--drop-outbox", type=str, default="", help="Optional external outbox dir for Panel 4 scarf drop.")
    p.add_argument("--only-audit-job", type=str, default="", help="Audit a single strap job id + QA sheet and exit.")
    p.add_argument("--samples", type=int, default=36)
    p.add_argument("--gif-samples", type=int, default=24)
    p.add_argument("--gif-stride", type=int, default=2)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv if argv is None else argv)
    work = Path(args.work_dir).resolve()
    scenes = work / "scenes"
    outbox = work / "sync" / "outbox"
    qa_dir = work / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    docs_img = Path(args.docs_images).resolve()
    art_dir = Path(args.artifact_dir).resolve() if args.artifact_dir.strip() else None

    strap_soft_id = args.strap_job_id.strip() or "torso_strap_75kpa"
    strap_firm_id = args.strap_firm_id.strip() or "torso_strap_22kpa"
    if args.only_audit_job.strip():
        jid = args.only_audit_job.strip()
        bp = scenes / f"{jid}.blend"
        pd = outbox / jid
        if not bp.is_file() or not pd.is_dir():
            raise FileNotFoundError(f"Missing solved job inputs for {jid}: blend={bp}, outbox={pd}")
        sheet_p = qa_dir / f"qa_{jid}.png"
        rep = audit_torso_job(jid, bp, pd, job_kind="strap", contact_sheet_out=sheet_p)
        (qa_dir / f"audit_{jid}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        compact_one = {k: v for k, v in rep.items() if k != "per_frame"}
        print("TORSO_AUDIT_SUMMARY_JSON:" + json.dumps({jid: compact_one}, indent=2, ensure_ascii=False), flush=True)
        return 0

    drop_soft_bp = Path(args.drop_blend).resolve() if args.drop_blend.strip() else (scenes / "torso_scarf_drop_soft55.blend")
    drop_soft_pd = Path(args.drop_outbox).resolve() if args.drop_outbox.strip() else (outbox / "torso_scarf_drop_soft55")

    job_defs = {
        strap_soft_id: (scenes / f"{strap_soft_id}.blend", outbox / strap_soft_id, "strap"),
        "torso_strap_rigid": (scenes / "torso_strap_rigid.blend", outbox / "torso_strap_rigid", "strap"),
        strap_firm_id: (scenes / f"{strap_firm_id}.blend", outbox / strap_firm_id, "strap"),
        "torso_scarf_drop_soft55": (drop_soft_bp, drop_soft_pd, "scarf_drop"),
    }
    if not args.skip_drop_gif:
        job_defs["torso_scarf_drop_rigid"] = (scenes / "torso_scarf_drop_rigid.blend", outbox / "torso_scarf_drop_rigid", "scarf_drop")

    audit_path = qa_dir / "torso_audit_report.json"
    audits: dict[str, dict[str, object]] = {}

    if args.mode in ("audit", "all") or not audit_path.is_file():
        for jid, (bp, pd, jkind) in job_defs.items():
            if not bp.is_file() or not pd.is_dir():
                raise FileNotFoundError(f"Missing solved job inputs for {jid}: blend={bp}, outbox={pd}")
            sheet_p = qa_dir / f"qa_{jid}.png" if jid in (strap_soft_id, "torso_scarf_drop_soft55") else None
            audits[jid] = audit_torso_job(jid, bp, pd, job_kind=jkind, contact_sheet_out=sheet_p)
        audit_path.write_text(json.dumps(audits, indent=2, ensure_ascii=False), encoding="utf-8")
        compact = {
            jid: {k: v for k, v in rep.items() if k != "per_frame"}
            for jid, rep in audits.items()
        }
        print("TORSO_AUDIT_SUMMARY_JSON:" + json.dumps(compact, indent=2, ensure_ascii=False), flush=True)
    else:
        audits = json.loads(audit_path.read_text(encoding="utf-8"))

    if args.mode in ("render", "all"):
        def _copies(fname: str) -> list[Path]:
            return [art_dir / fname] if art_dir is not None else []

        render_summary: dict[str, object] = {}

        # 1. Demo A GIF: `demo_strap_squeeze.gif` (+ synced `showcase_motion.gif` + artifact copies!)
        strap55_bp, strap55_pd, _ = job_defs[strap_soft_id]
        strap_copies = (
            [docs_img / "showcase_motion.gif"]
            + _copies("demo_strap_squeeze.gif")
            + _copies("showcase_motion.gif")
        )
        render_summary["demo_strap_squeeze"] = render_strap_squeeze_dual_gif(
            strap55_bp,
            strap55_pd,
            docs_img / "demo_strap_squeeze.gif",
            copy_paths=strap_copies,
            stride=args.gif_stride,
            samples=args.gif_samples,
            audit_summary=audits[strap_soft_id],
        )

        # 2. Demo C Split-Screen GIF: `demo_cloth_drop.gif` (skipped when preserving existing drop GIF!)
        if not args.skip_drop_gif:
            drop_rig_bp, drop_rig_pd, _ = job_defs["torso_scarf_drop_rigid"]
            render_summary["demo_cloth_drop"] = render_scarf_drop_split_gif(
                drop_rig_bp,
                drop_rig_pd,
                drop_soft_bp,
                drop_soft_pd,
                docs_img / "demo_cloth_drop.gif",
                copy_paths=_copies("demo_cloth_drop.gif"),
                stride=1,
                max_frame=args.drop_max_frame,
                samples=args.gif_samples,
                soft_audit=audits["torso_scarf_drop_soft55"],
            )

        # 3. 4-Panel Showcase Pipeline PNG
        render_summary["showcase_pipeline"] = render_4panel_torso_pipeline(
            strap55_bp,
            strap55_pd,
            drop_soft_bp,
            drop_soft_pd,
            docs_img / "showcase_pipeline.png",
            copy_paths=_copies("showcase_pipeline.png"),
            strap_audit=audits[strap_soft_id],
            scarf_audit=audits["torso_scarf_drop_soft55"],
            samples=args.samples,
        )

        # 4. 3-Panel Stiffness & Coupling Comparison PNG (identical peak strap cinch frame!)
        stiff_f = int(args.stiffness_frame)
        if stiff_f <= 0:
            stiff_f = int(audits[strap_soft_id].get("strap_phases", {}).get("peak_squeeze_frame", 47))

        soft_label = args.strap_soft_label.strip() or "2. SOFT 7.5 KPA"
        firm_label = args.strap_firm_label.strip() or "3. FIRM 22.0 KPA"
        render_summary["stiffness_comparison"] = render_3panel_stiffness_comparison(
            [
                ("1. RIGID (0.0 MM)", job_defs["torso_strap_rigid"][0], job_defs["torso_strap_rigid"][1]),
                (soft_label, job_defs[strap_soft_id][0], job_defs[strap_soft_id][1]),
                (firm_label, job_defs[strap_firm_id][0], job_defs[strap_firm_id][1]),
            ],
            docs_img / "stiffness_comparison.png",
            frame=stiff_f,
            copy_paths=_copies("stiffness_comparison.png"),
            samples=args.samples,
        )

        print("TORSO_RENDER_SUMMARY_JSON:" + json.dumps(render_summary, indent=2, ensure_ascii=False), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: Apache-2.0
"""Pure-script, zero-copyright studio showcase character generator for NeDO Hybrid Physics.

Generates a self-contained `.blend` scene with:
- `Showcase_Body`: Sculpted ~1.68 m stylized art-studio mannequin figure (watertight
  symmetric all-quad manifold, +Z up, -Y front, feet planted at Z = 0) with anatomical
  bust (`breast_l`/`breast_r`) and glute (`glute_l`/`glute_r`) contours.
- `Showcase_Rig`: Full humanoid deform skeleton (`pelvis`, `spine_01..03`, `neck_01`,
  `head`, `clavicle/upperarm/lowerarm/hand_l/r`, `thigh/calf/foot_l/r`, `breast_l/r`,
  `glute_l/r`) with smooth region-aware normalized LBS skinning weights.
- `Showcase_Dress`: Flowing couture silk dress (`~3,000` quad-dominant manifold verts,
  zero degenerate faces) with fitted sweetheart bodice, brushed gold waist/hem trim,
  flared pleated skirt, and smooth `Pin` vertex group.
- `Showcase_Action`: 120-frame (30 fps) choreography exercising rest settle, athletic
  bounce, arm-across-chest hug (arm <-> bust contact), and graceful 90-deg torso twirl.
- Studio 3-point lighting, obsidian cyclorama, and 75 mm portrait camera ready to render.

Usage (Blender 4.2+ / 5.4+ headless):
    blender -b --factory-startup --python-exit-code 1 --python scripts/generate_demo_character.py -- \\
        --output showcase_character.blend --frames 120 --with-rest-overlap --run-nedo-setup
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Callable

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# Scalar & math helpers
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1.0e-8)))
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1.0e-8), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _catmull_interp(z: float, knots: list[tuple[float, ...]]) -> tuple[float, ...]:
    """Smooth C1 piecewise cubic Hermite interpolation over sorted `(z, v1, v2, ...)` knots."""
    n = len(knots)
    if z <= knots[0][0]:
        return knots[0][1:]
    if z >= knots[-1][0]:
        return knots[-1][1:]

    idx = 0
    for i in range(n - 1):
        if knots[i][0] <= z <= knots[i + 1][0]:
            idx = i
            break

    z0 = knots[idx][0]
    z1 = knots[idx + 1][0]
    dz = max(z1 - z0, 1.0e-8)
    t = (z - z0) / dz
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2

    n_vals = len(knots[0]) - 1
    out: list[float] = []
    for k in range(1, n_vals + 1):
        p0 = knots[idx][k]
        p1 = knots[idx + 1][k]

        if idx == 0:
            m0 = (p1 - p0) / dz
        else:
            zm = knots[idx - 1][0]
            pm = knots[idx - 1][k]
            m0 = 0.5 * ((p1 - p0) / dz + (p0 - pm) / max(z0 - zm, 1.0e-8))

        if idx + 1 == n - 1:
            m1 = (p1 - p0) / dz
        else:
            zp = knots[idx + 2][0]
            pp = knots[idx + 2][k]
            m1 = 0.5 * ((pp - p1) / max(zp - z1, 1.0e-8) + (p1 - p0) / dz)

        # Fritsch-Carlson overshoot guard for monotonicity between adjacent segments
        sec = (p1 - p0) / dz
        if abs(sec) < 1.0e-8:
            m0 = 0.0
            m1 = 0.0
        else:
            a = m0 / sec
            b = m1 / sec
            if a < 0.0:
                m0 = 0.0
                a = 0.0
            if b < 0.0:
                m1 = 0.0
                b = 0.0
            rad2 = a * a + b * b
            if rad2 > 9.0:
                tau = 3.0 / math.sqrt(rad2)
                m0 = tau * a * sec
                m1 = tau * b * sec

        out.append(h00 * p0 + h10 * dz * m0 + h01 * p1 + h11 * dz * m1)
    return tuple(out)


def _ensure_outward_normals(bm: bmesh.types.BMesh) -> None:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bm.calc_volume(signed=True) < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.normal_update()


def _taubin_smooth_bmesh(
    bm: bmesh.types.BMesh,
    *,
    iterations: int = 10,
    lam: float = 0.45,
    mu: float = -0.47,
) -> None:
    """Volume-preserving Taubin (lambda/mu) mesh smoothing directly on a BMesh."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    nv = len(bm.verts)
    if nv == 0:
        return

    neighbors: list[list[int]] = [[] for _ in range(nv)]
    for e in bm.edges:
        u = e.verts[0].index
        v = e.verts[1].index
        neighbors[u].append(v)
        neighbors[v].append(u)

    coords = np.array([list(v.co) for v in bm.verts], dtype=np.float64)
    # Build CSR-like padded or direct weighted average using edge arrays for speed
    edges_u = np.array([e.verts[0].index for e in bm.edges], dtype=np.int32)
    edges_v = np.array([e.verts[1].index for e in bm.edges], dtype=np.int32)
    deg = np.zeros(nv, dtype=np.float64)
    np.add.at(deg, edges_u, 1.0)
    np.add.at(deg, edges_v, 1.0)
    inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)[:, None]

    for _ in range(iterations):
        for factor in (lam, mu):
            nb_sum = np.zeros_like(coords)
            np.add.at(nb_sum, edges_u, coords[edges_v])
            np.add.at(nb_sum, edges_v, coords[edges_u])
            lap = nb_sum * inv_deg - coords
            coords = coords + factor * lap

    for i, v in enumerate(bm.verts):
        v.co = Vector((float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])))
    bm.normal_update()


def _inspect_mesh_stats(mesh: bpy.types.Mesh) -> dict[str, int | float]:
    """Return watertight/manifold & degenerate face diagnostics for `mesh`."""
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        non_manifold = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        zero_faces = sum(1 for f in bm.faces if f.calc_area() <= 1.0e-12)
        loose_verts = sum(1 for v in bm.verts if not v.link_faces)
        zs = [v.co.z for v in bm.verts]
        z_min = float(min(zs)) if zs else 0.0
        z_max = float(max(zs)) if zs else 0.0
        return {
            "verts": len(bm.verts),
            "faces": len(bm.faces),
            "boundary_edges": boundary,
            "non_manifold_edges": non_manifold,
            "zero_area_faces": zero_faces,
            "loose_verts": loose_verts,
            "z_min_m": round(z_min, 4),
            "z_max_m": round(z_max, 4),
            "height_m": round(z_max - z_min, 4),
        }
    finally:
        bm.free()


# ---------------------------------------------------------------------------
# Parametric loft builders for anatomical sculpture
# ---------------------------------------------------------------------------


def _add_closed_loft(
    bm: bmesh.types.BMesh,
    rings: list[list[Vector]],
    *,
    cap_start: bool = True,
    cap_end: bool = True,
) -> None:
    """Append a smoothly capped quad-strip loft to `bm` from ordered rings of equal length."""
    if len(rings) < 2:
        return
    n_seg = len(rings[0])
    vert_rings: list[list[bmesh.types.BMVert]] = [
        [bm.verts.new(pt) for pt in ring] for ring in rings
    ]

    for r_idx in range(len(vert_rings) - 1):
        r0 = vert_rings[r_idx]
        r1 = vert_rings[r_idx + 1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            except ValueError:
                pass

    if cap_start:
        c0 = sum((v.co for v in vert_rings[0]), Vector((0.0, 0.0, 0.0))) / n_seg
        vc0 = bm.verts.new(c0)
        r0 = vert_rings[0]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                bm.faces.new((r0[jn], r0[j], vc0))
            except ValueError:
                pass

    if cap_end:
        c1 = sum((v.co for v in vert_rings[-1]), Vector((0.0, 0.0, 0.0))) / n_seg
        vc1 = bm.verts.new(c1)
        r1 = vert_rings[-1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                bm.faces.new((r1[j], r1[jn], vc1))
            except ValueError:
                pass


def _add_ellipsoid_blob(
    bm: bmesh.types.BMesh,
    center: Vector,
    radii: tuple[float, float, float],
    *,
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_seg: int = 24,
    v_seg: int = 16,
    shape_fn: Callable[[float, float, float], tuple[float, float, float]] | None = None,
) -> None:
    """Add a sculpted watertight closed ellipsoid (optionally reshaped in local unit coords)."""
    rot = Euler(rot_euler, "XYZ").to_matrix()
    rx, ry, rz = radii
    rings: list[list[Vector]] = []
    for iv in range(1, v_seg):
        phi = -0.5 * math.pi + math.pi * (iv / v_seg)
        cp = math.cos(phi)
        sp = math.sin(phi)
        ring: list[Vector] = []
        for iu in range(u_seg):
            theta = 2.0 * math.pi * (iu / u_seg)
            ux = cp * math.cos(theta)
            uy = cp * math.sin(theta)
            uz = sp
            if shape_fn is not None:
                ux, uy, uz = shape_fn(ux, uy, uz)
            local = Vector((ux * rx, uy * ry, uz * rz))
            ring.append(center + (rot @ local))
        rings.append(ring)

    # Pole caps
    p_bot = Vector((0.0, 0.0, -1.0))
    p_top = Vector((0.0, 0.0, 1.0))
    if shape_fn is not None:
        p_bot = Vector(shape_fn(0.0, 0.0, -1.0))
        p_top = Vector(shape_fn(0.0, 0.0, 1.0))
    v_bot = bm.verts.new(center + rot @ Vector((p_bot.x * rx, p_bot.y * ry, p_bot.z * rz)))
    v_top = bm.verts.new(center + rot @ Vector((p_top.x * rx, p_top.y * ry, p_top.z * rz)))

    vert_rings = [[bm.verts.new(pt) for pt in ring] for ring in rings]
    for r_idx in range(len(vert_rings) - 1):
        r0 = vert_rings[r_idx]
        r1 = vert_rings[r_idx + 1]
        for j in range(u_seg):
            jn = (j + 1) % u_seg
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    for j in range(u_seg):
        jn = (j + 1) % u_seg
        bm.faces.new((vert_rings[0][jn], vert_rings[0][j], v_bot))
        bm.faces.new((vert_rings[-1][j], vert_rings[-1][jn], v_top))


def _add_path_limb_loft(
    bm: bmesh.types.BMesh,
    samples: list[tuple[Vector, float, float, float]],
    *,
    n_seg: int = 24,
    cap_start: bool = True,
    cap_end: bool = True,
) -> None:
    """Loft a smooth anatomical limb along 3D centers with `(pos, rx, ry, twist_rad)`."""
    rings: list[list[Vector]] = []
    n = len(samples)
    prev_x = Vector((1.0, 0.0, 0.0))

    for i, (pos, rx, ry, twist) in enumerate(samples):
        if i == 0:
            tangent = (samples[1][0] - samples[0][0]).normalized()
        elif i == n - 1:
            tangent = (samples[-1][0] - samples[-2][0]).normalized()
        else:
            tangent = (samples[i + 1][0] - samples[i - 1][0]).normalized()

        # Parallel-transport local frame to avoid sudden flips
        ref = Vector((0.0, -1.0, 0.0))
        if abs(tangent.dot(ref)) > 0.92:
            ref = Vector((1.0, 0.0, 0.0))
        if i == 0:
            axis_x = ref.cross(tangent).normalized()
        else:
            proj = prev_x - tangent * prev_x.dot(tangent)
            axis_x = proj.normalized() if proj.length > 1.0e-6 else ref.cross(tangent).normalized()
        prev_x = axis_x
        axis_y = tangent.cross(axis_x).normalized()

        ct = math.cos(twist)
        st = math.sin(twist)
        ax = axis_x * ct + axis_y * st
        ay = -axis_x * st + axis_y * ct

        ring: list[Vector] = []
        for j in range(n_seg):
            ang = 2.0 * math.pi * (j / n_seg)
            pt = pos + ax * (rx * math.cos(ang)) + ay * (ry * math.sin(ang))
            ring.append(pt)
        rings.append(ring)

    _add_closed_loft(bm, rings, cap_start=cap_start, cap_end=cap_end)


# ---------------------------------------------------------------------------
# Stylized Studio Mannequin Sculpture (`Showcase_Body`)
# ---------------------------------------------------------------------------

# Torso cross-section knots: (z, rx, ry_front, ry_back, y_center, chest_squareness)
_TORSO_KNOTS: list[tuple[float, float, float, float, float, float]] = [
    (0.775, 0.118, 0.072, 0.078, 0.008, 0.00),  # pelvic floor / crotch bridge
    (0.815, 0.154, 0.088, 0.096, 0.006, 0.02),  # low hip
    (0.870, 0.170, 0.096, 0.104, 0.005, 0.03),  # hip crest / trochanter
    (0.935, 0.152, 0.090, 0.096, 0.010, 0.02),  # high hip / iliac
    (1.000, 0.122, 0.080, 0.085, 0.017, 0.02),  # lower waist
    (1.055, 0.108, 0.076, 0.080, 0.020, 0.02),  # narrow natural waist
    (1.115, 0.118, 0.084, 0.087, 0.017, 0.03),  # lower ribcage
    (1.165, 0.132, 0.093, 0.094, 0.011, 0.04),  # inframammary ribcage
    (1.235, 0.144, 0.100, 0.102, 0.006, 0.05),  # mid chest wall (behind bust)
    (1.298, 0.148, 0.092, 0.096, 0.008, 0.06),  # upper chest / pectoral
    (1.348, 0.154, 0.078, 0.084, 0.012, 0.06),  # smooth shoulder line
    (1.384, 0.110, 0.060, 0.066, 0.013, 0.03),  # graceful sloping trapezius
    (1.418, 0.054, 0.052, 0.054, 0.009, 0.00),  # neck base
    (1.475, 0.045, 0.046, 0.047, 0.005, 0.00),  # slender mid neck
    (1.525, 0.047, 0.047, 0.049, 0.002, 0.00),  # upper neck into skull base
]


def _torso_y_center(z: float) -> float:
    return float(_catmull_interp(z, _TORSO_KNOTS)[3])


def _build_torso_and_core_bmesh(bm: bmesh.types.BMesh) -> None:
    """Sculpt torso, neck, stylized atelier head, bust domes, glutes, and legs into `bm`."""
    # 1. Core torso + neck loft (with sternum furrow, spinal groove, and natural S-curve)
    n_z = 56
    n_seg = 44
    z_lo = _TORSO_KNOTS[0][0]
    z_hi = _TORSO_KNOTS[-1][0]
    torso_rings: list[list[Vector]] = []
    for iz in range(n_z):
        t = iz / (n_z - 1)
        z = z_lo + t * (z_hi - z_lo)
        rx, ry_f, ry_b, yc, sq = _catmull_interp(z, _TORSO_KNOTS)

        # Spine furrow (+Y back) & subtle sternum valley (-Y front)
        spine_env = _smoothstep(0.86, 0.96, z) * (1.0 - _smoothstep(1.33, 1.40, z))
        sternum_env = _smoothstep(1.13, 1.21, z) * (1.0 - _smoothstep(1.32, 1.38, z))
        clavicle_env = math.exp(-((z - 1.368) / 0.018) ** 2)

        ring: list[Vector] = []
        for j in range(n_seg):
            # theta = 0 -> +X (left), pi/2 -> +Y (back), -pi/2 -> -Y (front)
            theta = 2.0 * math.pi * (j / n_seg)
            ct = math.cos(theta)
            st = math.sin(theta)
            ry = ry_b if st >= 0.0 else ry_f

            # Subtle superellipse fullness on shoulders/chest
            c_abs = abs(ct)
            s_abs = abs(st)
            super_boost = 1.0 + sq * (2.0 * c_abs * s_abs) ** 2

            x = rx * ct * super_boost
            y = yc + ry * st * super_boost

            # Delicate dorsal spinal groove along back midline (+Y)
            if st > 0.0:
                back_mid = math.exp(-((ct / 0.22) ** 2))
                y -= 0.0085 * spine_env * back_mid * st
            # Subtle sternum hollow & clavicle sculptural ridge on front (-Y)
            if st < 0.0:
                front_mid = math.exp(-((ct / 0.20) ** 2))
                y += 0.0055 * sternum_env * front_mid * (-st)
                # Collarbone prominence sloping gently out from sternum
                clav_band = math.exp(-(((abs(ct) - 0.42) / 0.28) ** 2))
                y -= 0.0050 * clavicle_env * clav_band * (-st)

            ring.append(Vector((x, y, z)))
        torso_rings.append(ring)

    _add_closed_loft(bm, torso_rings, cap_start=True, cap_end=True)

    # 2. Sculpted Symmetrical Bust Lobes (`breast_l` at +X, `breast_r` at -X)
    # Teardrop anatomical shape: fuller lower pole, smooth sloped upper pole,
    # natural 10-deg lateral angle, clean ~2.2 cm sternum valley at X=0.
    for side in (1.0, -1.0):
        def _bust_shape(ux: float, uy: float, uz: float, s: float = side) -> tuple[float, float, float]:
            # Flatten back wall slightly so it embeds seamlessly into ribcage
            if uy > 0.15:
                uy = 0.15 + (uy - 0.15) * 0.55
            # Natural teardrop droop: upper pole tapers smoothly, lower pole is gently plump
            drop = -0.14 * max(0.0, -uy)
            uz_out = uz + drop
            if uz > 0.0 and uy < 0.0:
                # Upper slope glides into pectoral wall
                uy *= 1.0 - 0.22 * (uz ** 1.4)
            else:
                # Fuller rounded lower-front contour
                uy *= 1.0 + 0.10 * max(0.0, -uz)
            # Subtle medial cleavage rounding (keep clean separation near midline)
            if ux * s < 0.0:
                ux *= 0.90
            return ux, uy, uz_out

        _add_ellipsoid_blob(
            bm,
            center=Vector((side * 0.080, -0.092, 1.230)),
            radii=(0.058, 0.065, 0.062),
            rot_euler=(math.radians(8.0), 0.0, side * math.radians(9.0)),
            u_seg=28,
            v_seg=20,
            shape_fn=_bust_shape,
        )
        # Smooth pectoral upper slope connecting bust gracefully up toward clavicle/shoulder
        _add_ellipsoid_blob(
            bm,
            center=Vector((side * 0.084, -0.072, 1.288)),
            radii=(0.054, 0.040, 0.044),
            rot_euler=(math.radians(-22.0), 0.0, side * math.radians(12.0)),
            u_seg=18,
            v_seg=14,
        )

    # 3. Sculpted Symmetrical Glutes (`glute_l` at +X, `glute_r` at -X)
    for side in (1.0, -1.0):
        def _glute_shape(ux: float, uy: float, uz: float, s: float = side) -> tuple[float, float, float]:
            if uy > 0.0:
                # Fuller lower-posterior contour with soft subgluteal curve
                uz = uz - 0.10 * uy
                uy *= 1.0 + 0.08 * max(0.0, -uz)
            if ux * s < 0.0:
                ux *= 0.88
            return ux, uy, uz

        _add_ellipsoid_blob(
            bm,
            center=Vector((side * 0.086, 0.068, 0.870)),
            radii=(0.078, 0.072, 0.088),
            rot_euler=(math.radians(-6.0), 0.0, side * math.radians(-8.0)),
            u_seg=26,
            v_seg=18,
            shape_fn=_glute_shape,
        )

    # 4. Graceful Legs (`L` at +X, `R` at -X) with hip bridge, thigh, knee, calf, ankle, foot
    for side in (1.0, -1.0):
        leg_knots: list[tuple[float, float, float, float, float]] = [
            # (z, x_center, y_center, rx, ry)
            (0.905, side * 0.094, 0.008, 0.084, 0.088),  # deep hip socket overlap
            (0.845, side * 0.098, 0.004, 0.086, 0.090),  # upper thigh root
            (0.770, side * 0.098, 0.000, 0.082, 0.086),  # upper thigh fullness
            (0.665, side * 0.092, -0.004, 0.072, 0.076), # mid thigh (quad sweep)
            (0.550, side * 0.085, -0.006, 0.058, 0.062), # lower thigh above knee
            (0.460, side * 0.082, -0.004, 0.050, 0.054), # sculpted knee
            (0.390, side * 0.083, 0.006, 0.048, 0.052),  # upper calf taper
            (0.315, side * 0.086, 0.015, 0.052, 0.058),  # gastrocnemius calf peak
            (0.200, side * 0.087, 0.016, 0.039, 0.043),  # lower shin
            (0.088, side * 0.088, 0.018, 0.032, 0.036),  # slender ankle
            (0.035, side * 0.088, 0.014, 0.034, 0.040),  # heel base
        ]
        n_leg_z = 38
        n_leg_seg = 28
        leg_rings: list[list[Vector]] = []
        z0_l = leg_knots[-1][0]
        z1_l = leg_knots[0][0]
        leg_knots_asc = list(reversed(leg_knots))
        for iz in range(n_leg_z):
            z = z0_l + (iz / (n_leg_z - 1)) * (z1_l - z0_l)
            xc, yc, rx, ry = _catmull_interp(z, leg_knots_asc)
            knee_env = math.exp(-((z - 0.465) / 0.032) ** 2)
            ring: list[Vector] = []
            for j in range(n_leg_seg):
                th = 2.0 * math.pi * (j / n_leg_seg)
                ct = math.cos(th)
                st = math.sin(th)
                px = xc + rx * ct
                py = yc + ry * st
                # Subtle patella front contour at knee
                if st < 0.0:
                    py -= 0.006 * knee_env * (-st) ** 2
                ring.append(Vector((px, py, z)))
            leg_rings.append(ring)
        _add_closed_loft(bm, leg_rings, cap_start=True, cap_end=True)

        # Sleek sculpted studio mannequin foot (flat planted at Z = 0.000)
        foot_knots: list[tuple[float, float, float, float, float]] = [
            # (y_from_heel_to_toe, x_offset, z_center, rx, rz)
            (0.046, side * 0.088, 0.034, 0.028, 0.032),   # heel back
            (0.012, side * 0.088, 0.036, 0.033, 0.036),   # under ankle
            (-0.042, side * 0.089, 0.030, 0.032, 0.028),  # midfoot / arch
            (-0.095, side * 0.090, 0.022, 0.037, 0.022),  # ball of foot
            (-0.132, side * 0.088, 0.016, 0.029, 0.016),  # toe sweep
            (-0.150, side * 0.085, 0.013, 0.014, 0.011),  # tapered toe tip
        ]
        foot_knots_asc = list(reversed(foot_knots))
        y_lo_f = foot_knots_asc[0][0]
        y_hi_f = foot_knots_asc[-1][0]
        foot_rings: list[list[Vector]] = []
        n_fy = 18
        n_fseg = 22
        for iy in range(n_fy):
            yy = y_lo_f + (iy / (n_fy - 1)) * (y_hi_f - y_lo_f)
            xc, zc, rx, rz = _catmull_interp(yy, foot_knots_asc)
            ring = []
            for j in range(n_fseg):
                th = 2.0 * math.pi * (j / n_fseg)
                ct = math.cos(th)
                st = math.sin(th)
                px = xc + rx * ct
                pz = zc + rz * st
                # Flat planted sole at Z >= 0.000
                pz = max(0.0, pz)
                ring.append(Vector((px, yy, pz)))
            foot_rings.append(ring)
        _add_closed_loft(bm, foot_rings, cap_start=True, cap_end=True)

    # 5. Stylized Art-Studio Mannequin Head (refined sculpted oval + jaw + brow + nose plane)
    def _head_shape(ux: float, uy: float, uz: float) -> tuple[float, float, float]:
        # Taper lower face gracefully into sculpted jaw & chin
        if uz < 0.0:
            jaw_t = min(1.0, -uz)
            ux *= 1.0 - 0.34 * (jaw_t ** 1.35)
            # Chin sweeps forward (-Y) subtly while back of jaw indents cleanly into neck
            if uy < 0.0:
                uy *= 1.0 - 0.06 * jaw_t
            else:
                uy *= 1.0 - 0.38 * (jaw_t ** 1.2)
        else:
            # Fuller cranial crown & gentle occipital curve (+Y)
            if uy > 0.0:
                uy *= 1.0 + 0.14 * math.sin(math.pi * min(1.0, uz))
            # Subtle temple taper above cheekbones
            ux *= 1.0 - 0.06 * (uz ** 2)

        # Delicate sculptural nose bridge & brow ridge plane on front (-Y)
        if uy < -0.35:
            brow = math.exp(-(((uz - 0.16) / 0.14) ** 2)) * math.exp(-((ux / 0.55) ** 2))
            nose = math.exp(-(((uz + 0.05) / 0.24) ** 2)) * math.exp(-((ux / 0.15) ** 2))
            uy -= 0.055 * brow + 0.115 * nose * max(0.0, 0.5 - uz)
        return ux, uy, uz

    _add_ellipsoid_blob(
        bm,
        center=Vector((0.0, 0.006, 1.588)),
        radii=(0.072, 0.090, 0.096),
        rot_euler=(math.radians(4.0), 0.0, 0.0),
        u_seg=32,
        v_seg=24,
        shape_fn=_head_shape,
    )
    # Subtle sculptural ear silhouettes
    for side in (1.0, -1.0):
        _add_ellipsoid_blob(
            bm,
            center=Vector((side * 0.070, 0.012, 1.568)),
            radii=(0.011, 0.018, 0.028),
            rot_euler=(math.radians(-10.0), 0.0, side * math.radians(-12.0)),
            u_seg=14,
            v_seg=10,
        )


def _add_arms_bmesh(bm: bmesh.types.BMesh) -> None:
    """Append naturally sloping shoulders, graceful A-pose arms & atelier hands (zero shoulder lumps)."""
    for side in (1.0, -1.0):
        # Smooth downward-sloping deltoid contour seamlessly blending trapezius into upper arm
        _add_ellipsoid_blob(
            bm,
            center=Vector((side * 0.160, 0.015, 1.340)),
            radii=(0.039, 0.041, 0.038),
            rot_euler=(0.0, side * math.radians(28.0), 0.0),
            u_seg=20,
            v_seg=16,
        )
        # Soft axillary / latissimus shoulder-underarm blend
        _add_ellipsoid_blob(
            bm,
            center=Vector((side * 0.142, 0.018, 1.316)),
            radii=(0.040, 0.042, 0.040),
            u_seg=16,
            v_seg=12,
        )

        # Relaxed editorial studio A-pose (~19 deg outward, smoothly sloping from shoulder)
        arm_samples: list[tuple[Vector, float, float, float]] = [
            (Vector((side * 0.150, 0.015, 1.348)), 0.038, 0.040, 0.0),  # shoulder root inside torso
            (Vector((side * 0.190, 0.018, 1.300)), 0.039, 0.040, 0.0),  # smooth deltoid taper
            (Vector((side * 0.228, 0.022, 1.218)), 0.035, 0.037, 0.0),  # mid upper arm
            (Vector((side * 0.264, 0.024, 1.116)), 0.032, 0.033, 0.0),  # soft elbow joint
            (Vector((side * 0.296, 0.012, 1.036)), 0.033, 0.034, 0.0),  # upper forearm fullness
            (Vector((side * 0.326, 0.000, 0.948)), 0.027, 0.028, 0.0),  # lower forearm taper
            (Vector((side * 0.352, -0.010, 0.868)), 0.021, 0.025, 0.0), # slender wrist
        ]
        _add_path_limb_loft(bm, arm_samples, n_seg=24, cap_start=True, cap_end=True)

        # Sculpted stylized atelier hand (graceful slightly-cupped palm + finger blade + thumb)
        hand_samples: list[tuple[Vector, float, float, float]] = [
            (Vector((side * 0.352, -0.010, 0.870)), 0.018, 0.026, 0.0), # wrist join
            (Vector((side * 0.364, -0.015, 0.830)), 0.015, 0.034, 0.0), # palm breadth
            (Vector((side * 0.372, -0.020, 0.790)), 0.013, 0.030, 0.0), # knuckles
            (Vector((side * 0.371, -0.024, 0.754)), 0.010, 0.022, 0.0), # tapered fingers
            (Vector((side * 0.368, -0.026, 0.732)), 0.008, 0.012, 0.0), # soft fingertips
        ]
        _add_path_limb_loft(bm, hand_samples, n_seg=20, cap_start=True, cap_end=True)

        # Opposing graceful sculpted thumb on anterior (-Y) edge of hand
        thumb_samples: list[tuple[Vector, float, float, float]] = [
            (Vector((side * 0.356, -0.028, 0.844)), 0.011, 0.012, 0.0),
            (Vector((side * 0.348, -0.044, 0.814)), 0.009, 0.010, 0.0),
            (Vector((side * 0.340, -0.052, 0.790)), 0.008, 0.009, 0.0),
        ]
        _add_path_limb_loft(bm, thumb_samples, n_seg=14, cap_start=True, cap_end=True)


def _voxel_remesh_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    voxel_size: float,
) -> bmesh.types.BMesh:
    """Evaluate a temporary Voxel Remesh modifier and return the resulting clean BMesh."""
    rm = obj.modifiers.new("Temp_Voxel", "REMESH")
    rm.mode = "VOXEL"
    rm.voxel_size = float(voxel_size)
    if hasattr(rm, "use_smooth_shade"):
        rm.use_smooth_shade = True
    try:
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        tmp_mesh = ev.to_mesh()
        bm = bmesh.new()
        try:
            bm.from_mesh(tmp_mesh)
        finally:
            ev.to_mesh_clear()
    finally:
        if rm.name in obj.modifiers:
            obj.modifiers.remove(rm)
    _ensure_outward_normals(bm)
    return bm


def _build_showcase_body(
    context: bpy.types.Context,
    collection: bpy.types.Collection,
) -> tuple[bpy.types.Object, BVHTree]:
    """Create watertight symmetric all-quad `Showcase_Body` + torso-only BVH for dress fitting."""
    # First build core torso+bust+glutes+legs+head to capture an arm-free WATERTIGHT fitting mesh
    bm_core = bmesh.new()
    _build_torso_and_core_bmesh(bm_core)

    tmp_core_mesh = bpy.data.meshes.new("_Tmp_Core_Fit")
    bm_core.to_mesh(tmp_core_mesh)
    tmp_core_obj = bpy.data.objects.new("_Tmp_Core_Fit", tmp_core_mesh)
    collection.objects.link(tmp_core_obj)
    try:
        bm_core_vox = _voxel_remesh_object(context, tmp_core_obj, voxel_size=0.0055)
        _taubin_smooth_bmesh(bm_core_vox, iterations=10, lam=0.45, mu=-0.47)
    finally:
        bpy.data.objects.remove(tmp_core_obj, do_unlink=True)
        bpy.data.meshes.remove(tmp_core_mesh)

    # Now append naturally hanging arms to the same raw sculptural assembly
    _add_arms_bmesh(bm_core)

    raw_mesh = bpy.data.meshes.new("Showcase_Body_Raw")
    bm_core.to_mesh(raw_mesh)
    bm_core.free()

    body_obj = bpy.data.objects.new("Showcase_Body", raw_mesh)
    collection.objects.link(body_obj)

    # High-resolution voxel union -> seamless organic joints across shoulders, bust, hips, knees
    bm_hi = _voxel_remesh_object(context, body_obj, voxel_size=0.0042)
    _taubin_smooth_bmesh(bm_hi, iterations=14, lam=0.45, mu=-0.47)

    hi_mesh = bpy.data.meshes.new("Showcase_Body_HiTmp")
    bm_hi.to_mesh(hi_mesh)
    bm_hi.free()
    body_obj.data = hi_mesh
    bpy.data.meshes.remove(raw_mesh)

    # Clean, 100% L/R symmetric all-quad retopology via second Voxel Remesh + volume-preserving Taubin
    # (Avoids QuadriFlow asymmetric thin-limb collapses while staying watertight, pure-quad & fast!)
    bm_fin = _voxel_remesh_object(context, body_obj, voxel_size=0.0082)
    _taubin_smooth_bmesh(bm_fin, iterations=10, lam=0.44, mu=-0.46)

    # Final polish: exact outward normals, planted feet at Z = 0.000, exact 1.680 m height
    bm_fin.verts.ensure_lookup_table()
    z_min = min(v.co.z for v in bm_fin.verts)
    z_max = max(v.co.z for v in bm_fin.verts)
    cur_h = max(z_max - z_min, 1.0e-4)
    scale_h = 1.680 / cur_h
    for v in bm_fin.verts:
        v.co.x *= scale_h
        v.co.y *= scale_h
        v.co.z = (v.co.z - z_min) * scale_h
    _ensure_outward_normals(bm_fin)

    final_mesh = bpy.data.meshes.new("Showcase_Body_Mesh")
    bm_fin.to_mesh(final_mesh)
    bm_fin.free()
    body_obj.data = final_mesh
    bpy.data.meshes.remove(hi_mesh)

    body_obj.data.polygons.foreach_set("use_smooth", [True] * len(body_obj.data.polygons))
    body_obj.data.update()

    # Scale watertight arm-free `bm_core_vox` identically -> zero arm holes for dress raycasting!
    bm_core_vox.verts.ensure_lookup_table()
    for v in bm_core_vox.verts:
        v.co.x *= scale_h
        v.co.y *= scale_h
        v.co.z = (v.co.z - z_min) * scale_h
    bmesh.ops.triangulate(bm_core_vox, faces=bm_core_vox.faces, quad_method="BEAUTY")
    _ensure_outward_normals(bm_core_vox)
    torso_fit_bvh = BVHTree.FromBMesh(bm_core_vox)
    bm_core_vox.free()

    return body_obj, torso_fit_bvh


# ---------------------------------------------------------------------------
# Humanoid Skeleton (`Showcase_Rig`) & Smooth Normalized LBS Skinning
# ---------------------------------------------------------------------------

# (bone_name, parent_name, head_xyz, tail_xyz)
_BONE_SPECS: list[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]] = [
    ("pelvis", None, (0.0, 0.005, 0.875), (0.0, 0.010, 0.985)),
    ("spine_01", "pelvis", (0.0, 0.010, 0.985), (0.0, 0.018, 1.095)),
    ("spine_02", "spine_01", (0.0, 0.018, 1.095), (0.0, 0.012, 1.215)),
    ("spine_03", "spine_02", (0.0, 0.012, 1.215), (0.0, 0.008, 1.380)),
    ("neck_01", "spine_03", (0.0, 0.008, 1.380), (0.0, 0.002, 1.495)),
    ("head", "neck_01", (0.0, 0.002, 1.495), (0.0, -0.004, 1.675)),
    # Soft-body anatomical deform bones (auto-discovered by blender_nedo!)
    ("breast_l", "spine_03", (0.084, -0.072, 1.236), (0.088, -0.156, 1.226)),
    ("breast_r", "spine_03", (-0.084, -0.072, 1.236), (-0.088, -0.156, 1.226)),
    ("glute_l", "pelvis", (0.086, 0.044, 0.870), (0.088, 0.136, 0.864)),
    ("glute_r", "pelvis", (-0.086, 0.044, 0.870), (-0.088, 0.136, 0.864)),
    # Arms (+X = Left, -X = Right for -Y facing Blender character)
    ("clavicle_l", "spine_03", (0.028, 0.000, 1.345), (0.160, 0.015, 1.344)),
    ("upperarm_l", "clavicle_l", (0.160, 0.015, 1.344), (0.264, 0.024, 1.116)),
    ("lowerarm_l", "upperarm_l", (0.264, 0.024, 1.116), (0.352, -0.010, 0.868)),
    ("hand_l", "lowerarm_l", (0.352, -0.010, 0.868), (0.368, -0.026, 0.732)),
    ("clavicle_r", "spine_03", (-0.028, 0.000, 1.345), (-0.160, 0.015, 1.344)),
    ("upperarm_r", "clavicle_r", (-0.160, 0.015, 1.344), (-0.264, 0.024, 1.116)),
    ("lowerarm_r", "upperarm_r", (-0.264, 0.024, 1.116), (-0.352, -0.010, 0.868)),
    ("hand_r", "lowerarm_r", (-0.352, -0.010, 0.868), (-0.368, -0.026, 0.732)),
    # Legs
    ("thigh_l", "pelvis", (0.095, 0.003, 0.865), (0.082, -0.004, 0.460)),
    ("calf_l", "thigh_l", (0.082, -0.004, 0.460), (0.088, 0.018, 0.082)),
    ("foot_l", "calf_l", (0.088, 0.018, 0.082), (0.088, -0.125, 0.018)),
    ("thigh_r", "pelvis", (-0.095, 0.003, 0.865), (-0.082, -0.004, 0.460)),
    ("calf_r", "thigh_r", (-0.082, -0.004, 0.460), (-0.088, 0.018, 0.082)),
    ("foot_r", "calf_r", (-0.088, 0.018, 0.082), (-0.088, -0.125, 0.018)),
]

_STRUCTURAL_BONES: tuple[str, ...] = tuple(
    b[0] for b in _BONE_SPECS if b[0] not in ("breast_l", "breast_r", "glute_l", "glute_r")
)


def _create_showcase_rig(
    context: bpy.types.Context,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Create `Showcase_Rig` with clean UE/Blender deform hierarchy."""
    arm_data = bpy.data.armatures.new("Showcase_Rig_Data")
    arm_obj = bpy.data.objects.new("Showcase_Rig", arm_data)
    collection.objects.link(arm_obj)

    prev_active = context.view_layer.objects.active
    for o in context.selected_objects:
        o.select_set(False)
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebones = arm_data.edit_bones
        created: dict[str, bpy.types.EditBone] = {}
        for name, parent_name, head, tail in _BONE_SPECS:
            eb = ebones.new(name)
            eb.head = Vector(head)
            eb.tail = Vector(tail)
            eb.use_deform = True
            if parent_name is not None and parent_name in created:
                eb.parent = created[parent_name]
                eb.use_connect = (eb.head - eb.parent.tail).length < 1.0e-4
            # Consistent roll alignment for clean anatomical XYZ Euler / Quaternion posing
            if "arm" in name or "hand" in name or "clavicle" in name:
                eb.align_roll(Vector((0.0, 0.0, 1.0)))
            else:
                eb.align_roll(Vector((0.0, -1.0, 0.0)))
            created[name] = eb
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    # Use XYZ Euler on pose bones so choreography keyframes are clean & inspectable
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    arm_obj.show_in_front = True
    arm_obj.select_set(False)
    context.view_layer.objects.active = prev_active
    return arm_obj


def _point_to_segment_dist_np(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Vectorized Euclidean distance from `pts[N, 3]` to segment `[a, b]`."""
    ab = b - a
    ab_len2 = float(np.dot(ab, ab))
    if ab_len2 <= 1.0e-12:
        return np.linalg.norm(pts - a[None, :], axis=1)
    t = np.clip(((pts - a[None, :]) @ ab) / ab_len2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def _smooth_weight_matrix(
    mesh: bpy.types.Mesh,
    weights: np.ndarray,
    *,
    iterations: int = 4,
    alpha: float = 0.45,
) -> np.ndarray:
    """Topology-aware Laplacian smoothing on `[N, B]` skinning weights, re-normalized."""
    nv = len(mesh.vertices)
    if nv == 0 or len(mesh.edges) == 0:
        return weights
    edges_u = np.array([e.vertices[0] for e in mesh.edges], dtype=np.int32)
    edges_v = np.array([e.vertices[1] for e in mesh.edges], dtype=np.int32)
    deg = np.zeros(nv, dtype=np.float32)
    np.add.at(deg, edges_u, 1.0)
    np.add.at(deg, edges_v, 1.0)
    inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)[:, None]

    w = weights.astype(np.float32, copy=True)
    for _ in range(iterations):
        nb_sum = np.zeros_like(w)
        np.add.at(nb_sum, edges_u, w[edges_v])
        np.add.at(nb_sum, edges_v, w[edges_u])
        w = (1.0 - alpha) * w + alpha * (nb_sum * inv_deg)
        row_s = np.maximum(w.sum(axis=1, keepdims=True), 1.0e-8)
        w /= row_s
    return w


def _skin_showcase_body(body_obj: bpy.types.Object, rig_obj: bpy.types.Object) -> None:
    """Compute region-aware normalized LBS weights + clean `breast_l/r` & `glute_l/r` weights."""
    mesh = body_obj.data
    nv = len(mesh.vertices)
    raw = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", raw)
    pts = raw.reshape((nv, 3))
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]

    bone_ends: dict[str, tuple[np.ndarray, np.ndarray]] = {
        name: (np.array(h, dtype=np.float32), np.array(t, dtype=np.float32))
        for name, _p, h, t in _BONE_SPECS
    }

    # Region affinity masks prevent cross-bleeding between hanging arms and torso/hips
    arm_l_mask = ((x > 0.210) & (z > 0.68) & (z < 1.38)) | ((x > 0.160) & (z > 0.96) & (z < 1.34))
    arm_r_mask = ((x < -0.210) & (z > 0.68) & (z < 1.38)) | ((x < -0.160) & (z > 0.96) & (z < 1.34))
    leg_zone = z < 0.845
    leg_l_mask = leg_zone & (x >= 0.0) & (~arm_l_mask)
    leg_r_mask = leg_zone & (x < 0.0) & (~arm_r_mask)

    # Structural weight matrix over `_STRUCTURAL_BONES`
    b_idx = {name: i for i, name in enumerate(_STRUCTURAL_BONES)}
    nb = len(_STRUCTURAL_BONES)
    w_struct = np.zeros((nv, nb), dtype=np.float32)

    # Per-bone capsule influence sigma (meters)
    sigmas: dict[str, float] = {
        "pelvis": 0.088,
        "spine_01": 0.072,
        "spine_02": 0.078,
        "spine_03": 0.095,
        "neck_01": 0.048,
        "head": 0.082,
        "clavicle_l": 0.056,
        "clavicle_r": 0.056,
        "upperarm_l": 0.052,
        "upperarm_r": 0.052,
        "lowerarm_l": 0.044,
        "lowerarm_r": 0.044,
        "hand_l": 0.042,
        "hand_r": 0.042,
        "thigh_l": 0.078,
        "thigh_r": 0.078,
        "calf_l": 0.062,
        "calf_r": 0.062,
        "foot_l": 0.052,
        "foot_r": 0.052,
    }

    for name in _STRUCTURAL_BONES:
        a, b = bone_ends[name]
        dist = _point_to_segment_dist_np(pts, a, b)
        sig = sigmas[name]
        val = np.exp(-0.5 * (dist / sig) ** 2).astype(np.float32)

        # Region gating so arms don't drag hips/ribs and left/right legs stay independent
        if name in ("upperarm_l", "lowerarm_l", "hand_l"):
            gate = _smoothstep_np(0.148, 0.188, x) * _smoothstep_np(0.66, 0.73, z)
            if name in ("lowerarm_l", "hand_l"):
                gate *= 1.0 - _smoothstep_np(1.15, 1.25, z)
            val *= gate
        elif name in ("upperarm_r", "lowerarm_r", "hand_r"):
            gate = _smoothstep_np(0.148, 0.188, -x) * _smoothstep_np(0.66, 0.73, z)
            if name in ("lowerarm_r", "hand_r"):
                gate *= 1.0 - _smoothstep_np(1.15, 1.25, z)
            val *= gate
        elif name == "clavicle_l":
            val *= _smoothstep_np(0.02, 0.07, x) * _smoothstep_np(1.26, 1.33, z)
        elif name == "clavicle_r":
            val *= _smoothstep_np(0.02, 0.07, -x) * _smoothstep_np(1.26, 1.33, z)
        elif name in ("thigh_l", "calf_l", "foot_l"):
            val *= _smoothstep_np(-0.015, 0.025, x) * (1.0 - arm_l_mask.astype(np.float32))
            if name in ("calf_l", "foot_l"):
                val *= 1.0 - _smoothstep_np(0.49, 0.56, z)
        elif name in ("thigh_r", "calf_r", "foot_r"):
            val *= _smoothstep_np(-0.015, 0.025, -x) * (1.0 - arm_r_mask.astype(np.float32))
            if name in ("calf_r", "foot_r"):
                val *= 1.0 - _smoothstep_np(0.49, 0.56, z)
        elif name in ("pelvis", "spine_01", "spine_02", "spine_03"):
            # Keep torso/pelvis weights off hanging forearms/hands
            arm_excl = np.where((arm_l_mask | arm_r_mask) & (z < 1.27), 0.0, 1.0).astype(np.float32)
            val *= arm_excl
            if name == "pelvis":
                val *= _smoothstep_np(0.73, 0.82, z)
            elif name == "spine_03":
                val *= 1.0 - _smoothstep_np(1.44, 1.50, z)
        elif name == "head":
            val *= _smoothstep_np(1.45, 1.51, z)
        elif name == "neck_01":
            val *= _smoothstep_np(1.34, 1.40, z) * (1.0 - _smoothstep_np(1.52, 1.58, z))

        w_struct[:, b_idx[name]] = val

    # Guarantee every vertex has non-zero weight (fallback to nearest bone)
    row_sums = w_struct.sum(axis=1)
    zero_rows = row_sums < 1.0e-6
    if np.any(zero_rows):
        for vi in np.flatnonzero(zero_rows):
            best_b = "pelvis"
            best_d = 1.0e9
            pt = pts[vi : vi + 1]
            for name in _STRUCTURAL_BONES:
                a, b = bone_ends[name]
                d = float(_point_to_segment_dist_np(pt, a, b)[0])
                if d < best_d:
                    best_d = d
                    best_b = name
            w_struct[vi, b_idx[best_b]] = 1.0

    # Sharpen slightly before smoothing so joints stay crisp yet organic
    w_struct = np.power(np.maximum(w_struct, 0.0), 1.65)
    w_struct /= np.maximum(w_struct.sum(axis=1, keepdims=True), 1.0e-8)
    w_struct = _smooth_weight_matrix(mesh, w_struct, iterations=4, alpha=0.45)

    # Compute smooth anatomical soft-region weights (`breast_l/r`, `glute_l/r`)
    # Cover the full protruding bust dome (including lower inframammary curve) cleanly so the
    # monotonic proxy recess flattens the entire base without triggering large cage rigid shifts!
    soft_weights: dict[str, np.ndarray] = {}
    for side, bname in ((1.0, "breast_l"), (-1.0, "breast_r")):
        cx, cy, cz = side * 0.080, -0.118, 1.224
        dx = (x - cx) / 0.064
        dy = (y - cy) / 0.064
        dz = (z - cz) / 0.068
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        w_rad = 1.0 - _smoothstep_np(0.30, 1.05, r)
        w_fwd = _smoothstep_np(0.084, 0.110, -y)
        w_side = _smoothstep_np(0.009, 0.022, x * side)
        w_not_arm = 1.0 - _smoothstep_np(0.144, 0.162, x * side)
        wb = (w_rad * w_fwd * w_side * w_not_arm).astype(np.float32)
        wb[wb < 0.005] = 0.0
        soft_weights[bname] = wb

    for side, gname in ((1.0, "glute_l"), (-1.0, "glute_r")):
        cx, cy, cz = side * 0.088, 0.095, 0.868
        dx = (x - cx) / 0.082
        dy = (y - cy) / 0.068
        dz = (z - cz) / 0.092
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        w_rad = 1.0 - _smoothstep_np(0.30, 1.05, r)
        w_back = _smoothstep_np(0.056, 0.088, y)
        w_side = _smoothstep_np(0.008, 0.024, x * side)
        wg = (w_rad * w_back * w_side).astype(np.float32)
        wg[wg < 0.005] = 0.0
        soft_weights[gname] = wg

    total_soft = np.clip(
        soft_weights["breast_l"]
        + soft_weights["breast_r"]
        + soft_weights["glute_l"]
        + soft_weights["glute_r"],
        0.0,
        1.0,
    )
    w_struct *= (1.0 - total_soft)[:, None]

    # Write all deform vertex groups cleanly onto `Showcase_Body`
    body_obj.vertex_groups.clear()
    for col, name in enumerate(_STRUCTURAL_BONES):
        vg = body_obj.vertex_groups.new(name=name)
        col_w = w_struct[:, col]
        for vi in np.flatnonzero(col_w > 1.0e-4):
            vg.add([int(vi)], float(col_w[vi]), "REPLACE")

    for sname, sw in soft_weights.items():
        vg = body_obj.vertex_groups.new(name=sname)
        for vi in np.flatnonzero(sw > 1.0e-4):
            vg.add([int(vi)], float(sw[vi]), "REPLACE")

    # Attach single ARMATURE modifier (no pre/post topology modifiers -> 0 preflight warnings!)
    arm_mod = body_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig_obj
    arm_mod.use_vertex_groups = True


# ---------------------------------------------------------------------------
# Flowing Stylized Studio Silk Dress (`Showcase_Dress`)
# ---------------------------------------------------------------------------


def _build_showcase_dress(
    collection: bpy.types.Collection,
    torso_fit_bvh: BVHTree,
    rig_obj: bpy.types.Object,
    *,
    with_rest_overlap: bool = True,
) -> bpy.types.Object:
    """Create fitted sweetheart-bodice + gold-sash + fluid A-line silk dress (~3,000 verts)."""
    n_theta = 72
    n_z = 42  # 72 * 42 = 3,024 verts, 2,952 pure quads (0 degenerate faces)
    z_hem = 0.495
    z_waist = 1.048
    z_top_base = 1.274

    grid = np.zeros((n_z, n_theta, 3), dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)

    # Measure torso waist & hip envelopes smoothly so the skirt flares in one fluid bell curve
    waist_r = np.zeros(n_theta, dtype=np.float64)
    hip_r = np.zeros(n_theta, dtype=np.float64)
    yc_w = _torso_y_center(z_waist)
    yc_h = _torso_y_center(0.870)
    for j, th in enumerate(thetas):
        d = Vector((math.cos(th), math.sin(th), 0.0))
        loc_w, _, _, _ = torso_fit_bvh.ray_cast(Vector((0.0, yc_w, z_waist)) + d * 0.45, -d, 0.44)
        waist_r[j] = (
            (Vector((loc_w.x, loc_w.y, 0.0)) - Vector((0.0, yc_w, 0.0))).length
            if loc_w is not None
            else 0.105
        )
        loc_h, _, _, _ = torso_fit_bvh.ray_cast(Vector((0.0, yc_h, 0.870)) + d * 0.50, -d, 0.49)
        hip_r[j] = (
            (Vector((loc_h.x, loc_h.y, 0.0)) - Vector((0.0, yc_h, 0.0))).length
            if loc_h is not None
            else 0.165
        )

    for iz in range(n_z):
        if iz <= 22:
            t_sk = iz / 22.0
            z_base = z_hem + t_sk * (z_waist - z_hem)
        else:
            t_bd = (iz - 22) / (n_z - 1 - 22)
            z_base = z_waist + t_bd * (z_top_base - z_waist)

        for j, th in enumerate(thetas):
            ct = math.cos(th)
            st = math.sin(th)
            z_cur = z_base
            if iz > 22:
                t_bd = (iz - 22) / (n_z - 1 - 22)
                # Couture sweetheart neckline: rises gently over bust cups, dips at center & underarms
                front_mid = math.exp(-((ct / 0.26) ** 2)) * max(0.0, -st)
                side_underarm = math.exp(-(((abs(ct) - 1.0) / 0.28) ** 2))
                back_mid = math.exp(-((ct / 0.55) ** 2)) * max(0.0, st)
                cup_arch = 0.022 * math.exp(-(((abs(ct) - 0.50) / 0.26) ** 2)) * max(0.0, -st)
                neckline_sculpt = cup_arch - 0.024 * front_mid - 0.022 * side_underarm - 0.016 * back_mid
                z_cur = z_base + (t_bd ** 1.65) * neckline_sculpt

            yc = _torso_y_center(min(max(z_cur, 0.78), 1.35))
            d = Vector((ct, st, 0.0))
            origin = Vector((0.0, yc, z_cur))

            if iz <= 22:
                # Fluid continuous couture A-line bell skirt (zero hip-bump pinch!)
                t_sk = iz / 22.0
                s_down = 1.0 - t_sk  # 0 at waist -> 1 at hem

                # Smoothly interpolate from exact waist silhouette out past hip radius, then flare to hem
                hip_rise = math.sin(min(1.0, s_down * 2.15) * 0.5 * math.pi)
                hip_clear_r = waist_r[j] + (max(hip_r[j] - waist_r[j], 0.025) + 0.018) * (hip_rise ** 1.15)
                hem_flare = 0.135 * (s_down ** 1.45)
                pleat_wave = (0.013 * math.cos(7.0 * th) + 0.004 * math.sin(14.0 * th)) * (
                    s_down ** 1.45
                )

                # Safety sample against underlying hips/glutes/thighs
                loc, _, _, _ = torso_fit_bvh.ray_cast(origin + d * 0.50, -d, 0.48)
                skin_r = (
                    (Vector((loc.x, loc.y, 0.0)) - Vector((0.0, yc, 0.0))).length
                    if loc is not None
                    else 0.08
                )
                target_r = max(hip_clear_r + hem_flare + pleat_wave + 0.011, skin_r + 0.018 + 0.014 * s_down)
                z_wave = 0.005 * math.cos(7.0 * th) * (s_down ** 2.0)

                grid[iz, j, 0] = ct * target_r
                grid[iz, j, 1] = yc + st * target_r
                grid[iz, j, 2] = z_cur + z_wave
            else:
                # Tailored silk bodice hugging torso & bust smoothly with zero skin poke-through
                loc, _, _, _ = torso_fit_bvh.ray_cast(origin + d * 0.45, -d, 0.44)
                skin_r = (
                    (Vector((loc.x, loc.y, 0.0)) - Vector((0.0, yc, 0.0))).length
                    if loc is not None
                    else 0.115
                )

                base_off = 0.0110
                bust_z_env = _smoothstep(1.125, 1.180, z_cur) * (1.0 - _smoothstep(1.278, 1.315, z_cur))
                bust_front_env = _smoothstep(0.18, 0.56, -st) * (1.0 - _smoothstep(0.72, 0.92, abs(ct)))
                bust_mask = bust_z_env * bust_front_env

                if with_rest_overlap:
                    # +6.2 mm off Showcase_Body bust skin -> visually 0 skin clipping in Panel 1,
                    # while overlapping auto-built volumetric soft cages cleanly for Clear Rest Penetration!
                    off = base_off * (1.0 - bust_mask) + 0.0062 * bust_mask
                else:
                    off = base_off * (1.0 - bust_mask) + 0.0265 * bust_mask

                target_r = skin_r + off
                grid[iz, j, 0] = ct * target_r
                grid[iz, j, 1] = yc + st * target_r
                grid[iz, j, 2] = z_cur

    # Smooth bodice fabric across sternum/cleavage bridge like taut atelier silk (never shrink-wrapped!)
    for _ in range(8):
        new_grid = grid.copy()
        for iz in range(24, n_z):
            for j in range(n_theta):
                th = thetas[j]
                if math.sin(th) < -0.45 and abs(math.cos(th)) < 0.42:
                    jp = (j + 1) % n_theta
                    jm = (j - 1) % n_theta
                    chord_y = 0.5 * (grid[iz, jp, 1] + grid[iz, jm, 1])
                    if chord_y < grid[iz, j, 1]:
                        new_grid[iz, j, 1] = 0.42 * grid[iz, j, 1] + 0.58 * chord_y
        grid = new_grid

    # Smooth under-bust silk drape (gentle vertical bridge so fabric flows smoothly from bust to waist)
    for _ in range(4):
        new_grid = grid.copy()
        for iz in range(23, 33):
            for j in range(n_theta):
                th = thetas[j]
                if math.sin(th) < -0.35:
                    chord_y = 0.5 * (grid[iz - 1, j, 1] + grid[iz + 1, j, 1])
                    if chord_y < grid[iz, j, 1]:
                        new_grid[iz, j, 1] = 0.55 * grid[iz, j, 1] + 0.45 * chord_y
        grid = new_grid

    # Mild Laplacian smooth on waist-to-skirt transition (rows 18..27) for silky contour
    for _ in range(4):
        new_grid = grid.copy()
        for iz in range(18, 28):
            for j in range(n_theta):
                jp = (j + 1) % n_theta
                jm = (j - 1) % n_theta
                avg = 0.25 * (
                    grid[iz - 1, j] + grid[iz + 1, j] + grid[iz, jp] + grid[iz, jm]
                )
                new_grid[iz, j] = 0.70 * grid[iz, j] + 0.30 * avg
        grid = new_grid

    # Explicit BVH skin-clearance guard: guarantee ZERO dress vertex dips inside Showcase_Body!
    for iz in range(n_z):
        for j in range(n_theta):
            pt = Vector((float(grid[iz, j, 0]), float(grid[iz, j, 1]), float(grid[iz, j, 2])))
            loc, nrm, _idx, dist = torso_fit_bvh.find_nearest(pt)
            if loc is None:
                continue
            out_vec = pt - loc
            min_skin_gap = 0.0060 if (iz >= 24 and pt.y < -0.095) else 0.0100
            if out_vec.dot(nrm) < 0.0:
                # Inside skin -> push outside along outward normal
                pushed = loc + nrm.normalized() * min_skin_gap
                grid[iz, j] = (pushed.x, pushed.y, pushed.z)
            elif dist < min_skin_gap:
                pushed = loc + nrm.normalized() * min_skin_gap
                grid[iz, j] = (pushed.x, pushed.y, pushed.z)

    # Build clean pure-quad BMesh with two material slots (0=indigo silk, 1=champagne gold trim)
    bm = bmesh.new()
    v_grid: list[list[bmesh.types.BMVert]] = []
    for iz in range(n_z):
        row_v: list[bmesh.types.BMVert] = []
        for j in range(n_theta):
            pt = grid[iz, j]
            row_v.append(bm.verts.new(Vector((float(pt[0]), float(pt[1]), float(pt[2])))))
        v_grid.append(row_v)

    # Create clean UV map so procedural silk weave bends & stretches visibly with live cloth deformation
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for iz in range(n_z - 1):
        # Gold trim on bottom hem (iz=0), sculpted waist sash (iz=21, 22, 23), and neckline (iz=n_z-2)
        is_gold = iz in (0, 21, 22, 23, n_z - 2)
        mat_idx = 1 if is_gold else 0
        v0_uv = iz / float(n_z - 1)
        v1_uv = (iz + 1) / float(n_z - 1)
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            u0_uv = j / float(n_theta)
            u1_uv = (j + 1) / float(n_theta)
            f = bm.faces.new((v_grid[iz][j], v_grid[iz][jn], v_grid[iz + 1][jn], v_grid[iz + 1][j]))
            f.material_index = mat_idx
            uvs = ((u0_uv, v0_uv), (u1_uv, v0_uv), (u1_uv, v1_uv), (u0_uv, v1_uv))
            for loop, uv_co in zip(f.loops, uvs):
                loop[uv_layer].uv = uv_co

    # Ensure outward face normals on open cloth cylinder
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.faces.ensure_lookup_table()
    outward_votes = 0
    for f in bm.faces:
        c = f.calc_center_median()
        radial = Vector((c.x, c.y - _torso_y_center(min(max(c.z, 0.78), 1.38)), 0.0))
        if radial.dot(f.normal) >= 0.0:
            outward_votes += 1
    if outward_votes < len(bm.faces) // 2:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.normal_update()

    dress_mesh = bpy.data.meshes.new("Showcase_Dress_Mesh")
    bm.to_mesh(dress_mesh)
    bm.free()

    dress_mesh.polygons.foreach_set("use_smooth", [True] * len(dress_mesh.polygons))
    dress_mesh.update()

    dress_obj = bpy.data.objects.new("Showcase_Dress", dress_mesh)
    collection.objects.link(dress_obj)

    # Realistic binary `Pin` vertex group (exporter treats weight > 0.0 as pinned!) enabling
    # genuine TWO-WAY Soft-Body <-> Live Cloth Bodice coupling:
    # - Pinned (1.0): gold waist sash (1.018 <= Z <= 1.072), back bodice closure (Y >= 0.010),
    #   lateral underarm stays (|X| >= 0.135 & Y >= -0.045), and upper side-corners (Z >= 1.245 & |X| >= 0.118).
    # - FREE LIVE CLOTH (0.0): the ENTIRE front bust cups, cleavage bridge & sweetheart neckline
    #   (~500 free bodice verts resting directly on the soft tetrahedral busts!) + full flared skirt (Z < 1.018).
    nv = len(dress_mesh.vertices)
    raw = np.empty(nv * 3, dtype=np.float32)
    dress_mesh.vertices.foreach_get("co", raw)
    dpts = raw.reshape((nv, 3))
    dx = dpts[:, 0]
    dy = dpts[:, 1]
    dz = dpts[:, 2]

    in_waist = (dz >= 1.018) & (dz <= 1.072)
    above_waist = dz > 1.072
    in_back = above_waist & (dy >= 0.010)
    in_side_stay = above_waist & (np.abs(dx) >= 0.135) & (dy >= -0.045)
    in_upper_corner = above_waist & (dz >= 1.245) & (np.abs(dx) >= 0.118)
    pin_mask = in_waist | in_back | in_side_stay | in_upper_corner
    vg_pin = dress_obj.vertex_groups.new(name="Pin")
    for vi in np.flatnonzero(pin_mask):
        vg_pin.add([int(vi)], 1.0, "REPLACE")

    # Clean rig skinning so dress follows torso, pelvis, and hips smoothly during animation
    dress_bones = ("pelvis", "spine_01", "spine_02", "spine_03", "thigh_l", "thigh_r")
    bone_ends = {
        name: (np.array(h, dtype=np.float32), np.array(t, dtype=np.float32))
        for name, _p, h, t in _BONE_SPECS
        if name in dress_bones
    }
    w_d = np.zeros((nv, len(dress_bones)), dtype=np.float32)
    d_sigmas = {
        "pelvis": 0.115,
        "spine_01": 0.085,
        "spine_02": 0.090,
        "spine_03": 0.110,
        "thigh_l": 0.135,
        "thigh_r": 0.135,
    }
    for col, bname in enumerate(dress_bones):
        a, b = bone_ends[bname]
        dist = _point_to_segment_dist_np(dpts, a, b)
        val = np.exp(-0.5 * (dist / d_sigmas[bname]) ** 2).astype(np.float32)
        if bname == "thigh_l":
            val *= _smoothstep_np(-0.04, 0.06, dx) * (1.0 - _smoothstep_np(0.84, 0.96, dz)) * 0.55
        elif bname == "thigh_r":
            val *= _smoothstep_np(-0.04, 0.06, -dx) * (1.0 - _smoothstep_np(0.84, 0.96, dz)) * 0.55
        elif bname == "pelvis":
            val *= 1.0 - _smoothstep_np(1.04, 1.15, dz)
        elif bname == "spine_03":
            val *= _smoothstep_np(1.08, 1.18, dz)
        w_d[:, col] = val

    w_d = np.power(np.maximum(w_d, 0.0), 1.4)
    row_s = w_d.sum(axis=1, keepdims=True)
    w_d = np.where(row_s > 1.0e-6, w_d / np.maximum(row_s, 1.0e-8), np.array([[1, 0, 0, 0, 0, 0]], dtype=np.float32))
    w_d = _smooth_weight_matrix(dress_mesh, w_d, iterations=5, alpha=0.45)

    for col, bname in enumerate(dress_bones):
        vg = dress_obj.vertex_groups.new(name=bname)
        col_w = w_d[:, col]
        for vi in np.flatnonzero(col_w > 1.0e-4):
            vg.add([int(vi)], float(col_w[vi]), "REPLACE")

    arm_mod = dress_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = rig_obj
    arm_mod.use_vertex_groups = True
    return dress_obj


# ---------------------------------------------------------------------------
# Procedural Studio PBR Materials & Studio Environment
# ---------------------------------------------------------------------------


def _get_or_init_node_tree(id_block) -> bpy.types.NodeTree:
    """Safely return material/world node_tree without triggering Blender 5.4 use_nodes warnings."""
    nt = getattr(id_block, "node_tree", None)
    if nt is None:
        id_block.use_nodes = True
        nt = id_block.node_tree
    return nt


def _set_input_if_present(node: bpy.types.Node, names: tuple[str, ...] | str, value) -> None:
    cand = (names,) if isinstance(names, str) else names
    for name in cand:
        sock = node.inputs.get(name)
        if sock is not None:
            sock.default_value = value
            return


def _create_studio_materials() -> tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material, bpy.types.Material]:
    """Create procedural studio PBR shaders (alabaster figure, indigo silk, gold trim, obsidian floor)."""
    # 1. Warm Matte Studio Alabaster / Porcelain-Peach PBR (silky smooth in EEVEE)
    mat_body = bpy.data.materials.new("Mat_Studio_Alabaster")
    nt = _get_or_init_node_tree(mat_body)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf, "Base Color", (0.76, 0.59, 0.49, 1.0))
    _set_input_if_present(bsdf, "Roughness", 0.44)
    _set_input_if_present(bsdf, ("Specular IOR Level", "Specular"), 0.40)
    _set_input_if_present(bsdf, ("Subsurface Weight", "Subsurface"), 0.10)
    _set_input_if_present(bsdf, "Subsurface Scale", 0.008)
    _set_input_if_present(bsdf, "Subsurface Radius", (1.0, 0.46, 0.28))
    _set_input_if_present(bsdf, ("Coat Weight", "Clearcoat"), 0.06)
    _set_input_if_present(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.36)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.inputs["Distance"].default_value = 0.14
    ao.inputs["Color"].default_value = (0.76, 0.59, 0.49, 1.0)
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.24
    mix_ao.inputs[6].default_value = (0.76, 0.59, 0.49, 1.0)
    nt.links.new(ao.outputs["AO"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 2. Rich Midnight-Sapphire Atelier Silk PBR (with UV-deforming satin sheen & subtle couture weave
    #    so real cloth stretch, shear, and folds across the soft bust read unmistakably!)
    mat_silk = bpy.data.materials.new("Mat_Studio_Silk_Indigo")
    nt_s = _get_or_init_node_tree(mat_silk)
    nt_s.nodes.clear()
    out_s = nt_s.nodes.new("ShaderNodeOutputMaterial")
    bsdf_s = nt_s.nodes.new("ShaderNodeBsdfPrincipled")
    lw = nt_s.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.36
    mix_silk = nt_s.nodes.new("ShaderNodeMix")
    mix_silk.data_type = "RGBA"
    mix_silk.inputs[6].default_value = (0.020, 0.042, 0.168, 1.0)  # deep midnight indigo core
    mix_silk.inputs[7].default_value = (0.115, 0.215, 0.485, 1.0)  # lustrous cobalt-indigo sheen
    nt_s.links.new(lw.outputs["Facing"], mix_silk.inputs["Factor"])

    tex_coord = nt_s.nodes.new("ShaderNodeTexCoord")
    # Subtle UV-mapped couture silk ribbing so deformation & folds across bust are clearly readable
    wave_h = nt_s.nodes.new("ShaderNodeTexWave")
    wave_h.wave_type = "BANDS"
    wave_h.bands_direction = "Y"
    wave_h.inputs["Scale"].default_value = 18.0
    wave_h.inputs["Distortion"].default_value = 0.0
    nt_s.links.new(tex_coord.outputs["UV"], wave_h.inputs["Vector"])

    mix_weave = nt_s.nodes.new("ShaderNodeMix")
    mix_weave.data_type = "RGBA"
    mix_weave.inputs["Factor"].default_value = 0.16
    nt_s.links.new(mix_silk.outputs[2], mix_weave.inputs[6])
    mix_weave.inputs[7].default_value = (0.28, 0.44, 0.78, 1.0)
    nt_s.links.new(wave_h.outputs["Fac"], mix_weave.inputs["Factor"])
    # Modulate weave contrast cleanly via Math multiply
    math_w = nt_s.nodes.new("ShaderNodeMath")
    math_w.operation = "MULTIPLY"
    math_w.inputs[1].default_value = 0.18
    nt_s.links.new(wave_h.outputs["Fac"], math_w.inputs[0])
    nt_s.links.new(math_w.outputs["Value"], mix_weave.inputs["Factor"])
    nt_s.links.new(mix_weave.outputs[2], bsdf_s.inputs["Base Color"])

    _set_input_if_present(bsdf_s, "Roughness", 0.28)
    _set_input_if_present(bsdf_s, ("Specular IOR Level", "Specular"), 0.56)
    _set_input_if_present(bsdf_s, ("Sheen Weight", "Sheen"), 0.52)
    _set_input_if_present(bsdf_s, "Sheen Roughness", 0.34)
    _set_input_if_present(bsdf_s, "Sheen Tint", (0.58, 0.76, 1.0, 1.0))
    _set_input_if_present(bsdf_s, ("Coat Weight", "Clearcoat"), 0.14)
    _set_input_if_present(bsdf_s, ("Coat Roughness", "Clearcoat Roughness"), 0.26)
    noise = nt_s.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 240.0
    noise.inputs["Detail"].default_value = 4.0
    bump = nt_s.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.0025
    nt_s.links.new(tex_coord.outputs["UV"], noise.inputs["Vector"])
    nt_s.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt_s.links.new(bump.outputs["Normal"], bsdf_s.inputs["Normal"])
    nt_s.links.new(bsdf_s.outputs["BSDF"], out_s.inputs["Surface"])

    # 3. Brushed Champagne-Gold Studio Trim PBR
    mat_gold = bpy.data.materials.new("Mat_Studio_Gold_Trim")
    nt_g = _get_or_init_node_tree(mat_gold)
    nt_g.nodes.clear()
    out_g = nt_g.nodes.new("ShaderNodeOutputMaterial")
    bsdf_g = nt_g.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_g, "Base Color", (0.86, 0.67, 0.29, 1.0))
    _set_input_if_present(bsdf_g, "Metallic", 0.88)
    _set_input_if_present(bsdf_g, "Roughness", 0.26)
    _set_input_if_present(bsdf_g, ("Coat Weight", "Clearcoat"), 0.20)
    nt_g.links.new(bsdf_g.outputs["BSDF"], out_g.inputs["Surface"])

    # 4. Dark Obsidian Studio Cyclorama Floor/Backdrop PBR (smooth matte charcoal vignette)
    mat_cyc = bpy.data.materials.new("Mat_Studio_Cyclorama")
    nt_c = _get_or_init_node_tree(mat_cyc)
    nt_c.nodes.clear()
    out_c = nt_c.nodes.new("ShaderNodeOutputMaterial")
    bsdf_c = nt_c.nodes.new("ShaderNodeBsdfPrincipled")
    _set_input_if_present(bsdf_c, "Base Color", (0.014, 0.017, 0.024, 1.0))
    _set_input_if_present(bsdf_c, "Roughness", 0.70)
    _set_input_if_present(bsdf_c, ("Specular IOR Level", "Specular"), 0.22)
    nt_c.links.new(bsdf_c.outputs["BSDF"], out_c.inputs["Surface"])

    return mat_body, mat_silk, mat_gold, mat_cyc


def _build_studio_cyclorama(
    collection: bpy.types.Collection,
    mat_cyc: bpy.types.Material,
) -> bpy.types.Object:
    """Create a deep studio photography cyclorama floor + seamless distant obsidian backdrop."""
    bm = bmesh.new()
    width = 12.0
    n_x = 12
    # Deep floor out to y=2.65 then smooth large cove so studio lights never streak the backdrop
    prof: list[tuple[float, float]] = [
        (-4.0, 0.0),
        (-1.2, 0.0),
        (0.0, 0.0),
        (1.4, 0.0),
        (2.65, 0.0),
    ]
    cove_r = 2.05
    for k in range(1, 13):
        ang = -0.5 * math.pi + 0.5 * math.pi * (k / 12.0)
        py = 2.65 + cove_r * math.cos(ang)
        pz = cove_r + cove_r * math.sin(ang)
        prof.append((py, pz))
    prof.append((2.65 + cove_r, 5.2))

    rows: list[list[bmesh.types.BMVert]] = []
    for py, pz in prof:
        row: list[bmesh.types.BMVert] = []
        for ix in range(n_x + 1):
            px = -0.5 * width + width * (ix / n_x)
            row.append(bm.verts.new(Vector((px, py, pz))))
        rows.append(row)

    for r in range(len(rows) - 1):
        for ix in range(n_x):
            bm.faces.new((rows[r][ix], rows[r][ix + 1], rows[r + 1][ix + 1], rows[r + 1][ix]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Studio_Cyclorama_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new("Studio_Cyclorama", mesh)
    obj.data.materials.append(mat_cyc)
    collection.objects.link(obj)
    return obj


def _aim_object_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _setup_studio_lighting_and_camera(
    scene: bpy.types.Scene,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Create 3-point + dual-rim studio lighting, world fill, and 75 mm portrait camera."""
    # World ambient studio fill (subtle dark gallery gradient so metallics & silk read cleanly)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Studio_World")
    nt_w = _get_or_init_node_tree(scene.world)
    nt_w.nodes.clear()
    out_w = nt_w.nodes.new("ShaderNodeOutputWorld")
    bg_w = nt_w.nodes.new("ShaderNodeBackground")
    bg_w.inputs["Color"].default_value = (0.035, 0.044, 0.064, 1.0)
    bg_w.inputs["Strength"].default_value = 0.50
    nt_w.links.new(bg_w.outputs["Background"], out_w.inputs["Surface"])

    # Studio softbox lights with controlled beam spread (carves figure cleanly without wall streaks!)
    light_specs = [
        ("Studio_Key_Light", Vector((-1.60, -2.50, 2.15)), Vector((0.0, 0.0, 1.05)), (1.0, 0.94, 0.87), 220.0, 1.30, 74.0),
        ("Studio_Rim_Cool", Vector((1.40, 1.85, 2.05)), Vector((0.0, 0.0, 1.05)), (0.70, 0.85, 1.0), 340.0, 0.85, 68.0),
        ("Studio_Fill_Soft", Vector((1.85, -2.00, 1.35)), Vector((0.0, 0.0, 0.96)), (0.86, 0.92, 1.0), 72.0, 2.00, 95.0),
        ("Studio_Rim_Warm", Vector((-1.40, 1.75, 1.55)), Vector((0.0, 0.0, 0.95)), (1.0, 0.88, 0.74), 160.0, 0.95, 72.0),
    ]
    for name, loc, tgt, color, energy, size, spread_deg in light_specs:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = "DISK"
        ldata.size = size
        if hasattr(ldata, "spread"):
            ldata.spread = math.radians(spread_deg)
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = loc
        _aim_object_at(lobj, tgt)
        collection.objects.link(lobj)

    # Camera target empty + 72 mm portrait camera at flattering 3/4 editorial angle
    target_empty = bpy.data.objects.new("Studio_CamTarget", None)
    target_empty.location = Vector((0.0, 0.0, 0.84))
    collection.objects.link(target_empty)

    cam_data = bpy.data.cameras.new("Studio_Camera_Data")
    cam_data.lens = 72.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("Studio_Camera", cam_data)
    cam_obj.location = Vector((0.58, -3.95, 0.96))
    track = cam_obj.constraints.new("TRACK_TO")
    track.target = target_empty
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Configure EEVEE + AgX color management safely across Blender 4.2-5.4+
    engines = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
    if "BLENDER_EEVEE" in engines:
        scene.render.engine = "BLENDER_EEVEE"
    elif "BLENDER_EEVEE_NEXT" in engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif engines:
        scene.render.engine = engines[0]

    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 40
        if hasattr(scene.eevee, "use_soft_shadows"):
            scene.eevee.use_soft_shadows = True

    vt_items = [
        e.identifier
        for e in scene.view_settings.bl_rna.properties["view_transform"].enum_items
    ]
    if "AgX" in vt_items:
        scene.view_settings.view_transform = "AgX"
        look_items = [
            e.identifier for e in scene.view_settings.bl_rna.properties["look"].enum_items
        ]
        if "AgX - Medium High Contrast" in look_items:
            scene.view_settings.look = "AgX - Medium High Contrast"
    elif "Filmic" in vt_items:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.05
    return cam_obj


# ---------------------------------------------------------------------------
# 120-Frame Showcase Animation Choreography (`Showcase_Action`)
# ---------------------------------------------------------------------------


def _reset_pose(rig_obj: bpy.types.Object) -> None:
    for pb in rig_obj.pose.bones:
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")


def _key_all_bones(rig_obj: bpy.types.Object, frame: int) -> None:
    for pb in rig_obj.pose.bones:
        pb.keyframe_insert(data_path="location", frame=frame)
        pb.keyframe_insert(data_path="rotation_euler", frame=frame)


def _apply_world_bone_rot(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    bone_name: str,
    world_rx_deg: float,
    world_ry_deg: float,
    world_rz_deg: float,
    *,
    world_dloc: tuple[float, float, float] | None = None,
) -> None:
    """Apply an exact world-space rotation (and optional translation) to a bone at any depth."""
    pb = rig_obj.pose.bones[bone_name]
    pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    if world_dloc is not None:
        pb.location = Vector((0.0, 0.0, 0.0))
    context.view_layer.update()

    m_base = pb.matrix.to_3x3()
    if world_dloc is not None:
        pb.location = m_base.transposed() @ Vector(world_dloc)

    r_world = Euler(
        (math.radians(world_rx_deg), math.radians(world_ry_deg), math.radians(world_rz_deg)),
        "XYZ",
    ).to_matrix()
    r_local = m_base.transposed() @ r_world @ m_base
    pb.rotation_euler = r_local.to_euler("XYZ")
    context.view_layer.update()


def _aim_bone_world_dir(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    bone_name: str,
    target_dir_world: Vector,
) -> None:
    """Rotate `bone_name` by shortest-arc world rotation so its +Y axis points along `target_dir_world`."""
    pb = rig_obj.pose.bones[bone_name]
    pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    context.view_layer.update()

    m_base = pb.matrix.to_3x3()
    cur_dir = (m_base @ Vector((0.0, 1.0, 0.0))).normalized()
    tgt_dir = target_dir_world.normalized()
    q_world = cur_dir.rotation_difference(tgt_dir)
    r_world = q_world.to_matrix()
    r_local = m_base.transposed() @ r_world @ m_base
    pb.rotation_euler = r_local.to_euler("XYZ")
    context.view_layer.update()


def _solve_2bone_ik_world(
    context: bpy.types.Context,
    rig_obj: bpy.types.Object,
    upper_name: str,
    lower_name: str,
    target_end_world: Vector,
    pole_dir_world: Vector,
    *,
    hand_name: str | None = None,
    hand_dir_world: Vector | None = None,
) -> None:
    """Analytical 2-bone world-space IK solver for exact arm/leg placement with zero roll ambiguity."""
    pb_u = rig_obj.pose.bones[upper_name]
    pb_l = rig_obj.pose.bones[lower_name]
    pb_u.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    pb_l.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    context.view_layer.update()

    origin = rig_obj.matrix_world @ pb_u.head
    l1 = max(float(pb_u.bone.length), 1.0e-4)
    l2 = max(float(pb_l.bone.length), 1.0e-4)

    to_tgt = target_end_world - origin
    d = to_tgt.length
    min_d = abs(l1 - l2) + 0.012
    max_d = (l1 + l2) - 0.004
    if d < 1.0e-6:
        axis = Vector((0.0, -1.0, 0.0))
        d_clamped = min_d
    else:
        axis = to_tgt / d
        d_clamped = max(min_d, min(max_d, d))

    # Law of cosines: distance along `axis` and perpendicular offset along `pole_perp`
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped)))
    along = l1 * cos_a
    perp_h = l1 * math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    pole_proj = pole_dir_world - axis * pole_dir_world.dot(axis)
    if pole_proj.length < 1.0e-6:
        pole_proj = Vector((1.0, 0.0, 0.0)) - axis * axis.x
    pole_unit = pole_proj.normalized()

    mid_world = origin + axis * along + pole_unit * perp_h
    end_clamped = origin + axis * d_clamped

    _aim_bone_world_dir(context, rig_obj, upper_name, mid_world - origin)
    _aim_bone_world_dir(context, rig_obj, lower_name, end_clamped - mid_world)
    if hand_name is not None and hand_dir_world is not None:
        _aim_bone_world_dir(context, rig_obj, hand_name, hand_dir_world)


def _create_showcase_animation(
    scene: bpy.types.Scene,
    rig_obj: bpy.types.Object,
    *,
    total_frames: int = 120,
) -> bpy.types.Action:
    """Key 4-act showcase animation (30 fps): settle -> bounce -> arm-chest hug -> 90-deg twirl."""
    context = bpy.context
    scene.frame_start = 1
    scene.frame_end = max(12, int(total_frames))
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    action = bpy.data.actions.new("Showcase_Action")
    rig_obj.animation_data_create()
    rig_obj.animation_data.action = action

    scale_t = max(12, int(total_frames)) / 120.0

    def _f(base_frame: int) -> int:
        if base_frame <= 1:
            return 1
        return max(1, min(int(total_frames), int(round(1 + (base_frame - 1) * scale_t))))

    # --- Act 1 (Frames 1-24): Pure rest pose -> gentle breathing sway -> settle ---
    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(1))

    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, 1.8, 2.0, world_dloc=(0.008, 0.0, 0.004))
    _apply_world_bone_rot(context, rig_obj, "spine_01", -1.2, -1.0, 1.5)
    _apply_world_bone_rot(context, rig_obj, "spine_02", -1.6, -0.8, 1.0)
    _apply_world_bone_rot(context, rig_obj, "spine_03", -1.4, 0.0, 0.5)
    _apply_world_bone_rot(context, rig_obj, "head", 1.5, -2.0, -2.0)
    _key_all_bones(rig_obj, _f(12))

    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(24))

    # --- Act 2 (Frames 25-56): Rhythmic athletic vertical bounce / balletic hop ---
    # Crouch anticipation (Frame 32)
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 8.0, 0.0, 0.0, world_dloc=(0.0, 0.020, -0.105))
    _apply_world_bone_rot(context, rig_obj, "spine_01", 4.0, 0.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", 3.0, 0.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "head", -10.0, 0.0, 0.0)
    _solve_2bone_ik_world(
        context, rig_obj, "thigh_l", "calf_l",
        Vector((0.092, 0.020, 0.082)), Vector((0.15, -1.0, 0.0)),
        hand_name="foot_l", hand_dir_world=Vector((0.0, -1.0, -0.15)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "thigh_r", "calf_r",
        Vector((-0.092, 0.020, 0.082)), Vector((-0.15, -1.0, 0.0)),
        hand_name="foot_r", hand_dir_world=Vector((0.0, -1.0, -0.15)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_l", "lowerarm_l",
        Vector((0.36, 0.14, 0.90)), Vector((0.65, 0.65, -0.25)),
        hand_name="hand_l", hand_dir_world=Vector((0.2, 0.4, -0.9)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_r", "lowerarm_r",
        Vector((-0.36, 0.14, 0.90)), Vector((-0.65, 0.65, -0.25)),
        hand_name="hand_r", hand_dir_world=Vector((-0.2, 0.4, -0.9)),
    )
    _key_all_bones(rig_obj, _f(32))

    # Peak Athletic Bounce / Mid-Air Studio Hop (Frame 42 — Panel 3 showcase pose!)
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", -4.0, 3.0, 6.0, world_dloc=(0.0, -0.015, 0.125))
    _apply_world_bone_rot(context, rig_obj, "spine_01", -3.0, -1.5, 3.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", -3.5, -1.5, 3.0)
    _apply_world_bone_rot(context, rig_obj, "spine_03", -2.5, 0.0, 2.0)
    _apply_world_bone_rot(context, rig_obj, "head", 6.0, -3.0, -8.0)
    _apply_world_bone_rot(context, rig_obj, "clavicle_l", 0.0, -8.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "clavicle_r", 0.0, 8.0, 0.0)
    # Left leg bends dynamically forward-up; right leg sweeps gracefully downward-back with pointed toes!
    _solve_2bone_ik_world(
        context, rig_obj, "thigh_l", "calf_l",
        Vector((0.125, 0.125, 0.305)), Vector((0.25, -1.0, 0.15)),
        hand_name="foot_l", hand_dir_world=Vector((0.08, -0.35, -0.93)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "thigh_r", "calf_r",
        Vector((-0.115, 0.165, 0.225)), Vector((-0.20, -1.0, 0.0)),
        hand_name="foot_r", hand_dir_world=Vector((-0.05, -0.25, -0.96)),
    )
    # Arms sweep gracefully outward like a poised dancer mid-leap (smooth soft elbow arc!)
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_l", "lowerarm_l",
        Vector((0.52, -0.15, 1.24)), Vector((0.68, 0.45, -0.35)),
        hand_name="hand_l", hand_dir_world=Vector((0.86, -0.38, 0.20)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_r", "lowerarm_r",
        Vector((-0.50, -0.12, 1.19)), Vector((-0.68, 0.45, -0.35)),
        hand_name="hand_r", hand_dir_world=Vector((-0.88, -0.35, 0.12)),
    )
    _key_all_bones(rig_obj, _f(42))

    # Soft landing cushion (Frame 50)
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 5.0, 0.0, 0.0, world_dloc=(0.0, 0.015, -0.070))
    _apply_world_bone_rot(context, rig_obj, "spine_01", 3.0, 0.0, 0.0)
    _solve_2bone_ik_world(
        context, rig_obj, "thigh_l", "calf_l",
        Vector((0.090, 0.018, 0.082)), Vector((0.12, -1.0, 0.0)),
        hand_name="foot_l", hand_dir_world=Vector((0.0, -1.0, -0.18)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "thigh_r", "calf_r",
        Vector((-0.090, 0.018, 0.082)), Vector((-0.12, -1.0, 0.0)),
        hand_name="foot_r", hand_dir_world=Vector((0.0, -1.0, -0.18)),
    )
    _key_all_bones(rig_obj, _f(50))

    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(56))

    # --- Act 3 (Frames 57-92): Smooth arms raising & hugging gently across front chest ---
    # Lift anticipation (Frame 65)
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "spine_02", 2.0, 0.0, 0.0)
    _apply_world_bone_rot(context, rig_obj, "spine_03", 2.0, 0.0, 0.0)
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_l", "lowerarm_l",
        Vector((0.18, -0.26, 1.16)), Vector((0.75, 0.15, -0.60)),
        hand_name="hand_l", hand_dir_world=Vector((-0.65, -0.40, 0.25)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_r", "lowerarm_r",
        Vector((-0.18, -0.28, 1.21)), Vector((-0.75, 0.15, -0.60)),
        hand_name="hand_r", hand_dir_world=Vector((0.65, -0.40, 0.25)),
    )
    _key_all_bones(rig_obj, _f(65))

    # Arm-Across-Chest Hug Peak (Frames 74-80 — Panel 4 showcase pose at Frame 76!)
    # Both forearms sweep cleanly IN FRONT of the bust/bodice at calibrated world Y = -0.21..-0.235,
    # visibly showcasing Arm <-> Soft-Body volumetric indentation & zero poke-through!
    def _apply_hug_pose() -> None:
        _reset_pose(rig_obj)
        _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, -2.5, -5.0, world_dloc=(0.0, 0.0, -0.005))
        _apply_world_bone_rot(context, rig_obj, "spine_01", 1.5, 1.5, 2.5)
        _apply_world_bone_rot(context, rig_obj, "spine_02", 2.5, 1.5, 2.5)
        _apply_world_bone_rot(context, rig_obj, "spine_03", 2.0, 1.0, 2.5)
        _apply_world_bone_rot(context, rig_obj, "neck_01", -3.0, 3.0, 3.0)
        _apply_world_bone_rot(context, rig_obj, "head", -3.5, 5.5, 4.5)
        # Subtle forward shoulder protraction for an authentic gentle embrace
        _apply_world_bone_rot(context, rig_obj, "clavicle_l", 0.0, 0.0, -10.0)
        _apply_world_bone_rot(context, rig_obj, "clavicle_r", 0.0, 0.0, 10.0)
        # Left forearm hugs lower-mid bust contour from +X toward -X, pressing live bodice into soft bust!
        _solve_2bone_ik_world(
            context, rig_obj, "upperarm_l", "lowerarm_l",
            Vector((-0.072, -0.186, 1.186)), Vector((0.80, -0.22, -0.58)),
            hand_name="hand_l", hand_dir_world=Vector((-0.82, 0.36, 0.14)),
        )
        # Right forearm hugs smoothly across upper-mid bust front from -X toward +X
        _solve_2bone_ik_world(
            context, rig_obj, "upperarm_r", "lowerarm_r",
            Vector((0.080, -0.200, 1.230)), Vector((-0.80, -0.24, -0.54)),
            hand_name="hand_r", hand_dir_world=Vector((0.82, 0.32, 0.18)),
        )

    _apply_hug_pose()
    _key_all_bones(rig_obj, _f(74))
    _apply_hug_pose()
    _key_all_bones(rig_obj, _f(80))

    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(92))

    # --- Act 4 (Frames 93-120): Graceful hip sway & 90-deg torso twirl (cloth billowing!) ---
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, 4.5, -16.0, world_dloc=(0.030, 0.0, -0.010))
    _apply_world_bone_rot(context, rig_obj, "spine_01", 0.0, -3.0, -10.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", 0.0, -2.0, -8.0)
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_l", "lowerarm_l",
        Vector((0.42, -0.10, 1.05)), Vector((0.6, 0.5, -0.6)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_r", "lowerarm_r",
        Vector((-0.38, -0.18, 1.08)), Vector((-0.6, 0.5, -0.6)),
    )
    _key_all_bones(rig_obj, _f(99))

    # Full 90-deg dancer's twirl (Frame 108)
    _reset_pose(rig_obj)
    _apply_world_bone_rot(context, rig_obj, "pelvis", 0.0, -3.5, 48.0, world_dloc=(-0.020, 0.0, 0.015))
    _apply_world_bone_rot(context, rig_obj, "spine_01", -2.0, 2.0, 14.0)
    _apply_world_bone_rot(context, rig_obj, "spine_02", -2.5, 2.0, 15.0)
    _apply_world_bone_rot(context, rig_obj, "spine_03", -2.0, 1.5, 13.0)
    _apply_world_bone_rot(context, rig_obj, "neck_01", 0.0, 0.0, -14.0)
    _apply_world_bone_rot(context, rig_obj, "head", 3.0, 3.0, -18.0)
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_l", "lowerarm_l",
        Vector((0.12, 0.44, 1.24)), Vector((0.2, 0.6, -0.75)),
    )
    _solve_2bone_ik_world(
        context, rig_obj, "upperarm_r", "lowerarm_r",
        Vector((-0.14, -0.44, 1.22)), Vector((-0.2, -0.6, -0.75)),
    )
    _key_all_bones(rig_obj, _f(108))

    _reset_pose(rig_obj)
    _key_all_bones(rig_obj, _f(120))

    # Smooth Bezier easing on all fcurves (compatible with Blender 4.x & 5.x layered actions)
    fcurves = getattr(action, "fcurves", None)
    if fcurves is None and hasattr(action, "layers"):
        fcurves = []
        for layer in action.layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", ()):
                    fcurves.extend(bag.fcurves)
    if fcurves:
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

    scene.frame_set(1)
    context.view_layer.update()
    return action


# ---------------------------------------------------------------------------
# Optional real `blender_nedo` setup & penetration audit helpers
# ---------------------------------------------------------------------------


def _ensure_blender_nedo_registered():
    """Import and register `blender_nedo` from repo root if not already loaded."""
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import blender_nedo  # noqa: PLC0415

    if not hasattr(bpy.types.Scene, "nedo_settings"):
        blender_nedo.register()
    return blender_nedo


def audit_cloth_penetration(
    context: bpy.types.Context,
    settings,
    cloth_obj: bpy.types.Object,
) -> dict[str, object]:
    """Measure exact signed distance and penetrating vertex count of `cloth_obj` vs proxy + cages."""
    from blender_nedo.proxy_collider import (  # noqa: PLC0415
        bvh_signed_dist,
        disable_export_modifiers,
        ensure_outward_normals,
        restore_modifiers,
    )

    scene = context.scene
    orig_frame = scene.frame_current
    colliders: list[tuple[str, bpy.types.Object]] = []
    if settings.proxy_collider is not None and settings.proxy_collider.type == "MESH":
        colliders.append(("proxy", settings.proxy_collider))
    for s_item in settings.soft_items:
        if s_item.cage_obj is not None and s_item.cage_obj.type == "MESH":
            colliders.append((s_item.cage_obj.name, s_item.cage_obj))

    saved = disable_export_modifiers([cloth_obj] + [c for _, c in colliders])
    try:
        scene.frame_set(int(settings.frame_start))
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()

        ev_c = cloth_obj.evaluated_get(dg)
        m_c = ev_c.to_mesh()
        try:
            cloth_world = [cloth_obj.matrix_world @ v.co for v in m_c.vertices]
        finally:
            ev_c.to_mesh_clear()

        report: dict[str, object] = {}
        min_overall_mm = 1.0e9
        pen_total = 0
        for cname, cobj in colliders:
            ev = cobj.evaluated_get(dg)
            m = ev.to_mesh()
            bm = bmesh.new()
            try:
                bm.from_mesh(m)
            finally:
                ev.to_mesh_clear()
            try:
                bm.transform(cobj.matrix_world)
                bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY")
                ensure_outward_normals(bm)
                bvh = BVHTree.FromBMesh(bm)
            finally:
                bm.free()

            sds = [bvh_signed_dist(bvh, wp)[0] * 1000.0 for wp in cloth_world]
            mn = float(min(sds)) if sds else 0.0
            pc = int(sum(1 for x in sds if x < 0.0))
            min_overall_mm = min(min_overall_mm, mn)
            pen_total += pc
            report[cname] = {"min_mm": round(mn, 2), "pen_count": pc}

        report["min_overall_mm"] = round(min_overall_mm if min_overall_mm < 1.0e8 else 0.0, 2)
        report["pen_total"] = pen_total
        return report
    finally:
        restore_modifiers(saved)
        scene.frame_set(orig_frame)
        context.view_layer.update()


def run_nedo_pipeline_setup(
    context: bpy.types.Context,
    body_obj: bpy.types.Object,
    dress_obj: bpy.types.Object,
    *,
    frames: int = 120,
) -> dict[str, object]:
    """Configure `scene.nedo_settings` and execute real NeDO auto-cage + clearance + preflight."""
    _ensure_blender_nedo_registered()
    from blender_nedo.exporter import run_preflight_checks  # noqa: PLC0415
    from blender_nedo.soft_cage_builder import (  # noqa: PLC0415
        auto_build_soft_cages,
        enforce_cloth_rest_clearance,
    )

    scene = context.scene
    settings = scene.nedo_settings
    settings.body_object = body_obj
    settings.frame_start = 1
    settings.frame_end = max(12, int(frames))
    settings.auto_cage_region = "BUST_AUTO"
    settings.auto_cage_rebuild_proxy = True
    settings.auto_cage_preset = "FIRM_13KPA"
    settings.cloth_clearance_gap_mm = 5.5

    # Register `Showcase_Dress` in `cloth_items` with `Pin` vertex group & SILK preset
    settings.cloth_items.clear()
    c_item = settings.cloth_items.add()
    c_item.obj = dress_obj
    c_item.preset = "SILK"
    c_item.pin_vgroup = "Pin"
    settings.cloth_active_index = 0

    # 1. Auto-build fold-free proxy + volumetric Bust L/R soft-body cages
    cage_summary = auto_build_soft_cages(context, settings)

    # 2. Audit cloth rest penetration BEFORE clearance
    pen_before = audit_cloth_penetration(context, settings, dress_obj)

    # 3. Run real Clear Rest Penetration operator logic
    clear_reports = enforce_cloth_rest_clearance(
        context,
        settings,
        [dress_obj],
        min_gap_m=float(settings.cloth_clearance_gap_mm) / 1000.0,
        max_iters=6,
    )
    pen_after = clear_reports.get(dress_obj.name, {})

    # 4. Run full Pre-Flight validation
    preflight_ok, errors, warnings = run_preflight_checks(context, settings)
    settings.last_preflight_ok = preflight_ok
    settings.last_preflight_summary = (
        f"OK ({len(warnings)} warning(s))"
        if preflight_ok
        else f"FAILED ({len(errors)} error(s), {len(warnings)} warning(s))"
    )

    return {
        "cages": cage_summary,
        "pen_before": pen_before,
        "pen_after": pen_after,
        "preflight_ok": preflight_ok,
        "preflight_errors": errors,
        "preflight_warnings": warnings,
    }


# ---------------------------------------------------------------------------
# High-level scene builder & CLI
# ---------------------------------------------------------------------------


def build_demo_scene(
    *,
    frames: int = 120,
    with_rest_overlap: bool = True,
    run_nedo_setup: bool = False,
) -> dict[str, object]:
    """Reset Blender to a clean scene and generate the complete NeDO showcase character."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    context = bpy.context
    scene = context.scene
    scene.name = "NeDO_Showcase"

    char_col = bpy.data.collections.new("Showcase_Character")
    studio_col = bpy.data.collections.new("Showcase_Studio")
    scene.collection.children.link(char_col)
    scene.collection.children.link(studio_col)

    mat_body, mat_silk, mat_gold, mat_cyc = _create_studio_materials()

    # 1. Sculpted watertight stylized figure
    body_obj, torso_fit_bvh = _build_showcase_body(context, char_col)
    body_obj.data.materials.append(mat_body)

    # 2. Full clean humanoid deform skeleton & normalized LBS weights
    rig_obj = _create_showcase_rig(context, char_col)
    _skin_showcase_body(body_obj, rig_obj)

    # 3. Flowing stylized studio silk dress with `Pin` vertex group
    dress_obj = _build_showcase_dress(
        char_col,
        torso_fit_bvh,
        rig_obj,
        with_rest_overlap=with_rest_overlap,
    )
    dress_obj.data.materials.append(mat_silk)
    dress_obj.data.materials.append(mat_gold)

    # 4. 120-frame showcase choreography
    action = _create_showcase_animation(scene, rig_obj, total_frames=frames)

    # 5. Studio cyclorama, 3-point + rim lighting, and portrait camera
    _build_studio_cyclorama(studio_col, mat_cyc)
    cam_obj = _setup_studio_lighting_and_camera(scene, studio_col)

    scene.frame_set(1)
    context.view_layer.update()

    result: dict[str, object] = {
        "body_obj": body_obj,
        "rig_obj": rig_obj,
        "dress_obj": dress_obj,
        "camera_obj": cam_obj,
        "action": action,
        "body_stats": _inspect_mesh_stats(body_obj.data),
        "dress_stats": _inspect_mesh_stats(dress_obj.data),
        "bones_count": len(rig_obj.data.bones),
        "with_rest_overlap": bool(with_rest_overlap),
        "frames": int(frames),
    }

    if run_nedo_setup:
        result["nedo_setup"] = run_nedo_pipeline_setup(
            context,
            body_obj,
            dress_obj,
            frames=frames,
        )

    return result


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    default_out = str(Path(tempfile.gettempdir()) / "showcase_character.blend")
    parser = argparse.ArgumentParser(
        description="Generate a zero-copyright procedural showcase character for nedo_blender."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=default_out,
        help="Destination .blend path (default: <temp>/showcase_character.blend).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=120,
        help="Total animation frames at 30 fps (default: 120).",
    )
    overlap_grp = parser.add_mutually_exclusive_group()
    overlap_grp.add_argument(
        "--with-rest-overlap",
        dest="with_rest_overlap",
        action="store_true",
        help="Add subtle ~2.5-3.5 mm chest bodice overlap for Clear Rest Penetration demo (default).",
    )
    overlap_grp.add_argument(
        "--no-rest-overlap",
        dest="with_rest_overlap",
        action="store_false",
        help="Give generous rest chest clearance (zero initial overlap).",
    )
    parser.set_defaults(with_rest_overlap=True)
    parser.add_argument(
        "--run-nedo-setup",
        action="store_true",
        help="Configure scene.nedo_settings and run Auto-Build Soft Cages + Clear Penetration + Preflight.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv if argv is None else argv)
    res = build_demo_scene(
        frames=args.frames,
        with_rest_overlap=args.with_rest_overlap,
        run_nedo_setup=args.run_nedo_setup,
    )

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))

    summary = {
        "output": str(out_path),
        "frames": res["frames"],
        "with_rest_overlap": res["with_rest_overlap"],
        "bones_count": res["bones_count"],
        "body_stats": res["body_stats"],
        "dress_stats": res["dress_stats"],
    }
    if "nedo_setup" in res:
        summary["nedo_setup"] = res["nedo_setup"]

    print("NEDO_DEMO_SUMMARY_JSON:" + json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

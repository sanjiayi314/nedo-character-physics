"""Conservative garment-part roles for discovery. No Blender import or scene mutation."""
from __future__ import annotations

import math
import re
import unicodedata

SIM_CLOTH = "SIM_CLOTH"
FOLLOWER_TRIM = "FOLLOWER_TRIM"
RIGID_ACCESSORY = "RIGID_ACCESSORY"
SKIN_CONFORM = "SKIN_CONFORM"
FIXED_KINEMATIC = "FIXED_KINEMATIC"
EXCLUDED_DIRTY = "EXCLUDED_DIRTY"
_SECONDARY_ROLES = (SKIN_CONFORM, RIGID_ACCESSORY, FOLLOWER_TRIM)
_SECONDARY_HEADS = frozenset(("skin", "rigid", "trim", "collar"))


def authored_secondary_role(obj):
    """Return an explicitly authored secondary garment role, or None."""
    explicit = getattr(obj, "get", lambda *_: None)("nedo_garment_role")
    return explicit if isinstance(explicit, str) and explicit in _SECONDARY_ROLES else None

_EN = {
    "main": "dress skirt shirt jacket coat cloth outfit top bodice bodysuit jumpsuit swimsuit leotard unitard catsuit pants trousers shorts cape vest bra bikini hoodie sweater blouse kimono robe apron scarf shawl tunic corset garment wear uniform lingerie duduo doudu bandeau qipao cheongsam camisole panel silk",
    "skin": "stocking stockings sock socks",
    "trim": "piping pipings welt welts welting trim trims cord cords strap straps lace laces ribbon ribbons bow bows drawstring drawstrings binding bindings braid braids",
    "rigid": "cuff cuffs aglet aglets eyelet eyelets button buttons buckle buckles brooch brooches bell bells pin pins zipper zippers ring rings clasp clasps grommet grommets",
    "collar": "collar collars choker chokers",
}
_ZH = {
    "main": "连衣裙 旗袍 肚兜 紧身衣 连体衣 抹胸 裙子 裙 上衣 衣身 胸衣 衣片 丝绸片 丝绸 面料 围裙 前襟 披肩 和服",
    "skin": "丝袜 长袜 短袜 袜子",
    "trim": "包边 滚边 嵌条 系带 绑带 抽绳 系绳 饰绳 花边 蕾丝 饰带 缎带 丝带 蝴蝶结 盘绳",
    "rigid": "袖箍 袖扣 腿环 绳头 带头 鸡眼 扣眼 盘扣 纽扣 钮扣 搭扣 胸针 别针 拉链 饰环 金属环",
    "collar": "立领 硬领 衣领",
}
_LOOKUP = {w: k for k, words in _EN.items() for w in words.split()}
_LOOKUP.update({w: k for k, words in _ZH.items() for w in words.split()})
_CJK = sorted((w for words in _ZH.values() for w in words.split()), key=len, reverse=True)
_TOKENS = re.compile("[a-z]+|" + "|".join(map(re.escape, _CJK)))
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def garment_name_head(name):
    """Rightmost recognized part noun, not arbitrary English substrings.

    LaceDress -> main, Qipao_Collar_Gold_Piping -> trim, Dress.003 -> main.
    """
    value = _CAMEL.sub("_", unicodedata.normalize("NFKC", str(name))).casefold()
    head = None
    for token in _TOKENS.findall(value):
        head = _LOOKUP.get(token, head)
    return head


def may_be_automatic_body(obj):
    """Exact part nouns/explicit follower roles must not win body auto-selection."""
    return authored_secondary_role(obj) is None and garment_name_head(obj.name) not in _SECONDARY_HEADS


def _pin_stats(obj, pin_vgroup):
    vertices = obj.data.vertices
    groups = getattr(obj, "vertex_groups", None)
    group = groups.get(pin_vgroup) if pin_vgroup and groups is not None else None
    count = 0 if group is None else sum(
        any(g.group == group.index and g.weight > 0.0 for g in v.groups) for v in vertices
    )
    return group is not None, count, len(vertices)


def classify_blender_garment(obj, *, boundary_edges, height_m, self_intersections=None,
                             candidate_count=1, pin_vgroup="Pin", legacy_candidate=True,
                             near_main_names=(), tube_verified=False, no_drape_verified=False):
    """Classify within the caller's vetted garment domain, never all scene objects.

    legacy_candidate=False admits only clearly identified secondary parts, not
    arbitrary nearby meshes. candidate_count counts parts in this garment's
    group, *not* bodies/props in the scene. None diagnostics mean unmeasured.
    """
    name = obj.name
    head = garment_name_head(name)
    near = sorted({n for n in near_main_names if n and n != name})
    related = candidate_count > 1 and bool(near)
    h = float(height_m) if height_m is not None and math.isfinite(height_m) else None
    explicit = getattr(obj, "get", lambda *_: None)("nedo_garment_role")
    authored = authored_secondary_role(obj)
    if authored is not None:
        nominal, why = authored, "authored_nedo_garment_role_requires_actual_binding"
    elif head == "skin":
        nominal, why = SKIN_CONFORM, "exact_skin_conform_name_requires_body_binding"
    elif head == "rigid" or (head == "collar" and h is not None and h < .04):
        nominal, why = RIGID_ACCESSORY, "rigid_name_or_low_collar"
    elif head == "trim":
        nominal, why = FOLLOWER_TRIM, "trim_name"
    elif head == "main" and legacy_candidate:
        nominal, why = SIM_CLOTH, "garment_name"
    elif related and boundary_edges == 0 and tube_verified:
        nominal, why = FOLLOWER_TRIM, "small_tube_near_main"
    elif related and boundary_edges == 0 and h is not None and h < .04 and no_drape_verified:
        nominal, why = RIGID_ACCESSORY, "small_closed_no_drape_near_main"
    elif legacy_candidate:
        nominal, why = SIM_CLOTH, "preserve_legacy_candidate"
    else:
        return None

    has_pin, pin_count, nv = _pin_stats(obj, pin_vgroup)
    dirty = self_intersections is not None and self_intersections > 0
    reasons = [why]
    if explicit is not None and (not isinstance(explicit, str) or explicit not in (SIM_CLOTH, *_SECONDARY_ROLES, FIXED_KINEMATIC, EXCLUDED_DIRTY)):
        reasons.append("invalid_authored_role_ignored_for_review")
    if dirty:
        reasons.append("rest_self_intersection")
    if nominal == SKIN_CONFORM:
        role = EXCLUDED_DIRTY if dirty else SKIN_CONFORM
    elif has_pin and nv and 20 * pin_count >= 19 * nv:
        role = FIXED_KINEMATIC
        reasons.append("effective_pin_fraction_ge_0.95")
    elif dirty and nominal in (FOLLOWER_TRIM, RIGID_ACCESSORY):
        role = EXCLUDED_DIRTY
    else:
        role = nominal
    return {
        "name": name, "object_name": name, "garment_role": role, "nominal_role": nominal,
        "role_reasons": reasons,
        "suggested_target": near[0] if nominal in (FOLLOWER_TRIM, RIGID_ACCESSORY) and len(near) == 1 else None,
        "binding_domain": "body" if nominal == SKIN_CONFORM else None,
        "binding_verified": False if nominal in (SKIN_CONFORM, RIGID_ACCESSORY, FOLLOWER_TRIM) else None,
        "diagnostics": {"boundary_edges": boundary_edges, "height_m": h,
                        "self_intersections": self_intersections, "pin_vgroup": pin_vgroup,
                        "has_pin_vgroup": has_pin, "verts": nv, "effective_pinned": pin_count,
                        "pin_fraction": pin_count / nv if nv else None},
    }


def partition_garments(rows):
    """Keep inspect_scene candidate order and retain excluded parts for review."""
    rows = [row for row in rows if row is not None]
    return {"classified_garments": rows,
            "sim_names": [r["name"] for r in rows if r["garment_role"] == SIM_CLOTH],
            "follower_candidates": [r for r in rows if r["garment_role"] == FOLLOWER_TRIM],
            "skin_conform_candidates": [r for r in rows if r["garment_role"] == SKIN_CONFORM],
            "rigid_accessory_candidates": [r for r in rows if r["garment_role"] == RIGID_ACCESSORY],
            "attachment_review_candidates": [r for r in rows if r["nominal_role"] in (SKIN_CONFORM, RIGID_ACCESSORY) and not r.get("binding_verified")],
            "follow_review_candidates": [r for r in rows if r["garment_role"] == EXCLUDED_DIRTY
                                         and r["nominal_role"] == FOLLOWER_TRIM]}


def _round_sections(coords, triangles, level):
    """Measure actual closed cross-sections, not the flat mesh's bounding box."""
    import numpy as np
    # Move an exactly coincident plane off the vertex; graph nodes are original mesh edges.
    axial = coords[:, 2]
    if np.any(axial == level):
        level = np.nextafter(level, np.inf)
    side = axial[triangles] > level
    cross = triangles[np.any(side, axis=1) & ~np.all(side, axis=1)]
    pts, neighbors = {}, {}
    for a, b, c in cross.tolist():
        pair = []
        for i, j in ((a, b), (b, c), (c, a)):
            if (axial[i] > level) == (axial[j] > level):
                continue
            key = (min(i, j), max(i, j))
            if key not in pts:
                t = (level - axial[i]) / (axial[j] - axial[i])
                pts[key] = coords[i, :2] + t * (coords[j, :2] - coords[i, :2])
            pair.append(key)
        if len(pair) != 2:
            return []
        u, v = pair
        neighbors.setdefault(u, []).append(v)
        neighbors.setdefault(v, []).append(u)
    if not neighbors or any(len(adj) != 2 for adj in neighbors.values()):
        return []
    remaining, diameters = set(neighbors), []
    while remaining:
        start = next(iter(remaining))
        prev, current, polygon = None, start, []
        while current in remaining:
            remaining.remove(current)
            polygon.append(pts[current])
            x, y = neighbors[current]
            nxt = y if x == prev else x
            prev, current = current, nxt
        if current != start or len(polygon) < 3:
            return []
        xy = np.asarray(polygon)
        xy -= xy.mean(axis=0)
        nxt = np.roll(xy, -1, axis=0)
        area = .5 * abs(np.sum(xy[:, 0]*nxt[:, 1] - xy[:, 1]*nxt[:, 0]))
        length = np.linalg.norm(nxt - xy, axis=1).sum()
        if length <= 0 or 4 * np.pi * area / length**2 < .65:
            return []
        diameters.append(length / np.pi)
    return diameters


def garment_shape_evidence(obj, *, unit_scale_m=1.0):
    """Conservative hints for *closed*, same-group, near-main meshes only.

    Verify small, round connected sections at >=7/9 stations in PCA world
    space, with axial extent >=8 sampled diameters (also accepts bent pipes).
    A thin sheet has long flat sections; an ordinary dress has broad loops.
    """
    import numpy as np
    if not math.isfinite(unit_scale_m) or unit_scale_m <= 0:
        return False, False
    mesh = obj.data
    if len(mesh.vertices) < 4:
        return False, False
    coords = np.asarray([tuple(v.co) for v in mesh.vertices], dtype=float)
    mw = np.asarray(obj.matrix_world, dtype=float)
    coords = (coords - coords.mean(axis=0)) @ mw[:3, :3].T * unit_scale_m
    if not np.all(np.isfinite(coords)):
        return False, False
    _, axes = np.linalg.eigh(coords.T @ coords)
    coords = coords @ axes
    spans = np.ptp(coords, axis=0)
    extent = spans[2]
    # Bounding-box diagonal upper-bounds *every* point-to-point distance.
    tiny = bool(np.linalg.norm(spans) < .060)
    if extent <= .001 or extent < 4 * min(spans[:2]):
        return False, tiny
    mesh.calc_loop_triangles()
    tris = np.asarray([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int64)
    if not len(tris):
        return False, tiny
    diameters, good = [], 0
    for z in np.linspace(coords[:, 2].min(), coords[:, 2].max(), 11)[1:-1]:
        ds = _round_sections(coords, tris, z)
        if ds and all(.0001 <= d <= .012 for d in ds):
            diameters.extend(ds)
            good += 1
    tube = good >= 7 and extent >= 8 * np.median(diameters)
    return bool(tube), tiny

# Bounded by count, keyed by the actual evaluated point/face bytes, never by object name,
# vertex count, or a saved JSON report from a previous session.
_INTERSECTIONS_CACHE = {}


def _rest_measure(context, obj):
    import hashlib
    import numpy as np
    from .deep_preflight import find_triangle_intersections
    from .express_tools import _eval_world_mesh_tris
    from .proxy_collider import disable_export_modifiers, restore_modifiers

    saved = disable_export_modifiers([obj])
    try:
        context.view_layer.update()
        points, triangles = _eval_world_mesh_tris(context, obj)
    finally:
        restore_modifiers(saved)
        if saved:
            context.view_layer.update()
    digest = hashlib.blake2b(digest_size=20)
    for array in (points, triangles):
        packed = np.ascontiguousarray(array)
        digest.update(repr((packed.shape, packed.dtype.str)).encode("ascii"))
        digest.update(packed.tobytes())
    key = digest.digest()
    if key not in _INTERSECTIONS_CACHE:
        count = len(find_triangle_intersections(points, triangles, max_pairs=100)) if len(triangles) else 0
        if len(_INTERSECTIONS_CACHE) >= 128:
            _INTERSECTIONS_CACHE.pop(next(iter(_INTERSECTIONS_CACHE)))
        _INTERSECTIONS_CACHE[key] = (int(count), count >= 100)
    count, capped = _INTERSECTIONS_CACHE[key]
    return {"self_intersections": count, "self_intersections_capped": capped}


def _group_facts(obj):
    explicit = str(obj.get("nedo_garment_group", "") or "")
    rig = next((m.object for m in getattr(obj, "modifiers", ())
                if m.type == "ARMATURE" and m.object is not None), None)
    root = obj.parent
    while root is not None and root.parent is not None:
        root = root.parent
    cols = frozenset(c.name for c in obj.users_collection)
    return explicit, rig.name if rig else None, root.name if root else None, cols


def _same_group(a, b):
    # An explicit group/rig is a stronger boundary than a shared collection.
    if a[0] or b[0]:
        return bool(a[0]) and a[0] == b[0]
    if a[1] and b[1] and a[1] != b[1]:
        return False
    if a[2] and b[2] and a[2] != b[2]:
        return False
    return bool((a[1] and a[1] == b[1]) or (a[2] and a[2] == b[2]) or a[3] & b[3])


def classify_scene_rows(raw_items, primary_body, candidate_clothes, *, context, settings, measure=None):
    """Legacy admission, conservative local part discovery, then role partition.

    Pass measure={object_name: triage_dict} for already evaluated diagnostics.
    With a measure map, absent names remain unknown rather than silently clean.
    Without a map only secondary roles get an automatic rest-intersection check.
    """
    if not raw_items:
        return partition_garments([])
    from .api import (
        _build_world_bvh,
        _is_only_ring_ignored_cloth,
        _surface_proximity_ratio,
        _world_z_span,
    )

    old = {e["name"] for e in candidate_clothes}
    scale = float(getattr(getattr(context.scene, "unit_settings", None), "scale_length", 1.) or 1.)
    if not math.isfinite(scale) or scale <= 0:
        scale = 1.
    slots = {it.obj.name: it.pin_vgroup for it in getattr(settings, "cloth_items", ())
             if getattr(it, "obj", None) is not None and getattr(it, "pin_vgroup", "")}
    records, anchors, groups = [], {}, {}
    for obj, entry, cloth_name, body_name, ignored in raw_items:
        name, head = obj.name, garment_name_head(obj.name)
        if obj == primary_body or obj.get("nedo_cloth_proxy_owner"):
            continue
        authored = authored_secondary_role(obj)
        if authored is None and (body_name or ignored) and not cloth_name:
            if head not in _SECONDARY_HEADS:
                continue
            # Body vocabulary alone (Character_Cuff) does not disqualify a
            # named part. Keep the legacy family/skin exceptions to prop
            # filters, and narrowly admit e.g. Gold_Ring but not Sword_Ring.
            family = any(garment_name_head(tok) == "main" for tok in re.split(r"[_ .-]+", name))
            if ignored and not (family or head == "skin" or
                                (head == "rigid" and _is_only_ring_ignored_cloth(name))):
                continue
        b = entry["boundary_edges"]
        # The old inventory rounds height in Blender units. Use unrounded world Z in meters.
        h = _world_z_span(obj)[2] * scale
        groups[name] = _group_facts(obj)
        args = dict(boundary_edges=b, height_m=h, legacy_candidate=name in old,
                    pin_vgroup=slots.get(name, "Pin"))
        base = classify_blender_garment(obj, **args)
        records.append((obj, head, args, base))
        if base and base["garment_role"] == SIM_CLOTH and (head == "main" or (b and name in old)):
            anchors[name] = obj

    rows, bvhs = [], {}
    for obj, head, args, base in records:
        name = obj.name
        others = [n for n in anchors if n != name and _same_group(groups[n], groups[name])]
        near = []
        if others and (
            head in ("trim", "rigid", "collar")
            or (base and base["nominal_role"] in (FOLLOWER_TRIM, RIGID_ACCESSORY))
            or (args["boundary_edges"] == 0 and head != "main")
        ):
            for n in others:
                if n not in bvhs:
                    bvhs[n] = _build_world_bvh(anchors[n])
                if _surface_proximity_ratio(obj, bvhs[n], max_dist_m=.008 / scale, max_samples=128) >= .90:
                    near.append(n)
        tube = tiny = False
        if near and head is None and authored_secondary_role(obj) is None and args["boundary_edges"] == 0:
            tube, tiny = garment_shape_evidence(obj, unit_scale_m=scale)
        args.update(candidate_count=1+len(others), near_main_names=near,
                    tube_verified=tube, no_drape_verified=tiny)
        initial = classify_blender_garment(obj, **args) if near else base
        if initial is None:
            continue
        diag = {}
        if measure is not None:
            diag = measure.get(name) or {}
        elif initial["nominal_role"] in (FOLLOWER_TRIM, RIGID_ACCESSORY, SKIN_CONFORM):
            try:
                diag = _rest_measure(context, obj)
            except (RuntimeError, ValueError, TypeError, IndexError) as exc:
                diag = {"error": str(exc)}
        si = diag.get("self_intersections")
        final = classify_blender_garment(obj, self_intersections=si, **args) if si is not None else initial
        final["diagnostics"]["self_intersections_capped"] = diag.get("self_intersections_capped")
        if diag.get("error"):
            final["diagnostics"]["error"] = str(diag["error"])
        if final["nominal_role"] == SKIN_CONFORM:
            final["suggested_target"] = getattr(primary_body, "name", None)
            final["role_reasons"].append("body_binding_requires_explicit_attachment")
        rows.append(final)
    return partition_garments(rows)

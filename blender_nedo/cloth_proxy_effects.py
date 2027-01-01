# SPDX-License-Identifier: Apache-2.0
"""Topology-preserving visual effects downstream of a completed cloth simulation."""
from __future__ import annotations

from pathlib import Path
import uuid

import numpy as np


def _pin_frame(context, high, owner):
    """Pick a well-spaced material triangle on an opt-in, pinned sheet."""
    if not high.add_rest_position_attribute or not any(
        m.type == 'CORRECTIVE_SMOOTH' and m.show_viewport
        and m.name.startswith('NeDO_Local_Smooth_' + owner[:8]) for m in high.modifiers
    ):
        return None
    drivers = [m.target for m in high.modifiers if m.type == 'SURFACE_DEFORM' and m.is_bound]
    slots = [s for s in context.scene.nedo_settings.cloth_items if s.obj in drivers]
    if len(slots) != 1 or not slots[0].pin_vgroup:
        return None
    group = high.vertex_groups.get(slots[0].pin_vgroup)
    if group is None:
        return None
    ids = np.array([v.index for v in high.data.vertices
                    if any(g.group == group.index and g.weight >= .999 for g in v.groups)])
    if len(ids) < 3:
        return None
    x = np.array([high.data.vertices[int(i)].co[:] for i in ids])
    a = np.linalg.norm(x - x.mean(0), axis=1).argmax()
    b = np.linalg.norm(x - x[a], axis=1).argmax()
    span = np.linalg.norm(x[b] - x[a])
    if span <= 1.e-10:
        return None
    u = (x[b] - x[a]) / span
    area = np.cross(u, x - x[a])
    c = np.linalg.norm(area, axis=1).argmax()
    if np.linalg.norm(area[c]) < .2 * span:
        return None
    w = area[c] / np.linalg.norm(area[c])
    return group.name, ids[[a, b, c]], x[[a, b, c]], (u, np.cross(w, u), w)


def attach_guard(context, high, body, *, group_name, clearance_mm, owner):
    """Restrict push-out to a named patch and bounded, outward-normal neighborhood."""
    import bpy
    from .importer import _move_modifier_to_index
    if not group_name or high.vertex_groups.get(group_name) is None:
        raise ValueError("A local chest/neck vertex group is required for poke-through protection.")
    if body is None or body == high or body.type != "MESH" or not len(body.data.polygons):
        raise ValueError("A separate, outward-facing body surface is required.")
    axes = np.asarray(high.matrix_world, dtype=float)[:3, :3]
    gram = axes.T @ axes
    scale = float(np.sqrt(gram[0, 0]))
    if scale <= 0 or np.linalg.det(axes) <= 0 or not np.allclose(gram, np.eye(3)*scale**2, rtol=1e-6, atol=1e-10):
        raise ValueError("Local protection requires a positive uniform clothing object scale.")
    unit = float(context.scene.unit_settings.scale_length)
    if not np.isfinite(clearance_mm) or not 0 < clearance_mm <= 5 or unit <= 0:
        raise ValueError("Expected clearance in (0,5] mm and a valid scene scale.")
    # A 1.5 mm guard only considers points within 4.5 mm, never a distant hem.
    clearance = float(clearance_mm) / (1000.0 * scale * unit)
    g = bpy.data.node_groups.new("NeDO Local Outside Guard", "GeometryNodeTree")
    mod = None
    try:
        g["nedo_proxy_owner"] = str(owner)
        for direction in ("INPUT", "OUTPUT"):
            g.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
        node, link = g.nodes.new, g.links.new
        ni, no = node("NodeGroupInput"), node("NodeGroupOutput")
        target = node("GeometryNodeObjectInfo")
        target.transform_space = "RELATIVE"
        target.inputs["Object"].default_value = body
        pos = node("GeometryNodeInputPosition").outputs["Position"]
        normal = node("GeometryNodeInputNormal").outputs["Normal"]
        near, sample = node("GeometryNodeProximity"), node("GeometryNodeSampleNearestSurface")
        near.target_element = "FACES"; sample.data_type = "FLOAT_VECTOR"
        link(target.outputs["Geometry"], near.inputs["Geometry"]); link(pos, near.inputs["Sample Position"])
        link(target.outputs["Geometry"], sample.inputs["Mesh"]); link(pos, sample.inputs["Sample Position"])
        link(normal, sample.inputs["Value"])
        attr = node("GeometryNodeInputNamedAttribute")
        attr.data_type = "FLOAT"; attr.inputs["Name"].default_value = group_name
        def join(value, socket):
            if isinstance(value, (float, int)):
                socket.default_value = value
            elif isinstance(value, np.ndarray):
                socket.default_value = tuple(value)
            else:
                link(value, socket)
        def vec(op, a, b=None):
            n = node("ShaderNodeVectorMath"); n.operation = op; join(a,n.inputs[0])
            if b is not None: join(b,n.inputs["Scale"] if op == "SCALE" else n.inputs[1])
            return n.outputs["Value" if op == "DOT_PRODUCT" else "Vector"]
        def scalar(op, a, b):
            n = node("ShaderNodeMath"); n.operation = op
            join(a,n.inputs[0]); join(b,n.inputs[1]); return n.outputs[0]
        def ramp(value, lo, hi):
            n = node("ShaderNodeMapRange")
            n.interpolation_type = "SMOOTHSTEP"
            link(value, n.inputs["Value"])
            n.inputs["From Min"].default_value = lo
            n.inputs["From Max"].default_value = hi
            return n.outputs["Result"]

        geometry = ni.outputs["Geometry"]
        frame = _pin_frame(context, high, owner)
        if frame is not None:
            # Rest Position + local smoothing opts into a co-rotating strain
            # relief around stiff supports. A rigid frame preserves the width
            # of narrow straps where smoothing positions alone flattens them.
            name, ids, x, basis = frame
            rest = node("GeometryNodeInputNamedAttribute")
            rest.data_type = 'FLOAT_VECTOR'
            rest.inputs["Name"].default_value = "rest_position"
            pins = node("GeometryNodeInputNamedAttribute")
            pins.data_type = 'FLOAT'
            pins.inputs["Name"].default_value = name
            current = []
            for idx in ids:
                sample_at = node("GeometryNodeFieldAtIndex")
                sample_at.data_type = 'FLOAT_VECTOR'
                sample_at.domain = 'POINT'
                sample_at.inputs["Index"].default_value = int(idx)
                link(pos, sample_at.inputs["Value"])
                current.append(sample_at.outputs["Value"])
            origin, second, third = current
            u = vec("NORMALIZE", vec("SUBTRACT", second, origin))
            w = vec("NORMALIZE", vec("CROSS_PRODUCT", u, vec("SUBTRACT", third, origin)))
            offset = vec("SUBTRACT", rest.outputs["Attribute"], x[0])
            target_pos = origin
            for src, dst in zip(basis, (u, vec("CROSS_PRODUCT", w, u), w)):
                target_pos = vec("ADD", target_pos, vec("SCALE", dst, vec("DOT_PRODUCT", offset, src)))
            # Fade out if the supports articulate independently or go slack.
            valid_frame = rest.outputs["Exists"]
            for i, j in ((0, 1), (1, 2), (2, 0)):
                d = vec("SUBTRACT", current[j], current[i])
                ratio2 = scalar("DIVIDE", vec("DOT_PRODUCT", d, d), float(np.sum((x[j] - x[i])**2)))
                error = scalar("ABSOLUTE", scalar("SUBTRACT", ratio2, 1.), 0.)
                valid_frame = scalar("MULTIPLY", valid_frame, ramp(error, .14, .035))
            # Mesh distance cannot jump a slit or transfer to another layer.
            path = node("GeometryNodeInputShortestEdgePaths")
            link(scalar("GREATER_THAN", pins.outputs["Attribute"], .99899), path.inputs["End Vertex"])
            ev = node("GeometryNodeInputMeshEdgeVertices")
            edge = vec("SUBTRACT", ev.outputs["Position 1"], ev.outputs["Position 2"])
            link(scalar("SQRT", vec("DOT_PRODUCT", edge, edge), 0.), path.inputs["Edge Cost"])
            radius = min(.095 / (unit * scale), .5 * float(np.linalg.norm(x[1] - x[0])))
            influence = ramp(path.outputs["Total Cost"], radius, .08 * radius)
            free = ramp(near.outputs["Distance"], clearance, 6 * clearance)
            blur = node("GeometryNodeBlurAttribute")
            blur.data_type = 'FLOAT'
            blur.inputs["Iterations"].default_value = 6
            link(scalar("MULTIPLY", influence, free), blur.inputs["Value"])
            strength = scalar("MULTIPLY", valid_frame, blur.outputs["Value"])
            strength = scalar("MULTIPLY", strength, attr.outputs["Attribute"])
            support = node("GeometryNodeSetPosition")
            link(geometry, support.inputs["Geometry"])
            link(vec("SCALE", vec("SUBTRACT", target_pos, pos), strength), support.inputs["Offset"])
            geometry = support.outputs["Geometry"]

        n = vec("NORMALIZE", sample.outputs["Value"])
        d = vec("DOT_PRODUCT", vec("SUBTRACT",pos,near.outputs["Position"]), n)
        valid = scalar("MULTIPLY", near.outputs["Is Valid"], sample.outputs["Is Valid"])
        for mask in (attr.outputs["Exists"], scalar("LESS_THAN",near.outputs["Distance"],3*clearance),
                     scalar("LESS_THAN",d,clearance), scalar("GREATER_THAN",d,-2*clearance),
                     scalar("GREATER_THAN",attr.outputs["Attribute"],0.)):
            valid = scalar("MULTIPLY",valid,mask)
        setpos=node("GeometryNodeSetPosition")
        link(geometry,setpos.inputs["Geometry"]); link(valid,setpos.inputs["Selection"])
        link(vec("SCALE",n,scalar("MULTIPLY",attr.outputs["Attribute"],scalar("SUBTRACT",clearance,d))),
             setpos.inputs["Offset"])
        link(setpos.outputs["Geometry"],no.inputs["Geometry"])
        mod=high.modifiers.new("NeDO_Local_Poke_"+str(owner)[:8],"NODES"); mod.node_group=g
        idx=next((i for i,m in enumerate(high.modifiers) if m.type in {"SOLIDIFY","WEIGHTED_NORMAL"}),len(high.modifiers)-1)
        _move_modifier_to_index(context,high,mod.name,idx)
        context.view_layer.update()
        return mod
    except Exception:
        if mod is not None: high.modifiers.remove(mod)
        if g.users == 0: bpy.data.node_groups.remove(g)
        raise


def _ring_map(mesh):
    """Prove full circumferential loops and axial connections, not geometric nearest bins."""
    n = len(mesh.vertices)
    edges = np.empty(2*len(mesh.edges),dtype=np.int32)
    mesh.edges.foreach_get("vertices",edges); edges=edges.reshape(-1,2)
    if not len(edges): raise ValueError("No tube edges.")
    # Explicit groups are usable for assets with a non-structured vertex order.
    attr = mesh.attributes.get("nedo_ring_id")
    if attr is not None:
        if attr.domain != "POINT" or attr.data_type != "INT": raise ValueError("nedo_ring_id must be an integer POINT attribute.")
        raw = np.empty(n,dtype=np.int32); attr.data.foreach_get("value",raw)
        if raw.min()<0: raise ValueError("Unassigned tube vertices.")
        _, inverse, sizes = np.unique(raw,return_inverse=True,return_counts=True)
        if len(set(sizes.tolist()))!=1 or sizes[0]<3: raise ValueError("Ring cardinality is inconsistent.")
        rings=np.argsort(inverse,kind="stable").reshape(-1,int(sizes[0]))
        candidates=[rings]
    else:
        poly = next((p for p in mesh.polygons if len(p.vertices)==4),None)
        if poly is None: raise ValueError("Supply a verified nedo_ring_id attribute for an unstructured tube.")
        x=np.asarray(poly.vertices[:]); widths=set(abs(x-np.roll(x,1)).tolist())
        candidates=[np.arange(n).reshape(-1,k) for k in sorted(widths) if 3<=k<=128 and n%k==0]
    for rings in candidates:
        nr,k=rings.shape
        if nr<3: continue
        inv=np.empty(n,dtype=np.int32); inv[rings]=np.arange(nr)[:,None]
        u,v=edges.T; a,b=inv[u],inv[v]; same=a==b
        if not (np.bincount(np.concatenate((u[same],v[same])),minlength=n)==2).all(): continue
        # Degree two is not enough: a mislabeled ring could be two separate cycles.
        adj=[[] for _ in range(n)]
        for i,j in edges[same]: adj[i].append(j); adj[j].append(i)
        coherent=True
        for ring in rings:
            seen={int(ring[0])}; front=list(seen)
            while front:
                for j in adj[front.pop()]:
                    if j not in seen: seen.add(j); front.append(j)
            if len(seen)!=k: coherent=False; break
        if not coherent: continue
        pair=np.sort(np.stack((a[~same],b[~same]),axis=1),axis=1)
        neighbors,counts=np.unique(pair,axis=0,return_counts=True)
        degree=np.bincount(neighbors.ravel(),minlength=nr)
        if not len(neighbors) or not (counts==k).all() or not ((degree>=1)&(degree<=2)).all():
            continue
        # For each adjacent ring pair every vertex must have exactly one counterpart.
        # Merely k axial edges admits a fan from a single endpoint on either ring.
        cross=edges[~same]; groups=inv[cross]
        endpoint=np.concatenate((np.column_stack((cross[:,0],groups[:,1])),
                                 np.column_stack((cross[:,1],groups[:,0]))))
        if len(np.unique(endpoint,axis=0))==len(endpoint):
            return rings,edges,inv
    raise ValueError("Unverified tube topology. Supply an explicit, complete ring map.")


def _world_points(ob, evaluated=False, dg=None):
    target=ob.evaluated_get(dg) if evaluated else ob
    pts=np.empty(len(target.data.vertices)*3,dtype=np.float32)
    target.data.vertices.foreach_get("co",pts)
    M=np.asarray(target.matrix_world,dtype=float)
    return pts.reshape(-1,3) @ M[:3,:3].T + M[:3,3]


def _triangles(mesh):
    mesh.calc_loop_triangles()
    a = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", a)
    return a.reshape(-1, 3)


def _chart_barriers(mesh, tris):
    """Rest-only boundaries of artist material charts. Internal quad diagonals stay open."""
    uv = mesh.uv_layers.active
    uvrows = None
    if uv:
        uvrows = np.empty(2 * len(uv.data), dtype=np.float32)
        uv.data.foreach_get("uv", uvrows)
        uvrows = uvrows.reshape(-1, 2)
    marked = {tuple(sorted(e.vertices[:])) for e in mesh.edges if e.use_seam or getattr(e, "use_edge_sharp", False)}
    sharp = mesh.attributes.get("sharp_edge")
    if sharp is not None:
        marked.update(tuple(sorted(mesh.edges[i].vertices[:])) for i, x in enumerate(sharp.data) if x.value)
    owns = {}
    for tri, row in zip(mesh.loop_triangles, tris):
        mat = mesh.polygons[tri.polygon_index].material_index
        luv = uvrows[list(tri.loops)] if uvrows is not None else None
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = int(row[i]), int(row[j])
            if a > b:
                a, b, i, j = b, a, j, i
            key = (a, b)
            value = None if luv is None else luv[[i, j]]
            if key not in owns:
                owns[key] = (mat, value, 1)
            else:
                oldmat, olduv, count = owns[key]
                if count != 1 or mat != oldmat or (value is not None and np.max(abs(value - olduv)) > 1.e-6):
                    marked.add(key)
                owns[key] = (mat, value, count + 1)
    marked.update(k for k, (_, _, count) in owns.items() if count != 2)
    return np.asarray(sorted(marked), dtype=np.int32).reshape(-1, 2)


def _center_faces(A, faces, centers, *, tree=None):
    if tree is None:
        from mathutils.bvhtree import BVHTree
        tree = BVHTree.FromPolygons(A.tolist(), faces.tolist(), all_triangles=True)
    result = [tree.find_nearest(c)[2] for c in centers]
    if any(i is None for i in result):
        raise ValueError("A centerline anchor has no high surface.")
    return np.asarray(result, dtype=np.int32)


def _anchor_centers(A, B, binding):
    """Reference lives on the high material sheet. This scorer never inspects a fitted trim."""
    def get(name):
        return binding[name] if isinstance(binding, dict) else getattr(binding, name)
    tri, bary, offset = get('anchor_tri'), get('bary'), get('offset')
    ids, w = get('patch_ids'), get('patch_weights')
    a, b = A[ids], B[ids]
    w = np.asarray(w, dtype=float)
    w = w / w.sum(axis=1, keepdims=True)
    a = a - np.sum(a * w[..., None], axis=1, keepdims=True)
    b = b - np.sum(b * w[..., None], axis=1, keepdims=True)
    u, s, vh = np.linalg.svd(np.einsum('rni,rnj,rn->rij', a, b, w))
    if (s[:, 1] <= np.maximum(s[:, 0] * 1.e-10, 1.e-25)).any():
        raise ValueError("Degenerate centerline material patch.")
    u[:, :, -1] *= np.where(np.linalg.det(u @ vh) < 0., -1., 1.)[:, None]
    return (np.einsum('ri,rij->rj', bary, B[tri]) +
            np.einsum('ri,rij->rj', offset, u @ vh))


def _triangle_pairs(points, faces):
    from .deep_preflight import find_triangle_intersections
    # No cap: comparison is by pair ID, not count. A new crossing cannot replace
    # an artist-approved rest crossing. Use the same unscaled units as rest.
    return {tuple(p) for p in find_triangle_intersections(points, faces)}


def _ring_qc_input(X, rings, edges, inv, tri, unit):
    mm = float(unit) * 1000.
    if not np.isfinite(mm) or mm <= 0.:
        raise ValueError("Invalid scene scale for a millimetre-based ring gate.")
    length = np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)
    T = X[tri]
    normal = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = np.linalg.norm(normal, axis=1)
    if (length <= 1.e-12).any() or (area <= 1.e-18).any():
        raise ValueError("Degenerate rest trim triangles/edges.")
    # An axial side triangle has two vertices on one ring; that ring defines
    # its co-rotating reference for independent sidedness. End caps are allowed.
    a, b, c = inv[tri].T
    if ((a != b) & (a != c) & (b != c)).any():
        raise ValueError("Tube triangle crosses three distinct sections.")
    maj = np.where((a == b) | (a == c), a, b)
    return dict(X=X, rings=rings, edges=edges, tri=tri, mm=mm, length=length,
                short=length * mm <= 1., circum=inv[edges[:, 0]] == inv[edges[:, 1]],
                normal=normal / area[:, None], majority=maj)


def _ring_qc(Y, target_centers, state, *, self_pairs, rest_pairs):
    """Independent metrology on reconstructed float32 PC2 geometry, not solver objectives."""
    X, ring, ed, tri = (state[k] for k in ('X', 'rings', 'edges', 'tri'))
    if Y.shape != X.shape or target_centers.shape != (len(ring), 3):
        raise ValueError("Inconsistent centerline output dimensions.")
    if not np.all(np.isfinite(Y)) or not np.all(np.isfinite(target_centers)):
        raise ValueError("Nonfinite centerline output.")
    x0 = X[ring] - X[ring].mean(axis=1, keepdims=True)
    centers = Y[ring].mean(axis=1)
    y0 = Y[ring] - centers[:, None]
    u, s, vh = np.linalg.svd(np.einsum('rni,rnj->rij', x0, y0))
    u[:, :, -1] *= np.where(np.linalg.det(u @ vh) < 0., -1., 1.)[:, None]
    rot = u @ vh
    expected = np.einsum('rni,rij->rnj', x0, rot)
    rigid_mm = float(np.max(np.linalg.norm(y0 - expected, axis=2)) * state['mm'])
    ratio = np.linalg.norm(Y[ed[:, 1]] - Y[ed[:, 0]], axis=1) / state['length']
    def bounds(mask):
        x = ratio[mask]
        return [float(x.min()), float(x.max())] if len(x) else [1., 1.]
    circum = state['circum']
    err = np.linalg.norm(centers - target_centers, axis=1) * state['mm']
    T = Y[tri]
    normal = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    reference = np.einsum('ni,nij->nj', state['normal'], rot[state['majority']])
    projected = np.einsum('ni,ni->n', normal, reference)
    new = self_pairs - rest_pairs
    return dict(center_p95_mm=float(np.percentile(err, 95)), center_max_mm=float(err.max()),
                worst_ring=int(err.argmax()), rigid_fit_max_mm=rigid_mm,
                collapsed_rings=int(np.count_nonzero(s[:, 1] <= np.maximum(1.e-25, s[:, 0]*1.e-10))),
                circum_ratio=bounds(circum), short_ratio=bounds(state['short']),
                axial_ratio=bounds(~circum), short_axial_ratio=bounds(~circum & state['short']),
                all_ratio=bounds(slice(None)), flipped_faces=int(np.count_nonzero(projected <= 1.e-18)),
                rest_self_pairs=len(rest_pairs), self_pairs=len(self_pairs),
                new_self_pairs=len(new), first_new_pair=[int(v) for v in min(new)] if new else None)


def _require_ring_qc(row):
    lo, hi = row['short_ratio']
    rl, rh = row['circum_ratio']
    al, ah = row['all_ratio']
    if (row['center_p95_mm'] > .5 or row['center_max_mm'] > 1. or lo < .8 or hi > 1.25 or
            al < .5 or ah > 2. or row['rigid_fit_max_mm'] > .001 or rl < .999 or rh > 1.001 or
            row['collapsed_rings'] or row['flipped_faces'] or row['new_self_pairs']):
        raise ValueError(
            f"center P95/max {row['center_p95_mm']:.4g}/{row['center_max_mm']:.4g} mm; "
            f"short edges {lo:.5g}..{hi:.5g}, all {al:.5g}..{ah:.5g}, circum {rl:.5g}..{rh:.5g}; "
            f"rigid residual {row['rigid_fit_max_mm']:.4g} mm, collapsed {row['collapsed_rings']}, "
            f"flips {row['flipped_faces']}, new self pairs {row['new_self_pairs']} "
            f"(first {row['first_new_pair']}); visual cache not installed.")



def _interframe_minima(prev, now, state):
    """Exact minimum length over LINEAR PC2 samples in the same local-to-metric frame."""
    u, v = state['edges'].T
    e = prev[v] - prev[u]
    delta = now[v] - now[u] - e
    dd = np.einsum('ij,ij->i', delta, delta)
    t = np.clip(np.divide(-np.einsum('ij,ij->i', e, delta), dd,
                          out=np.zeros_like(dd), where=dd > 0.), 0., 1.)
    ratio = np.linalg.norm(e + t[:, None]*delta, axis=1) / state['length']
    sh = state['short']
    return (float(ratio.min()), float(ratio[sh].min()) if sh.any() else 1.,
            float(ratio[state['circum']].min()))


def _mesh_connectivity(mesh):
    loops = np.empty(len(mesh.loops), dtype=np.int32)
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    mesh.polygons.foreach_get("loop_start", starts)
    return loops, starts


def _skin_bvh(skin, faces, *, faces_list=None):
    from mathutils.bvhtree import BVHTree
    poly_list = faces.tolist() if faces_list is None else faces_list
    return BVHTree.FromPolygons(skin.tolist(), poly_list, all_triangles=True)


def _skin_cuts(X, trim_faces, skin, skin_faces, unit, tree):
    """Only transverse intersections: a zero-gap resting/tangent contact is not a puncture."""
    from .deep_preflight import triangle_pairs_intersect
    trimtree = _skin_bvh(X, trim_faces)
    cand = np.asarray(trimtree.overlap(tree), dtype=np.int64).reshape(-1, 2)
    if not len(cand):
        return cand
    ta, tb = X[trim_faces[cand[:, 0]]], skin[skin_faces[cand[:, 1]]]
    na = np.cross(ta[:, 1] - ta[:, 0], ta[:, 2] - ta[:, 0])
    nb = np.cross(tb[:, 1] - tb[:, 0], tb[:, 2] - tb[:, 0])
    na /= np.maximum(1.e-30, np.linalg.norm(na, axis=1))[:, None]
    nb /= np.maximum(1.e-30, np.linalg.norm(nb, axis=1))[:, None]
    eps = 1.e-8 / unit
    da = np.einsum('ni,nki->nk', nb, ta - tb[:, :1])
    db = np.einsum('ni,nki->nk', na, tb - ta[:, :1])
    transverse = (da.min(1) < -eps) & (da.max(1) > eps) & (db.min(1) < -eps) & (db.max(1) > eps)
    return cand[transverse & triangle_pairs_intersect(ta, tb, eps=eps)]


def _skin_correction(Y, tri, inv, nr, skin, faces, unit, tree, rest_pairs):
    """Minimal local translations of actual intersecting tube sections, never a new target."""
    cut = _skin_cuts(Y, tri, skin, faces, unit, tree)
    if rest_pairs and len(cut):
        cut = np.array([row for row in cut if tuple(row) not in rest_pairs], dtype=np.int64).reshape(-1, 2)
    shift = np.zeros((nr, 3))
    if not len(cut):
        return shift
    T = skin[faces[cut[:, 1]]]
    normal = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    V = tri[cut[:, 0]]
    depths = -np.einsum('ni,nki->nk', normal, Y[V] - T[:, :1])
    for _ in range(3):
        for vv, nn, d in zip(V, normal, depths):
            for ri in np.unique(inv[vv]):
                gap = np.max(d[inv[vv] == ri]) + .00003 / unit
                residual = gap - np.dot(shift[ri], nn)
                if residual > 0.:
                    shift[ri] += residual * nn
    return shift


def _skin_probe(X, trim_faces, centers, skin, skin_faces, unit, tree=None, *, faces_list=None):
    tree = _skin_bvh(skin, skin_faces, faces_list=faces_list) if tree is None else tree
    cross = {tuple(row) for row in _skin_cuts(X, trim_faces, skin, skin_faces, unit, tree)}
    pos = np.concatenate((X, centers), axis=0)
    hit = [tree.find_nearest(p) for p in pos]
    if any(r[2] is None for r in hit):
        raise ValueError("Missing body-surface sample.")
    near = np.array([tuple(r[0]) for r in hit])
    normal = np.array([tuple(r[1]) for r in hit])
    signed = np.einsum('ni,ni->n', pos - near, normal) * (1000. * unit)
    if not np.isfinite(signed).all():
        raise ValueError("Invalid body-surface distance.")
    return cross, signed



def _skin_quality(probe, baseline, nvert):
    pairs, signed = probe
    rest_pairs, rest_signed = baseline
    # Skin orientation must be outward. The exact transverse triangle test above
    # and the signed-depth test guard respectively a real cut and an entirely
    # embedded section. One micron is numerical resolution, not a visual waiver.
    penetration = np.maximum(0., -signed)
    worse = penetration - np.maximum(0., -rest_signed)
    return dict(skin_transverse_pairs=len(pairs), rest_skin_transverse_pairs=len(rest_pairs),
                new_skin_transverse_pairs=len(pairs - rest_pairs),
                vertex_skin_depth_max_mm=float(penetration[:nvert].max()),
                center_skin_depth_max_mm=float(penetration[nvert:].max()),
                new_skin_depth_max_mm=float(max(0., worse.max())),
                min_skin_signed_gap_mm=float(signed.min()))



def bake_ring_pc2(context, settings, high, trim, *, owner, body=None, session=None):
    """Bake each real cross-section from ONE persistent material anchor on the base sheet."""
    import bpy
    from .importer import attach_pc2_mesh_cache, read_pc2_header
    from .garment_transfer import write_pc2
    from .ring_centerline import bind_centerline, solve_centerline
    if not owner or not str(owner).isalnum(): raise ValueError("Invalid ownership tag.")
    drives=[m for m in high.modifiers if m.type=="SURFACE_DEFORM" and m.is_bound and m.show_viewport]
    if len(drives)!=1: raise ValueError("One bound high-surface driver is required.")
    cache=drives[0].target.modifiers.get("NeDO_Cloth_Cache")
    if cache is None or cache.type!="MESH_CACHE" or not cache.show_viewport: raise ValueError("Import the proxy cloth cache first.")
    header=read_pc2_header(bpy.path.abspath(cache.filepath))
    count=int(header["num_samples"]); start=int(cache.frame_start)
    if (not count or cache.frame_scale!=1 or start!=cache.frame_start or header["sample_rate"]!=1
            or cache.time_mode!="FRAME" or cache.play_mode!="SCENE"):
        raise ValueError("Unsupported proxy cache time mapping.")
    if trim.data.shape_keys or any(m.show_viewport and m.type not in {"ARMATURE","WEIGHTED_NORMAL","MESH_CACHE"} for m in trim.modifiers):
        raise ValueError("Unclassified trim deformation; choose a clean base object.")
    if any(m.type=="MESH_CACHE" and m.show_viewport for m in trim.modifiers):
        raise ValueError("Remove the prior visual cache before rebaking.")
    rings, edges, inv = _ring_map(trim.data)
    scene=context.scene; frame,sub=scene.frame_current,scene.frame_subframe
    subsamples = 4
    use_session = (
        session is not None
        and session.high == high
        and session.frame_start == start
        and session.frame_end == start + count - 1
        and session.subsamples == subsamples
        and (body is None or session.body == body)
    )
    shells=[] if use_session else [(m,m.show_viewport) for m in high.modifiers if m.type in {"SOLIDIFY","WEIGHTED_NORMAL"}]
    arms=[(m,m.show_viewport,m.show_render) for m in trim.modifiers if m.type=="ARMATURE"]
    frames=[]; recon_frames=[]; outpath=None; mod=None; mod_name=None; ok=False
    try:
        if use_session:
            A = session.rest_high
            X = session.get_rest_points(trim)
        else:
            for m,_ in shells: m.show_viewport=False
            scene.frame_set(start, subframe=0.); context.view_layer.update()
            A, X = _world_points(high), _world_points(trim)
        faces, tri = _triangles(high.data), _triangles(trim.data)
        # Blender may retessellate a deformed quad; material support uses the
        # fixed rest triangles. Check polygon loops instead of quad diagonal choice.
        loops0 = session.high_conn if use_session else _mesh_connectivity(high.data)
        unit = float(scene.unit_settings.scale_length)
        state = _ring_qc_input(X, rings, edges, inv, tri, unit)
        ids = _center_faces(A, faces, X[rings].mean(axis=1))
        bind = bind_centerline(A, faces, X, rings, edges, ids, unit_scale=unit,
                               blocked_edges=_chart_barriers(high.data, faces), trim_faces=tri)
        rest_pairs = _triangle_pairs(X, tri)
        baseline_skin = None
        skin_faces = None
        skin_faces_list = None
        rest_skin = None
        rest_skin_tree = None
        sample_skins = {}
        sample_trees = {}
        if body is not None:
            if body == high or body == trim or body.type != "MESH":
                raise ValueError("A distinct body skin mesh is required for a ring penetration gate.")
            if use_session:
                skin_faces = session.skin_faces
                skin_faces_list = session.skin_faces_list
                skin_conn = session.skin_conn
                rest_skin = session.rest_body
                rest_skin_tree = session.get_rest_body_bvh()
            else:
                skin_faces = _triangles(body.data)
                skin_faces_list = skin_faces.tolist()
                skin_conn = _mesh_connectivity(body.data)
                rest_skin = _world_points(body)
                rest_skin_tree = _skin_bvh(rest_skin, skin_faces, faces_list=skin_faces_list)
            baseline_skin = _skin_probe(X, tri, X[rings].mean(1), rest_skin, skin_faces, unit, rest_skin_tree)
        previous = None
        prev_gram = None
        report = []
        n_samples = 1 + (count - 1) * subsamples
        for sample in range(n_samples):
            i = start + sample / subsamples
            if not use_session:
                scene.frame_set(int(i), subframe=i - int(i)); context.view_layer.update()
                dg=context.evaluated_depsgraph_get()
            try:
                if use_session:
                    B = session.high_points[sample]
                    if B.shape != A.shape:
                        raise ValueError("High driving surface topology changed.")
                else:
                    B = _world_points(high, True, dg)
                    if B.shape != A.shape or not all(np.array_equal(a, b) for a, b in zip(loops0, _mesh_connectivity(high.evaluated_get(dg).data))):
                        raise ValueError("High driving surface topology changed.")
                target = _anchor_centers(A, B, bind)
                correct = None
                if baseline_skin is not None:
                    if use_session:
                        posed_skin = session.soft_body[sample]
                        body_tree = session.get_sample_body_bvh(sample)
                    else:
                        real_body = body.evaluated_get(dg)
                        if not all(np.array_equal(a, b) for a, b in zip(skin_conn, _mesh_connectivity(real_body.data))):
                            raise ValueError("Body topology changed; cannot verify skin penetration.")
                        posed_skin = _world_points(body, True, dg)
                        if sample == 0 and rest_skin is not None and np.array_equal(posed_skin, rest_skin):
                            body_tree = rest_skin_tree
                        else:
                            body_tree = _skin_bvh(posed_skin, skin_faces, faces_list=skin_faces_list)
                        sample_skins[sample] = posed_skin
                        sample_trees[sample] = body_tree
                    def correct(y):
                        return _skin_correction(y, tri, inv, len(rings), posed_skin, skin_faces, unit,
                                                body_tree, baseline_skin[0])
                Y = solve_centerline(bind, B, previous=previous, body_correction=correct)
                if use_session:
                    M = session.get_matrix_world(trim, sample)
                else:
                    M = np.asarray(trim.evaluated_get(dg).matrix_world, dtype=float)
                lin = M[:3,:3]
                gram = lin.T @ lin
                if prev_gram is not None and not np.allclose(gram, prev_gram, rtol=1.e-7, atol=1.e-12):
                    raise ValueError("Animated non-rigid trim object scale prevents safe interframe verification.")
                local = ((Y - M[:3,3]) @ np.linalg.inv(lin).T).astype(np.float32)
                recon = local.astype(float) @ lin.T + M[:3,3]
                row = _ring_qc(recon, target, state, self_pairs=_triangle_pairs(recon, tri), rest_pairs=rest_pairs)
                _require_ring_qc(row)
                if baseline_skin is not None:
                    probe = _skin_probe(recon, tri, recon[rings].mean(1), posed_skin, skin_faces, unit, body_tree)
                    row.update(_skin_quality(probe, baseline_skin, len(X)))
                    if row["new_skin_transverse_pairs"] or row["new_skin_depth_max_mm"] > .001:
                        raise ValueError(f"Body penetration: {row['new_skin_transverse_pairs']} new transverse cuts, "
                                         f"{row['new_skin_depth_max_mm']:.5g} mm new inward depth.")
                if frames:
                    p = frames[-1].astype(float) @ lin.T + M[:3,3]
                    al, sh, ci = _interframe_minima(p, recon, state)
                    if al < .5 or sh < .8 or ci < .8:
                        raise ValueError(f"LINEAR interframe minimum: all {al:.5g}, short {sh:.5g}, circum {ci:.5g}.")
                    row.update(linear_min_all=al, linear_min_short=sh, linear_min_circum=ci)
                row['frame'] = i
                report.append(row); frames.append(local); recon_frames.append(recon)
                previous, prev_gram = recon, gram
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"Frame {i}: {exc}") from exc
        from .cloth_proxy import resolve_visual_cache_root
        root=resolve_visual_cache_root(settings)
        folder=root/"nedo_followers"/str(owner); folder.mkdir(parents=True,exist_ok=True)
        token=uuid.uuid4().hex; outpath=folder/(token+".pc2")
        mod_name="NeDO_Ring_"+str(owner)[:8]+"_"+token[:6]
        if trim.modifiers.get(mod_name) or outpath.exists() or outpath.with_suffix(outpath.suffix+".tmp").exists():
            mod_name=None; outpath=None
            raise ValueError("Visual cache naming collision.")
        write_pc2(outpath, np.stack(frames), start_frame=float(start), sample_rate=1./subsamples)
        mod=attach_pc2_mesh_cache(context, trim, outpath, mod_name=mod_name, frame_start=start * subsamples)
        # Blender FRAME mode indexes PC2 samples directly regardless of header.sample_rate.
        mod.frame_scale = float(subsamples)
        for m,_,_ in arms: m.show_viewport=False; m.show_render=False
        # Verify the actual installed Blender modifier, including fractional scene time.
        # Reuse a previous exact result only when every returned world coordinate agrees
        # bit-for-bit, not on an epsilon that could hide a new microscopic intersection.
        mids = []

        def _verify_step(k, i, dg, step_ctx=None):
            real = step_ctx.get_world_points(trim) if step_ctx is not None else _world_points(trim, True, dg)
            M = step_ctx.get_matrix_world(trim) if step_ctx is not None else np.asarray(trim.evaluated_get(dg).matrix_world, dtype=float)
            is_sample = k % 2 == 0
            local_ref = frames[k//2] if is_sample else (frames[k//2].astype(float)+frames[k//2+1])*.5
            predicted = local_ref.astype(float) @ M[:3,:3].T + M[:3,3]
            playback_mm = float(np.max(np.linalg.norm(real - predicted, axis=1)) * state['mm'])
            if playback_mm > .001:
                raise ValueError(f"Frame {i}: Blender visual playback differs by {playback_mm:.6g} mm.")
            identical = np.array_equal(real, predicted)
            if is_sample and identical:
                report[k//2].update(playback_checked=True, playback_error_mm=playback_mm)
                return
            try:
                B = step_ctx.get_world_points(high) if step_ctx is not None else _world_points(high, True, dg)
                ref = _anchor_centers(A, B, bind)
                row = _ring_qc(real, ref, state, self_pairs=_triangle_pairs(real, tri), rest_pairs=rest_pairs)
                if is_sample:
                    _require_ring_qc(row)
                else:
                    # PC2 is linear between two proper rigid section samples, not a quaternion
                    # interpolator. Require the same physical edge gates there, report actual
                    # rigidity deviation but never present the interpolation as an exact rotation.
                    lo, hi = row['short_ratio']; al, ah = row['all_ratio']; cl, ch = row['circum_ratio']
                    if (row['center_p95_mm']>.5 or row['center_max_mm']>1. or lo<.8 or hi>1.25 or
                            al<.5 or ah>2. or cl<.8 or ch>1.25 or row['flipped_faces'] or
                            row['collapsed_rings'] or row['new_self_pairs']):
                        raise ValueError(f"Interpolated ring QC refused: {row}")
                if baseline_skin is not None:
                    if step_ctx is not None:
                        posed_skin, probe_tree = step_ctx.get_body_bvh()
                    else:
                        posed_skin = _world_points(body, True, dg)
                        if is_sample and (k // 2) in sample_skins and np.array_equal(posed_skin, sample_skins[k // 2]):
                            probe_tree = sample_trees[k // 2]
                        else:
                            probe_tree = _skin_bvh(posed_skin, skin_faces, faces_list=skin_faces_list)
                    probe = _skin_probe(real, tri, real[rings].mean(1), posed_skin, skin_faces, unit, probe_tree)
                    row.update(_skin_quality(probe, baseline_skin, len(X)))
                    if row['new_skin_transverse_pairs'] or row['new_skin_depth_max_mm'] > .001:
                        raise ValueError(f"Interpolated skin penetration: {row['new_skin_transverse_pairs']} new "
                                         f"transverse cuts, {row['new_skin_depth_max_mm']:.5g} mm new inward depth.")
                row.update(frame=i, playback_checked=True, playback_error_mm=playback_mm)
                if is_sample:
                    report[k//2].update(row)
                else:
                    mids.append(row)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"Frame {i}, actual MESH_CACHE readback: {exc}") from exc

        result = {"modifier":mod.name,"file":str(outpath),"rings":len(rings),"frames":count,
                  "method_version":"CENTERLINE_SINGLE_ANCHOR_V1",
                  "visual_samples":len(frames),"visual_sample_rate":1./subsamples,
                  "body_penetration_checked":baseline_skin is not None,
                  "reference":"fixed material center / same-side rotation of rest offset",
                  "frame_quality":report,"interpolated_quality":mids}

        def _finalize():
            result.update(
                short_edge_ratio_min=min(r['short_ratio'][0] for r in report),
                short_edge_ratio_max=max(r['short_ratio'][1] for r in report),
                worst_frame_attachment_p95_mm=max(r['center_p95_mm'] for r in report),
                attachment_max_mm=max(r['center_max_mm'] for r in report),
                playback_checked_times=len(report)+len(mids),
            )

        if use_session:
            session.set_solved_world_points(trim, recon_frames)
            session.register_playback_verifier(_verify_step, _finalize)
        else:
            for k in range(2*len(frames)-1):
                i = start + k/(2.*subsamples)
                scene.frame_set(int(i), subframe=i-int(i)); context.view_layer.update()
                dg = context.evaluated_depsgraph_get()
                _verify_step(k, i, dg)
            _finalize()
        ok=True
        return result
    finally:
        if not ok:
            # A modifier helper can throw after creating, but before returning, its new modifier.
            partial = trim.modifiers.get(mod_name) if mod_name is not None else None
            if partial is not None: trim.modifiers.remove(partial)
            for m,vp,render in arms: m.show_viewport=vp; m.show_render=render
            if outpath is not None:
                for staged in (outpath, outpath.with_suffix(outpath.suffix+".tmp")):
                    if staged.is_file(): staged.unlink()
        if not use_session:
            for m,vp in shells: m.show_viewport=vp
            scene.frame_set(frame,subframe=sub); context.view_layer.update()


"""Hybrid coupled cloth + tetrahedral model builder and per-domain Morton ordering.

This module works on pure CPU PyTorch without importing Warp or Triton.
When upstream ``nedo`` is installed and importable, ``HybridModelBuilder`` returns
a genuine ``nedo.model.Model`` using upstream ``contact_filter_keys`` and
``morton_mesh_permutation``. On CPU-only environments where ``nedo`` / ``warp``
are absent, it transparently uses field-for-field compatible dataclass shims and
bit-identical pure-CPU topology/Morton routines.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property
import warnings

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy import sparse as _sp_sparse
except ImportError:  # pragma: no cover - optional CPU fallback
    _sp_sparse = None

try:
    from nedo.collision.topology import (
        contact_filter_keys as _upstream_contact_filter_keys,
        mesh_topology as _upstream_mesh_topology,
        morton_mesh_permutation as _upstream_morton_mesh_permutation,
    )
    from nedo.config import (
        Material as _UpstreamMaterial,
        PhysicsConfig as _UpstreamPhysicsConfig,
        TetMaterial as _UpstreamTetMaterial,
    )
    from nedo.model import Model as _UpstreamModel

    USING_UPSTREAM_NEDO = True
    Material = _UpstreamMaterial
    TetMaterial = _UpstreamTetMaterial
    PhysicsConfig = _UpstreamPhysicsConfig
    Model = _UpstreamModel
except ImportError:
    USING_UPSTREAM_NEDO = False
    _upstream_contact_filter_keys = None
    _upstream_mesh_topology = None
    _upstream_morton_mesh_permutation = None

    @dataclass(frozen=True)
    class Material:
        density: float = 0.2
        tri_ke: float = 10.0
        tri_ka: float = 20.0
        edge_ke: float = 1e-3
        friction: float = 0.6
        cloth_friction: float | None = None

    @dataclass(frozen=True)
    class TetMaterial:
        density: float = 1000.0
        young_modulus: float = 100000.0
        poisson_ratio: float = 0.4
        friction: float = 0.6
        cloth_friction: float | None = None
        lame_shift: bool = True

        @property
        def lame(self) -> tuple[float, float]:
            e, nu = self.young_modulus, self.poisson_ratio
            mu = e / (2.0 * (1.0 + nu))
            lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            return mu, (lam + mu if self.lame_shift else lam)

    @dataclass(frozen=True)
    class PhysicsConfig:
        dt: float = 1 / 300
        gravity: float = 9.81
        damping_rate: float = 0.0
        body_contact_radius: float = 0.002
        body_contact_stiffness: float = 1000.0
        cloth_contact_radius: float = 0.002
        cloth_contact_stiffness: float = 1000.0
        friction_eps: float = 0.01

    @dataclass
    class Model:
        rest: torch.Tensor
        faces: torch.Tensor
        edges: torch.Tensor
        bending_indices: torch.Tensor
        bending_weight: torch.Tensor
        dm_inverse: torch.Tensor
        face_area: torch.Tensor
        vertex_mass: torch.Tensor
        rest_edge_length: torch.Tensor
        pinned: torch.Tensor
        vertex_triangle_filter: torch.Tensor
        edge_edge_filter: torch.Tensor
        material: Material
        config: PhysicsConfig
        tets: torch.Tensor | None = None
        tet_dm_inverse: torch.Tensor | None = None
        tet_volume: torch.Tensor | None = None
        tet_stiffness_scale: torch.Tensor | None = None
        tet_material: TetMaterial | None = None
        face_tet_ids: torch.Tensor | None = None
        graph_edges: torch.Tensor | None = None

        def edge_ratios(self, positions: torch.Tensor) -> torch.Tensor:
            start, end = self.edges.T
            return (positions[..., end, :] - positions[..., start, :]).norm(dim=-1) / self.rest_edge_length


def _pair_tensor(items, device) -> torch.Tensor:
    return torch.tensor(items, dtype=torch.long, device=device).reshape(-1, 2)


def _unique_edges(cells: torch.Tensor) -> torch.Tensor:
    if len(cells) == 0:
        return torch.empty((0, 2), dtype=torch.long, device=cells.device)
    n = cells.shape[1]
    pairs = torch.cat([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)], dim=0)
    return pairs.sort(dim=1).values.unique(dim=0)


def _cpu_mesh_topology(faces: torch.Tensor):
    adjacent: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_id, (a, b, c) in enumerate(faces.detach().cpu().tolist()):
        for first, second in ((a, b), (b, c), (c, a)):
            adjacent[tuple(sorted((first, second)))].append(face_id)
    if any(len(pair) > 2 for pair in adjacent.values()):
        raise ValueError("cloth edges must belong to at most two triangles")
    hinges = [(edge, pair) for edge, pair in adjacent.items() if len(pair) == 2]
    edges = _pair_tensor(sorted(adjacent), faces.device)
    face_pairs = _pair_tensor([pair for _, pair in hinges], faces.device)
    shared_edges = _pair_tensor([edge for edge, _ in hinges], faces.device)
    return edges, face_pairs, shared_edges


def _cpu_contact_filter_keys(
    faces: torch.Tensor,
    edges: torch.Tensor,
    vertex_count: int,
    rings: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-CPU implementation matching upstream ``nedo.collision.topology.contact_filter_keys``."""
    f_np = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    e_np = edges.detach().cpu().numpy().astype(np.int64, copy=False)
    nv = int(vertex_count)
    nf = len(f_np)
    ne = len(e_np)

    if nf == 0 or ne == 0 or nv == 0:
        empty = torch.empty(0, dtype=torch.int64, device=faces.device)
        return empty, empty

    if _sp_sparse is not None:
        f_rows = np.repeat(np.arange(nf, dtype=np.int64), 3)
        face_vertices = _sp_sparse.csr_matrix(
            (np.ones(len(f_rows), dtype=bool), (f_rows, f_np.ravel())),
            shape=(nf, nv),
        )
        e_rows = np.repeat(np.arange(ne, dtype=np.int64), 2)
        edge_vertices = _sp_sparse.csr_matrix(
            (np.ones(len(e_rows), dtype=bool), (e_rows, e_np.ravel())),
            shape=(ne, nv),
        )
        adjacent = edge_vertices.T @ edge_vertices
        near = _sp_sparse.eye(nv, dtype=bool, format="csr")
        for _ in range(int(rings) - 1):
            near = near @ adjacent
        vt = (near @ face_vertices.T).tocsr()
        ee = (edge_vertices @ near @ edge_vertices.T).tocsr()
        ee.setdiag(False)

        def _keys(mat) -> torch.Tensor:
            mat.eliminate_zeros()
            mat.sort_indices()
            coo = mat.tocoo()
            keys = coo.row.astype(np.int64) * mat.shape[1] + coo.col.astype(np.int64)
            return torch.from_numpy(keys).to(device=faces.device, dtype=torch.int64)

        return _keys(vt), _keys(ee)

    # Pure-Python/NumPy fallback matching sparse matrix boolean product semantics exactly.
    adj: list[set[int]] = [set() for _ in range(nv)]
    vert_to_faces: list[list[int]] = [[] for _ in range(nv)]
    vert_to_edges: list[list[int]] = [[] for _ in range(nv)]
    for fi, (a, b, c) in enumerate(f_np.tolist()):
        vert_to_faces[a].append(fi)
        vert_to_faces[b].append(fi)
        vert_to_faces[c].append(fi)
    for ei, (a, b) in enumerate(e_np.tolist()):
        adj[a].add(a)
        adj[a].add(b)
        adj[b].add(b)
        adj[b].add(a)
        vert_to_edges[a].append(ei)
        vert_to_edges[b].append(ei)

    near_sets: list[set[int]] = [{v} for v in range(nv)]
    for _ in range(int(rings) - 1):
        next_sets: list[set[int]] = [set() for _ in range(nv)]
        for v in range(nv):
            acc: set[int] = set()
            for u in near_sets[v]:
                acc.update(adj[u])
            next_sets[v] = acc
        near_sets = next_sets

    vt_keys: list[int] = []
    for v in range(nv):
        hit_faces: set[int] = set()
        for u in near_sets[v]:
            hit_faces.update(vert_to_faces[u])
        base = v * nf
        for fi in sorted(hit_faces):
            vt_keys.append(base + fi)

    ee_keys: list[int] = []
    for ei, (a, b) in enumerate(e_np.tolist()):
        hit_edges: set[int] = set()
        for u in near_sets[a]:
            hit_edges.update(vert_to_edges[u])
        for u in near_sets[b]:
            hit_edges.update(vert_to_edges[u])
        hit_edges.discard(ei)
        base = ei * ne
        for ej in sorted(hit_edges):
            ee_keys.append(base + ej)

    return (
        torch.tensor(vt_keys, dtype=torch.int64, device=faces.device),
        torch.tensor(ee_keys, dtype=torch.int64, device=faces.device),
    )


def _spread_bits_10(n: torch.Tensor) -> torch.Tensor:
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


def _cpu_morton_mesh_permutation(
    rest: torch.Tensor,
    elements: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(rest) == 0:
        empty = torch.empty(0, dtype=torch.long, device=rest.device)
        return empty, empty, torch.empty(0, dtype=torch.long, device=rest.device)
    lo = rest.amin(0)
    span = (rest.amax(0) - lo).clamp_min(1e-6)
    q = ((rest - lo) / span * 1023.0).clamp(0, 1023).to(torch.int64)
    code = _spread_bits_10(q[:, 0]) | (_spread_bits_10(q[:, 1]) << 1) | (_spread_bits_10(q[:, 2]) << 2)
    perm = torch.argsort(code, stable=True)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(len(perm), device=rest.device)
    if len(elements) == 0:
        elem_order = torch.empty(0, dtype=torch.long, device=rest.device)
    else:
        elem_order = torch.argsort(inv_perm[elements].amin(1), stable=True)
    return perm, inv_perm, elem_order


def mesh_topology(faces: torch.Tensor):
    if _upstream_mesh_topology is not None:
        return _upstream_mesh_topology(faces)
    return _cpu_mesh_topology(faces)


def contact_filter_keys(
    faces: torch.Tensor,
    edges: torch.Tensor,
    vertex_count: int,
    rings: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _upstream_contact_filter_keys is not None:
        return _upstream_contact_filter_keys(faces, edges, vertex_count, rings)
    return _cpu_contact_filter_keys(faces, edges, vertex_count, rings)


def morton_mesh_permutation(
    rest: torch.Tensor,
    elements: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _upstream_morton_mesh_permutation is not None and len(rest) > 0 and len(elements) > 0:
        return _upstream_morton_mesh_permutation(rest, elements)
    return _cpu_morton_mesh_permutation(rest, elements)


@dataclass(frozen=True)
class HybridDomainInfo:
    """Slice boundaries and per-domain graph topology for a built hybrid Model."""

    num_cloth_verts: int
    num_tet_verts: int
    num_cloth_faces: int
    num_tet_boundary_faces: int
    num_cloth_edges: int
    num_tet_boundary_edges: int
    num_tet_all_edges: int
    cloth_edges: torch.Tensor
    tet_graph_edges: torch.Tensor
    tet_cage_ids: torch.Tensor | None = None
    short_tet_keys: tuple[torch.Tensor, torch.Tensor] | None = None
    short_tet_added_counts: tuple[int, int] = (0, 0)

    @cached_property
    def cage_ids(self) -> tuple[int, ...]:
        """Stable history order, independent of which vertex Morton sorting visits first."""
        if self.tet_cage_ids is None:
            return ()
        return tuple(torch.unique(self.tet_cage_ids, sorted=True).tolist())

    @property
    def per_cage_order(self) -> tuple[str, ...]:
        if self.num_tet_verts and self.tet_cage_ids is None:
            raise ValueError("per_cage mode requires a stable tet_cage_ids mapping")
        cloth = ("cloth",) if self.num_cloth_verts else ()
        return cloth + tuple(f"cage:{i}" for i in self.cage_ids)

    @property
    def num_total_verts(self) -> int:
        return self.num_cloth_verts + self.num_tet_verts

    @property
    def is_hybrid(self) -> bool:
        return self.num_cloth_verts > 0 and self.num_tet_verts > 0


@dataclass
class HybridModelBundle:
    """Mutable domain-split geometry bundle for hybrid ``[Cloth | Tet]`` simulation.

    Vertex indexing contract:
    - ``cloth_rest`` has shape ``(Nc, 3)``; ``cloth_faces`` indexes ``[0, Nc)``.
    - ``tet_rest`` has shape ``(Nt, 3)``; ``tets`` and ``skin_tets`` index ``[0, Nt)``.
    - ``pin_mask`` has shape ``(Nc + Nt,)`` over the merged ``[cloth | tet]`` layout.
    - ``attachment_ids`` indexes global merged vertices in ``[0, Nc + Nt)``.
    - Optional ``tet_cage_ids`` has one stable nonnegative cage index per tet vertex.
    """

    cloth_rest: torch.Tensor
    cloth_faces: torch.Tensor
    tet_rest: torch.Tensor
    tets: torch.Tensor
    cloth_positions: torch.Tensor | None = None
    tet_positions: torch.Tensor | None = None
    cloth_density: torch.Tensor | None = None
    cloth_stretch_scale: torch.Tensor | None = None
    cloth_bending_ke: torch.Tensor | None = None
    tet_density: torch.Tensor | None = None
    tet_stiffness_scale: torch.Tensor | None = None
    pin_mask: torch.Tensor | None = None
    attachment_ids: torch.Tensor | None = None
    skin_tets: torch.Tensor | None = None
    skin_weights: torch.Tensor | None = None
    pin_slot_perm: torch.Tensor | None = None
    tet_cage_ids: torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.cloth_rest = self.cloth_rest.detach().to(dtype=torch.float32).reshape(-1, 3).contiguous()
        device = self.cloth_rest.device
        self.cloth_faces = self.cloth_faces.detach().to(device=device, dtype=torch.long).reshape(-1, 3).contiguous()
        self.tet_rest = self.tet_rest.detach().to(device=device, dtype=torch.float32).reshape(-1, 3).contiguous()
        self.tets = self.tets.detach().to(device=device, dtype=torch.long).reshape(-1, 4).contiguous()

        nc = len(self.cloth_rest)
        nt = len(self.tet_rest)
        n_total = nc + nt

        if len(self.cloth_faces) > 0:
            if int(self.cloth_faces.min()) < 0 or int(self.cloth_faces.max()) >= nc:
                raise ValueError(f"cloth_faces indices out of range [0, {nc})")
        if len(self.tets) > 0:
            if int(self.tets.min()) < 0 or int(self.tets.max()) >= nt:
                raise ValueError(f"tets indices must be local to tet_rest in [0, {nt})")

        if self.tet_cage_ids is not None:
            ids = self.tet_cage_ids
            if ids.shape != (nt,) or ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("tet_cage_ids must contain one integer per tet vertex")
            ids = ids.detach().to(device=device, dtype=torch.long).contiguous()
            if (ids < 0).any():
                raise ValueError("tet_cage_ids must be nonnegative")
            if len(self.tets) and (ids[self.tets[:, 1:]] != ids[self.tets[:, :1]]).any():
                raise ValueError("A tetrahedron cannot span multiple cages")
            self.tet_cage_ids = ids

        if self.cloth_positions is not None:
            self.cloth_positions = self.cloth_positions.detach().to(device=device, dtype=torch.float32).reshape(nc, 3).contiguous()
        if self.tet_positions is not None:
            self.tet_positions = self.tet_positions.detach().to(device=device, dtype=torch.float32).reshape(nt, 3).contiguous()

        if self.cloth_density is not None:
            self.cloth_density = self.cloth_density.detach().to(device=device, dtype=torch.float32).reshape(-1).contiguous()
            if len(self.cloth_density) != len(self.cloth_faces):
                raise ValueError("cloth_density length must match len(cloth_faces)")
            if (self.cloth_density <= 0).any():
                raise ValueError("cloth_density must be strictly positive")

        if self.cloth_stretch_scale is not None:
            self.cloth_stretch_scale = self.cloth_stretch_scale.detach().to(device=device, dtype=torch.float32).reshape(-1).contiguous()
            if len(self.cloth_stretch_scale) != len(self.cloth_faces):
                raise ValueError("cloth_stretch_scale length must match len(cloth_faces)")
            if (self.cloth_stretch_scale <= 0).any():
                raise ValueError("cloth_stretch_scale must be strictly positive")

        if self.cloth_bending_ke is not None:
            self.cloth_bending_ke = self.cloth_bending_ke.detach().to(device=device, dtype=torch.float32).reshape(-1).contiguous()
            if len(self.cloth_bending_ke) != len(self.cloth_faces):
                raise ValueError("cloth_bending_ke length must match len(cloth_faces)")
            if (self.cloth_bending_ke < 0).any():
                raise ValueError("cloth_bending_ke must be non-negative")

        if self.tet_density is not None:
            self.tet_density = self.tet_density.detach().to(device=device, dtype=torch.float32).reshape(-1).contiguous()
            if len(self.tet_density) != len(self.tets):
                raise ValueError("tet_density length must match len(tets)")
            if (self.tet_density <= 0).any():
                raise ValueError("tet_density must be strictly positive")

        if self.tet_stiffness_scale is not None:
            self.tet_stiffness_scale = self.tet_stiffness_scale.detach().to(device=device, dtype=torch.float32).reshape(-1).contiguous()
            if len(self.tet_stiffness_scale) != len(self.tets):
                raise ValueError("tet_stiffness_scale length must match len(tets)")
            if (self.tet_stiffness_scale <= 0).any():
                raise ValueError("tet_stiffness_scale must be strictly positive")

        if self.pin_mask is not None:
            self.pin_mask = self.pin_mask.detach().to(device=device, dtype=torch.bool).reshape(-1).contiguous()
            if len(self.pin_mask) != n_total:
                raise ValueError(f"pin_mask length {len(self.pin_mask)} != Nc + Nt ({n_total})")

        if self.attachment_ids is not None:
            self.attachment_ids = self.attachment_ids.detach().to(device=device, dtype=torch.long).reshape(-1).contiguous()
            if len(self.attachment_ids) > 0:
                if int(self.attachment_ids.min()) < 0 or int(self.attachment_ids.max()) >= n_total:
                    raise ValueError(f"attachment_ids out of range [0, {n_total})")

        if self.skin_tets is not None:
            self.skin_tets = self.skin_tets.detach().to(device=device, dtype=torch.long).reshape(-1, 4).contiguous()
            if len(self.skin_tets) > 0:
                if int(self.skin_tets.min()) < 0 or int(self.skin_tets.max()) >= nt:
                    raise ValueError(f"skin_tets indices must be in [0, {nt})")

        if self.skin_weights is not None:
            self.skin_weights = self.skin_weights.detach().to(device=device, dtype=torch.float32).reshape(-1, 4).contiguous()
            if self.skin_tets is not None and len(self.skin_weights) != len(self.skin_tets):
                raise ValueError("skin_weights length must match skin_tets length")

        if self.pin_slot_perm is not None:
            self.pin_slot_perm = self.pin_slot_perm.detach().to(device=device, dtype=torch.long).reshape(-1).contiguous()

    @property
    def device(self) -> torch.device:
        return self.cloth_rest.device

    @property
    def num_cloth_verts(self) -> int:
        return len(self.cloth_rest)

    @property
    def num_tet_verts(self) -> int:
        return len(self.tet_rest)

    @property
    def num_total_verts(self) -> int:
        return len(self.cloth_rest) + len(self.tet_rest)

    @property
    def rest(self) -> torch.Tensor:
        return torch.cat((self.cloth_rest, self.tet_rest), dim=0).contiguous()

    @property
    def initial_positions(self) -> torch.Tensor:
        c = self.cloth_rest if self.cloth_positions is None else self.cloth_positions
        t = self.tet_rest if self.tet_positions is None else self.tet_positions
        return torch.cat((c, t), dim=0).contiguous()

    def reorder_pin_targets(self, original_pin_targets: torch.Tensor) -> torch.Tensor:
        """Reorder compact ``(P, 3)`` pin targets from pre-Morton order to post-Morton order."""
        if self.pin_slot_perm is None:
            return original_pin_targets
        return original_pin_targets[self.pin_slot_perm.to(device=original_pin_targets.device)].contiguous()

    def clone(self) -> "HybridModelBundle":
        def _c(x):
            return None if x is None else x.clone()

        return HybridModelBundle(
            cloth_rest=self.cloth_rest.clone(),
            cloth_faces=self.cloth_faces.clone(),
            tet_rest=self.tet_rest.clone(),
            tets=self.tets.clone(),
            cloth_positions=_c(self.cloth_positions),
            tet_positions=_c(self.tet_positions),
            cloth_density=_c(self.cloth_density),
            cloth_stretch_scale=_c(self.cloth_stretch_scale),
            cloth_bending_ke=_c(self.cloth_bending_ke),
            tet_density=_c(self.tet_density),
            tet_stiffness_scale=_c(self.tet_stiffness_scale),
            pin_mask=_c(self.pin_mask),
            attachment_ids=_c(self.attachment_ids),
            skin_tets=_c(self.skin_tets),
            skin_weights=_c(self.skin_weights),
            pin_slot_perm=_c(self.pin_slot_perm),
            tet_cage_ids=_c(self.tet_cage_ids),
        )


def reorder_hybrid(bundle: HybridModelBundle) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform per-domain Morton reordering in-place while preserving ``[Cloth | Tet]`` contiguity.

    Reorders cloth vertices strictly inside ``[0, Nc)`` and tet vertices strictly inside
    ``[Nc, Nc + Nt)`` so ``DualDomainOptimizer`` domain slices stay contiguous (P1-4).
    Remaps ``cloth_faces``, ``tets``, per-face cloth properties, ``tet_density``,
    ``tet_stiffness_scale``, ``pin_mask`` (plus ``pin_slot_perm`` for compact ``pin_targets``),
    ``attachment_ids``, and ``skin_tets``.

    Returns:
        ``(perm, inv_perm)`` of length ``Nc + Nt`` where:
        - ``new_rest == old_rest[perm]``
        - ``old_positions == new_positions[inv_perm]``
    """
    device = bundle.device
    nc = bundle.num_cloth_verts
    nt = bundle.num_tet_verts

    if nc > 0:
        perm_c, inv_perm_c, cloth_face_order = morton_mesh_permutation(bundle.cloth_rest, bundle.cloth_faces)
        bundle.cloth_rest = bundle.cloth_rest[perm_c].contiguous()
        if bundle.cloth_positions is not None:
            bundle.cloth_positions = bundle.cloth_positions[perm_c].contiguous()
        if len(bundle.cloth_faces) > 0:
            bundle.cloth_faces = inv_perm_c[bundle.cloth_faces][cloth_face_order].contiguous()
            if bundle.cloth_density is not None:
                bundle.cloth_density = bundle.cloth_density[cloth_face_order].contiguous()
            if bundle.cloth_stretch_scale is not None:
                bundle.cloth_stretch_scale = bundle.cloth_stretch_scale[cloth_face_order].contiguous()
            if bundle.cloth_bending_ke is not None:
                bundle.cloth_bending_ke = bundle.cloth_bending_ke[cloth_face_order].contiguous()
    else:
        perm_c = torch.empty(0, dtype=torch.long, device=device)
        inv_perm_c = torch.empty(0, dtype=torch.long, device=device)

    if nt > 0:
        perm_t, inv_perm_t, tet_order = morton_mesh_permutation(bundle.tet_rest, bundle.tets)
        bundle.tet_rest = bundle.tet_rest[perm_t].contiguous()
        if bundle.tet_cage_ids is not None:
            bundle.tet_cage_ids = bundle.tet_cage_ids[perm_t].contiguous()
        if bundle.tet_positions is not None:
            bundle.tet_positions = bundle.tet_positions[perm_t].contiguous()
        if len(bundle.tets) > 0:
            bundle.tets = inv_perm_t[bundle.tets][tet_order].contiguous()
            if bundle.tet_density is not None:
                bundle.tet_density = bundle.tet_density[tet_order].contiguous()
            if bundle.tet_stiffness_scale is not None:
                bundle.tet_stiffness_scale = bundle.tet_stiffness_scale[tet_order].contiguous()
        if bundle.skin_tets is not None and len(bundle.skin_tets) > 0:
            bundle.skin_tets = inv_perm_t[bundle.skin_tets].contiguous()
    else:
        perm_t = torch.empty(0, dtype=torch.long, device=device)
        inv_perm_t = torch.empty(0, dtype=torch.long, device=device)

    perm = torch.cat((perm_c, perm_t + nc), dim=0).contiguous()
    inv_perm = torch.cat((inv_perm_c, inv_perm_t + nc), dim=0).contiguous()

    if bundle.pin_mask is not None:
        old_pin_mask = bundle.pin_mask
        old_pin_verts = old_pin_mask.nonzero().flatten()
        new_pin_mask = old_pin_mask[perm].contiguous()
        if old_pin_verts.numel() > 0:
            old_vert_to_slot = torch.full((nc + nt,), -1, dtype=torch.long, device=device)
            old_vert_to_slot[old_pin_verts] = torch.arange(old_pin_verts.numel(), device=device)
            new_pin_old_verts = perm[new_pin_mask]
            step_slot_perm = old_vert_to_slot[new_pin_old_verts].contiguous()
            if bundle.pin_slot_perm is None:
                bundle.pin_slot_perm = step_slot_perm
            else:
                bundle.pin_slot_perm = bundle.pin_slot_perm[step_slot_perm].contiguous()
        bundle.pin_mask = new_pin_mask

    if bundle.attachment_ids is not None and len(bundle.attachment_ids) > 0:
        bundle.attachment_ids = inv_perm[bundle.attachment_ids].contiguous()

    return perm, inv_perm


# Refuse pathological high-valence input before forming any incident-edge products.
_MAX_SHORT_TET_KEYS = 1_000_000


def _short_tet_keys(geometry, info, radius):
    """Add only missing one-hop exclusions across sub-radius solid diagonals.

    A short pair must be an actual tetrahedron edge with *both* endpoints on
    the same cage's boundary, not merely two surface points nearby in space.
    Build once at model creation, before SurfaceDetector compacts VT rows.
    Never form vertex-by-face, edge-by-edge or vertex-by-vertex arrays.
    """
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("short_tet_contact_filter requires a finite nonnegative cloth_contact_radius")
    if not info.num_tet_all_edges or radius == 0:
        return None
    if info.tet_cage_ids is None:
        raise ValueError("short_tet_contact_filter requires tet_cage_ids")
    nc = info.num_cloth_verts
    rest = geometry["rest"].detach().cpu().numpy()
    faces = geometry["faces"].detach().cpu().numpy()
    edges = geometry["edges"].detach().cpu().numpy()
    links = info.tet_graph_edges.detach().cpu().numpy()
    cages = info.tet_cage_ids.detach().cpu().numpy()
    surface = np.zeros(len(rest), dtype=bool)
    surface[faces[info.num_cloth_faces:]] = True
    a, b = links.T
    links = links[surface[a] & surface[b] & (cages[a - nc] == cages[b - nc])]
    delta = rest[links[:, 0]].astype(np.float64) - rest[links[:, 1]]
    links = links[np.linalg.norm(delta, axis=1) < radius]
    if not len(links):
        return None

    # The builder sorts the two endpoints of both tet edge tables.
    boundary = edges[info.num_cloth_edges:]
    codes = boundary[:, 0] * len(rest) + boundary[:, 1]
    links = links[~np.isin(links[:, 0] * len(rest) + links[:, 1], codes)]
    if not len(links):
        return None

    marked = np.zeros(len(rest), dtype=bool)
    marked[links] = True

    def incidence(primitives):
        rows = defaultdict(list)
        for i in np.flatnonzero(marked[primitives].any(axis=1)):
            for v in primitives[i]:
                if marked[v]:
                    rows[int(v)].append(int(i))
        return rows

    vf, ve = incidence(faces), incidence(edges)
    vt, ee = [], []
    for a, b in links:
        raw = len(vf[a]) + len(vf[b]) + 2 * len(ve[a]) * len(ve[b])
        if len(vt) + len(ee) + raw > _MAX_SHORT_TET_KEYS:
            raise ValueError("short_tet_contact_filter exceeded sparse key budget; inspect cage topology")
        vt.extend(int(a) * len(faces) + f for f in vf[b])
        vt.extend(int(b) * len(faces) + f for f in vf[a])
        for i in ve[a]:
            for j in ve[b]:
                if i != j:
                    ee.extend((i * len(edges) + j, j * len(edges) + i))

    return tuple(torch.tensor(keys, dtype=torch.long, device=geometry["rest"].device)
                 for keys in (vt, ee))


def _local_tet_cage_filter_keys(
    geometry,
    info: HybridDomainInfo,
    *,
    surface_rings: int,
    max_keys: int = 8_000_000,
):
    """Build strictly same-cage surface-ring VT/EE exclusion keys for tetrahedral cages.

    Invariants guaranteed by construction:
    - NEVER excludes any cloth-cloth pair.
    - NEVER excludes any cloth-cage pair.
    - NEVER excludes any inter-cage pair (cage_a != cage_b).
    - Only pairs surface primitives belonging to the exact same soft-body cage within
      ``surface_rings`` hops along that cage's boundary surface graph.
    """
    rings = int(surface_rings)
    if rings <= 0 or info.num_tet_boundary_faces == 0 or info.num_tet_boundary_edges == 0:
        return None
    if info.tet_cage_ids is None:
        raise ValueError("tet_self_filter_rings requires tet_cage_ids")

    nc = int(info.num_cloth_verts)
    ncf = int(info.num_cloth_faces)
    nce = int(info.num_cloth_edges)
    n_total = int(len(geometry["rest"]))
    nf_total = int(len(geometry["faces"]))
    ne_total = int(len(geometry["edges"]))

    tet_faces = geometry["faces"][ncf:].detach().cpu().numpy().astype(np.int64, copy=False)
    tet_edges = geometry["edges"][nce:].detach().cpu().numpy().astype(np.int64, copy=False)
    cages = info.tet_cage_ids.detach().cpu().numpy().astype(np.int64, copy=False)
    nf_tet = int(len(tet_faces))
    ne_tet = int(len(tet_edges))
    if nf_tet == 0 or ne_tet == 0:
        return None

    # Keep ONLY boundary edges whose two endpoints belong to the exact same cage
    ea, eb = tet_edges[:, 0], tet_edges[:, 1]
    same_cage_edge = (ea >= nc) & (eb >= nc) & (cages[ea - nc] == cages[eb - nc])
    if not np.any(same_cage_edge):
        return None
    se = tet_edges[same_cage_edge]

    # Collect unique tet surface vertices and compact to [0..ns_tet) for fast sparse math
    surf_v = np.unique(tet_faces.reshape(-1))
    surf_v = surf_v[surf_v >= nc]
    ns_tet = int(len(surf_v))
    if ns_tet == 0:
        return None
    v_to_local = np.full(n_total, -1, dtype=np.int64)
    v_to_local[surf_v] = np.arange(ns_tet, dtype=np.int64)

    u_loc = v_to_local[se[:, 0]]
    v_loc = v_to_local[se[:, 1]]
    valid_se = (u_loc >= 0) & (v_loc >= 0)
    u_loc = u_loc[valid_se]
    v_loc = v_loc[valid_se]

    if _sp_sparse is not None:
        ones_e = np.ones(len(u_loc), dtype=np.bool_)
        diag = np.arange(ns_tet, dtype=np.int64)
        adj = _sp_sparse.csr_matrix(
            (
                np.concatenate([ones_e, ones_e, np.ones(ns_tet, dtype=np.bool_)]),
                (
                    np.concatenate([u_loc, v_loc, diag]),
                    np.concatenate([v_loc, u_loc, diag]),
                ),
            ),
            shape=(ns_tet, ns_tet),
            dtype=np.bool_,
        )
        # Binary exponentiation: (I + A)^rings stays strictly within each cage's connected surface
        reach = _sp_sparse.eye(ns_tet, format="csr", dtype=np.bool_)
        base = adj
        rem = rings
        while rem > 0:
            if rem & 1:
                reach = (reach @ base).astype(np.bool_)
            rem >>= 1
            if rem > 0:
                base = (base @ base).astype(np.bool_)
        reach.sum_duplicates()

        # Vertex-to-tet-face incidence (ns_tet x nf_tet)
        f_vloc = v_to_local[tet_faces.reshape(-1)]
        f_ids = np.repeat(np.arange(nf_tet, dtype=np.int64), 3)
        vf = _sp_sparse.csr_matrix(
            (np.ones(len(f_ids), dtype=np.bool_), (f_vloc, f_ids)),
            shape=(ns_tet, nf_tet),
            dtype=np.bool_,
        )
        vt_mat = (reach @ vf).tocoo()
        if int(vt_mat.nnz) > max_keys:
            raise ValueError(f"tet_self_filter_rings VT keys ({vt_mat.nnz}) exceeded budget {max_keys}")
        vt_v_global = surf_v[vt_mat.row.astype(np.int64)]
        vt_f_global = vt_mat.col.astype(np.int64) + ncf
        vt_keys = np.unique(vt_v_global * nf_total + vt_f_global)

        # Vertex-to-tet-edge incidence (ns_tet x ne_tet)
        e_vloc = v_to_local[tet_edges.reshape(-1)]
        e_ids = np.repeat(np.arange(ne_tet, dtype=np.int64), 2)
        ve = _sp_sparse.csr_matrix(
            (np.ones(len(e_ids), dtype=np.bool_), (e_vloc, e_ids)),
            shape=(ns_tet, ne_tet),
            dtype=np.bool_,
        )
        ee_mat = (ve.T @ reach @ ve).tocoo()
        # Exclude diagonal (e_a == e_b); keep both (ea, eb) and (eb, ea) to match contact_filter_keys
        off_diag = ee_mat.row != ee_mat.col
        nnz_ee = int(np.count_nonzero(off_diag))
        if nnz_ee > max_keys:
            raise ValueError(f"tet_self_filter_rings EE keys ({nnz_ee}) exceeded budget {max_keys}")
        ea_global = ee_mat.row[off_diag].astype(np.int64) + nce
        eb_global = ee_mat.col[off_diag].astype(np.int64) + nce
        ee_keys = np.unique(ea_global * ne_total + eb_global)
    else:
        # Pure-Python bounded BFS fallback when scipy is unavailable
        adj_list: list[list[int]] = [[] for _ in range(ns_tet)]
        for a_i, b_i in zip(u_loc.tolist(), v_loc.tolist()):
            adj_list[a_i].append(b_i)
            adj_list[b_i].append(a_i)
        v_faces: list[list[int]] = [[] for _ in range(ns_tet)]
        for fi, tri in enumerate(tet_faces.tolist()):
            for gv in tri:
                lv = int(v_to_local[gv])
                if lv >= 0:
                    v_faces[lv].append(fi + ncf)
        v_edges: list[list[int]] = [[] for _ in range(ns_tet)]
        for ei, (ga, gb) in enumerate(tet_edges.tolist()):
            for gv in (ga, gb):
                lv = int(v_to_local[gv])
                if lv >= 0:
                    v_edges[lv].append(ei + nce)

        vt_list: list[int] = []
        ee_list: list[int] = []
        for s_loc in range(ns_tet):
            seen = {s_loc}
            frontier = {s_loc}
            for _ in range(rings):
                nxt: set[int] = set()
                for cur in frontier:
                    for nb in adj_list[cur]:
                        if nb not in seen:
                            seen.add(nb)
                            nxt.add(nb)
                frontier = nxt
                if not frontier:
                    break
            gv_s = int(surf_v[s_loc])
            f_hit: set[int] = set()
            e_hit: set[int] = set()
            for nb in seen:
                f_hit.update(v_faces[nb])
                e_hit.update(v_edges[nb])
            if len(vt_list) + len(f_hit) > max_keys:
                raise ValueError(f"tet_self_filter_rings VT keys exceeded budget {max_keys}")
            vt_list.extend(gv_s * nf_total + fg for fg in f_hit)
            for ea_g in v_edges[s_loc]:
                if len(ee_list) + len(e_hit) > max_keys:
                    raise ValueError(f"tet_self_filter_rings EE keys exceeded budget {max_keys}")
                ee_list.extend(ea_g * ne_total + eb_g for eb_g in e_hit if eb_g != ea_g)
        vt_keys = np.unique(np.asarray(vt_list, dtype=np.int64))
        ee_keys = np.unique(np.asarray(ee_list, dtype=np.int64))

    dev = geometry["rest"].device
    return (
        torch.as_tensor(vt_keys, dtype=torch.long, device=dev),
        torch.as_tensor(ee_keys, dtype=torch.long, device=dev),
    )


def _merge_short_tet_keys(vt, ee, extra):
    if extra is None:
        return vt, ee
    return tuple(torch.cat((base, more)).unique(sorted=True)
                 for base, more in zip((vt, ee), extra))


class HybridModelBuilder:
    """Build a unified NeDO ``Model`` for coupled ``[Cloth | Tet]`` simulation.

    Follows Opus-audited invariants:
    - Contiguous vertex block layout ``[V_cloth (0..Nc-1) | V_tet (Nc..N-1)]``.
    - Contiguous face layout ``[F_cloth (0..Ncf-1) | F_tet_boundary (Ncf..Nf-1)]``.
    - Cloth vertex mass computed from true triangle areas BEFORE applying per-face
      ``cloth_stretch_scale`` to ``face_area`` (P1-5).
    - Tet boundary faces zero out ``face_area = 0.0`` and set ``dm_inverse = eye(2)``
      matching upstream ``TetModelBuilder`` so ZERO custom Warp kernels are needed (P0-5).
    - ``graph_edges = cat([cloth_edges, tet_all_edges_offset])`` includes all cloth edges
      AND all tet edges so ``solver.py:74`` never drops cloth connectivity.
    - Contact filters are computed directly via ``contact_filter_keys`` on the merged
      mesh (P2-3, no manual offset remapping and no ``stitch_contact_filter_keys``).
    """

    def __init__(self, bundle: HybridModelBundle):
        self.bundle = bundle
        self._geometry = None
        self._filters: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.last_domain_info: HybridDomainInfo | None = None

    def build_with_info(
        self,
        cloth_material: Material | None = None,
        tet_material: TetMaterial | None = None,
        config: PhysicsConfig | None = None,
        *,
        filter_rings: int = 2,
        short_tet_contact_filter: bool = False,
        tet_self_filter_rings: int | None = None,
        global_friction: float | None = None,
    ) -> tuple[Model, HybridDomainInfo]:
        cloth_material = cloth_material or Material()
        tet_material = tet_material or TetMaterial()
        config = config or PhysicsConfig()

        if global_friction is not None:
            cloth_material = replace(cloth_material, friction=float(global_friction))
            tet_material = replace(tet_material, friction=float(global_friction))
        elif abs(cloth_material.friction - tet_material.friction) > 1e-7:
            warnings.warn(
                f"NeDO uses a single global friction scalar (P1-5): syncing tet_material.friction "
                f"({tet_material.friction}) to cloth_material.friction ({cloth_material.friction}).",
                stacklevel=2,
            )
            tet_material = replace(
                tet_material,
                friction=cloth_material.friction,
                cloth_friction=cloth_material.cloth_friction,
            )

        if self._geometry is None:
            self._geometry = self._build_geometry()

        (
            geometry,
            cloth_true_area,
            cloth_face_pairs,
            cloth_hinge_length,
            tet_vertex_volume,
            domain_info,
        ) = self._geometry

        if filter_rings not in self._filters:
            self._filters[filter_rings] = contact_filter_keys(
                geometry["faces"],
                geometry["edges"],
                len(geometry["rest"]),
                filter_rings,
            )
        base_vt, base_ee = self._filters[filter_rings]
        vt_filter, ee_filter = base_vt, base_ee
        # Do not cache radius-dependent additions in the shared topology cache.
        if not isinstance(short_tet_contact_filter, bool):
            raise ValueError("short_tet_contact_filter must be a boolean")
        extra = None
        added_counts = (0, 0)
        if short_tet_contact_filter and filter_rings >= 2:
            extra = _short_tet_keys(geometry, domain_info, config.cloth_contact_radius)
            vt_filter, ee_filter = _merge_short_tet_keys(base_vt, base_ee, extra)
            if extra is not None:
                added_counts = (int(len(vt_filter) - len(base_vt)), int(len(ee_filter) - len(base_ee)))
        if tet_self_filter_rings is not None and int(tet_self_filter_rings) > int(filter_rings):
            cage_extra = _local_tet_cage_filter_keys(
                geometry, domain_info, surface_rings=int(tet_self_filter_rings)
            )
            if cage_extra is not None:
                vt_filter, ee_filter = _merge_short_tet_keys(vt_filter, ee_filter, cage_extra)
                extra = (
                    cage_extra
                    if extra is None
                    else _merge_short_tet_keys(extra[0], extra[1], cage_extra)
                )
        if extra is not None or added_counts != (0, 0):
            domain_info = replace(domain_info, short_tet_keys=extra, short_tet_added_counts=added_counts)

        b = self.bundle
        device = b.device
        dtype = geometry["rest"].dtype
        nc = domain_info.num_cloth_verts
        nt = domain_info.num_tet_verts

        # 1. Cloth vertex mass from TRUE area (before stretch_scale, per P1-5).
        cloth_mass = torch.zeros(nc, dtype=dtype, device=device)
        if nc > 0 and len(b.cloth_faces) > 0:
            if b.cloth_density is not None:
                face_mass_third = cloth_true_area * b.cloth_density / 3.0
            else:
                face_mass_third = cloth_true_area * cloth_material.density / 3.0
            for corner in range(3):
                cloth_mass.index_add_(0, b.cloth_faces[:, corner], face_mass_third)

        # 2. Cloth bending weights (per-garment bending_ke if provided).
        if len(cloth_hinge_length) > 0:
            if b.cloth_bending_ke is not None:
                hinge_ke = 0.5 * (
                    b.cloth_bending_ke[cloth_face_pairs[:, 0]]
                    + b.cloth_bending_ke[cloth_face_pairs[:, 1]]
                )
                bending_weight = (hinge_ke * cloth_hinge_length).contiguous()
            else:
                bending_weight = (cloth_material.edge_ke * cloth_hinge_length).contiguous()
        else:
            bending_weight = torch.empty(0, dtype=dtype, device=device)

        # 3. Tet vertex mass (supports per-tet tet_density).
        tet_mass = torch.zeros(nt, dtype=dtype, device=device)
        if nt > 0 and len(b.tets) > 0:
            if b.tet_density is not None:
                tet_quarter = geometry["tet_volume"] * b.tet_density / 4.0
                for corner in range(4):
                    tet_mass.index_add_(0, b.tets[:, corner], tet_quarter)
            else:
                tet_mass = (tet_vertex_volume * tet_material.density).contiguous()

        vertex_mass = torch.cat((cloth_mass, tet_mass), dim=0).contiguous()

        has_tets = nt > 0 and len(b.tets) > 0
        stiffness_scale = None
        if has_tets and b.tet_stiffness_scale is not None:
            stiffness_scale = b.tet_stiffness_scale.to(device=device, dtype=dtype).contiguous()

        model = Model(
            rest=geometry["rest"],
            faces=geometry["faces"],
            edges=geometry["edges"],
            bending_indices=geometry["bending_indices"],
            bending_weight=bending_weight,
            dm_inverse=geometry["dm_inverse"],
            face_area=geometry["face_area"],
            vertex_mass=vertex_mass,
            rest_edge_length=geometry["rest_edge_length"],
            pinned=geometry["pinned"],
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            material=cloth_material,
            config=config,
            tets=geometry["tets"] if has_tets else None,
            tet_dm_inverse=geometry["tet_dm_inverse"] if has_tets else None,
            tet_volume=geometry["tet_volume"] if has_tets else None,
            tet_stiffness_scale=stiffness_scale,
            tet_material=tet_material if has_tets else None,
            face_tet_ids=geometry["face_tet_ids"] if has_tets else None,
            graph_edges=geometry["graph_edges"],
        )
        # Non-invasive metadata tag for HybridSolver (ignored safely by dataclasses.replace).
        model.hybrid_info = domain_info
        if extra is not None:
            # Seam changes rebuild the detector from this base model.
            model._short_tet_keys = extra
        self.last_domain_info = domain_info
        return model, domain_info

    def build(
        self,
        cloth_material: Material | None = None,
        tet_material: TetMaterial | None = None,
        config: PhysicsConfig | None = None,
        *,
        filter_rings: int = 2,
        short_tet_contact_filter: bool = False,
        tet_self_filter_rings: int | None = None,
        global_friction: float | None = None,
    ) -> Model:
        model, _ = self.build_with_info(
            cloth_material=cloth_material,
            tet_material=tet_material,
            config=config,
            filter_rings=filter_rings,
            short_tet_contact_filter=short_tet_contact_filter,
            tet_self_filter_rings=tet_self_filter_rings,
            global_friction=global_friction,
        )
        return model

    def _build_geometry(self):
        b = self.bundle
        device = b.device
        dtype = b.cloth_rest.dtype
        nc = b.num_cloth_verts
        nt = b.num_tet_verts
        n_total = nc + nt

        if n_total == 0:
            raise ValueError("HybridModelBundle must contain at least one cloth or tet vertex")

        # --- Cloth domain [0, Nc) ---
        if nc > 0 and len(b.cloth_faces) > 0:
            cloth_rest = b.cloth_rest.detach().clone()
            cloth_faces = b.cloth_faces.detach().clone()
            triangles = cloth_rest[cloth_faces]
            first = triangles[:, 1] - triangles[:, 0]
            second = triangles[:, 2] - triangles[:, 0]
            cross = torch.cross(first, second, dim=-1)
            cloth_true_area = 0.5 * cross.norm(dim=-1)
            if (cloth_true_area <= 1e-12).any():
                raise ValueError("cloth rest triangles must have positive area (> 1e-12)")

            basis0 = F.normalize(first, dim=-1)
            basis1 = F.normalize(torch.cross(F.normalize(cross, dim=-1), basis0, dim=-1), dim=-1)
            dm = torch.stack((basis0, basis1), dim=-2) @ torch.stack((first, second), dim=-1)
            cloth_dm_inverse = torch.linalg.inv(dm.double()).to(dtype).contiguous()

            if b.cloth_stretch_scale is not None:
                cloth_face_area = (cloth_true_area * b.cloth_stretch_scale).contiguous()
            else:
                cloth_face_area = cloth_true_area.contiguous()

            cloth_edges, cloth_face_pairs, shared_edges = mesh_topology(cloth_faces)
            if len(cloth_face_pairs) > 0:
                hinge_faces = cloth_faces[cloth_face_pairs]
                opposite = hinge_faces[
                    (hinge_faces != shared_edges[:, None, :1]) & (hinge_faces != shared_edges[:, None, 1:])
                ].reshape(-1, 2)
                bending_indices = torch.cat((opposite, shared_edges), dim=-1).contiguous()
                cloth_hinge_length = (cloth_rest[shared_edges[:, 1]] - cloth_rest[shared_edges[:, 0]]).norm(dim=-1)
            else:
                bending_indices = torch.empty((0, 4), dtype=torch.long, device=device)
                cloth_hinge_length = torch.empty(0, dtype=dtype, device=device)
        else:
            cloth_rest = b.cloth_rest.detach().clone()
            cloth_faces = torch.empty((0, 3), dtype=torch.long, device=device)
            cloth_true_area = torch.empty(0, dtype=dtype, device=device)
            cloth_face_area = torch.empty(0, dtype=dtype, device=device)
            cloth_dm_inverse = torch.empty((0, 2, 2), dtype=dtype, device=device)
            cloth_edges = torch.empty((0, 2), dtype=torch.long, device=device)
            cloth_face_pairs = torch.empty((0, 2), dtype=torch.long, device=device)
            bending_indices = torch.empty((0, 4), dtype=torch.long, device=device)
            cloth_hinge_length = torch.empty(0, dtype=dtype, device=device)

        # --- Tet domain [Nc, Nc + Nt) ---
        if nt > 0 and len(b.tets) > 0:
            tet_rest = b.tet_rest.detach().clone()
            tets_local = b.tets.detach().clone()
            corners = tet_rest[tets_local]
            dm_tet = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
            tet_volume = torch.linalg.det(dm_tet.double()).to(dtype) / 6.0
            if (tet_volume <= 0).any():
                raise ValueError("rest tetrahedra must have strictly positive volume")

            tet_vertex_volume = torch.zeros(nt, dtype=dtype, device=device)
            for corner in range(4):
                tet_vertex_volume.index_add_(0, tets_local[:, corner], tet_volume / 4.0)
            if (tet_vertex_volume <= 0).any():
                raise ValueError("every tet vertex must belong to at least one tetrahedron")

            # Boundary triangles belong to a single tet; outward winding matches TetModelBuilder.
            all_tet_faces = tets_local[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
            _, inverse, counts = all_tet_faces.sort(dim=1).values.unique(
                dim=0, return_inverse=True, return_counts=True,
            )
            boundary = counts[inverse] == 1
            tet_boundary_faces_local = all_tet_faces[boundary]
            tet_face_tet_ids = torch.arange(len(tets_local), device=device).repeat_interleave(4)[boundary]

            tet_boundary_faces = (tet_boundary_faces_local + nc).contiguous()
            tet_boundary_edges = (_unique_edges(tet_boundary_faces_local) + nc).contiguous()
            tet_all_edges = (_unique_edges(tets_local) + nc).contiguous()
            tets_global = (tets_local + nc).contiguous()
            tet_dm_inverse_3d = torch.linalg.inv(dm_tet.double()).to(dtype).contiguous()

            # Zero face_area + eye(2) dm_inverse disables cloth stretching on tet skin (P0-5).
            tet_surface_dm_inverse = (
                torch.eye(2, dtype=dtype, device=device).expand(len(tet_boundary_faces), 2, 2).contiguous()
            )
            tet_surface_area = torch.zeros(len(tet_boundary_faces), dtype=dtype, device=device)
        else:
            tet_rest = b.tet_rest.detach().clone()
            tet_vertex_volume = torch.empty(0, dtype=dtype, device=device)
            tet_boundary_faces = torch.empty((0, 3), dtype=torch.long, device=device)
            tet_face_tet_ids = torch.empty(0, dtype=torch.long, device=device)
            tet_boundary_edges = torch.empty((0, 2), dtype=torch.long, device=device)
            tet_all_edges = torch.empty((0, 2), dtype=torch.long, device=device)
            tets_global = torch.empty((0, 4), dtype=torch.long, device=device)
            tet_dm_inverse_3d = torch.empty((0, 3, 3), dtype=dtype, device=device)
            tet_volume = torch.empty(0, dtype=dtype, device=device)
            tet_surface_dm_inverse = torch.empty((0, 2, 2), dtype=dtype, device=device)
            tet_surface_area = torch.empty(0, dtype=dtype, device=device)

        rest = torch.cat((cloth_rest, tet_rest), dim=0).contiguous()
        faces = torch.cat((cloth_faces, tet_boundary_faces), dim=0).contiguous()
        edges = torch.cat((cloth_edges, tet_boundary_edges), dim=0).contiguous()
        graph_edges = torch.cat((cloth_edges, tet_all_edges), dim=0).contiguous()
        dm_inverse = torch.cat((cloth_dm_inverse, tet_surface_dm_inverse), dim=0).contiguous()
        face_area = torch.cat((cloth_face_area, tet_surface_area), dim=0).contiguous()
        rest_edge_length = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1).contiguous()

        # Guard: every cloth vertex referenced by cloth_faces must have degree >= 2 in graph_edges
        # (prevents solver.py:74 from ever missing cloth edges when graph_edges is provided).
        if len(cloth_faces) > 0:
            deg = torch.zeros(n_total, dtype=torch.long, device=device)
            deg.index_add_(0, graph_edges[:, 0], torch.ones(len(graph_edges), dtype=torch.long, device=device))
            deg.index_add_(0, graph_edges[:, 1], torch.ones(len(graph_edges), dtype=torch.long, device=device))
            cloth_used = cloth_faces.unique()
            if (deg[cloth_used] < 2).any():
                raise ValueError("Every active cloth vertex must have degree >= 2 in graph_edges")

        if b.pin_mask is None:
            pinned = torch.zeros(n_total, dtype=torch.bool, device=device)
        else:
            pinned = b.pin_mask.to(device=device, dtype=torch.bool).clone()

        if len(tet_face_tet_ids) > 0:
            cloth_face_tet_ids = torch.full((len(cloth_faces),), -1, dtype=torch.long, device=device)
            face_tet_ids = torch.cat((cloth_face_tet_ids, tet_face_tet_ids), dim=0).contiguous()
        else:
            face_tet_ids = torch.empty(0, dtype=torch.long, device=device)

        domain_info = HybridDomainInfo(
            num_cloth_verts=nc,
            num_tet_verts=nt,
            num_cloth_faces=len(cloth_faces),
            num_tet_boundary_faces=len(tet_boundary_faces),
            num_cloth_edges=len(cloth_edges),
            num_tet_boundary_edges=len(tet_boundary_edges),
            num_tet_all_edges=len(tet_all_edges),
            cloth_edges=cloth_edges,
            tet_graph_edges=tet_all_edges,
            tet_cage_ids=b.tet_cage_ids,
        )

        geometry = {
            "rest": rest,
            "faces": faces,
            "edges": edges,
            "bending_indices": bending_indices,
            "dm_inverse": dm_inverse,
            "face_area": face_area,
            "rest_edge_length": rest_edge_length,
            "pinned": pinned,
            "tets": tets_global,
            "tet_dm_inverse": tet_dm_inverse_3d,
            "tet_volume": tet_volume,
            "face_tet_ids": face_tet_ids,
            "graph_edges": graph_edges,
        }
        return (
            geometry,
            cloth_true_area,
            cloth_face_pairs,
            cloth_hinge_length,
            tet_vertex_volume,
            domain_info,
        )

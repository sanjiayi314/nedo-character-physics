"""NeDO hybrid soft-body + cloth coupled solver and geometry/I/O utilities.

Importing ``nedo_hybrid`` requires only NumPy and the Python standard library;
PyTorch, CUDA, Warp, and Triton are never imported eagerly at package load time.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .coords import (
    BL_TO_NEDO_MATRIX,
    NEDO_TO_BL_MATRIX,
    bl_to_nedo,
    local_to_world_frames,
    nedo_to_bl,
    nedo_world_to_bl_local_frames,
    world_to_local_frames,
)
from .manifest import (
    CONFIG_JSON_KEY,
    MANIFEST_FILENAME,
    load_job_npz,
    save_job_npz,
    sha256_file,
    validate_safe_job_id,
    verify_manifest,
    write_manifest,
)
from .pc2 import (
    PC2_HEADER_SIZE,
    PC2_MAGIC,
    PC2_VERSION,
    read_pc2,
    write_pc2,
)
from .sanitizer import (
    SanitizeResult,
    check_character_height,
    check_cloth_body_clearance,
    restore_orig_cloth_frames,
    sanitize_cloth_mesh,
)
from .tet_builder import (
    TetBuildResult,
    apply_barycentric_skinning,
    build_soft_body_tets,
    check_tet_quality,
    compute_barycentric_skinning,
    compute_body_attachments,
    ensure_positive_tet_volumes,
    evaluate_attachment_targets,
    extract_tet_boundary_faces,
    tetrahedralize_cage,
)

# Lazy re-exports for solver-core modules (keeps CPU/NumPy-only imports clean).
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "HybridModelBundle": (".hybrid_model", "HybridModelBundle"),
    "HybridModelBuilder": (".hybrid_model", "HybridModelBuilder"),
    "reorder_hybrid": (".hybrid_model", "reorder_hybrid"),
    "DualDomainOptimizer": (".hybrid_solver", "DualDomainOptimizer"),
    "HybridSolver": (".hybrid_solver", "HybridSolver"),
    "count_domain_intersections": (".hybrid_solver", "count_domain_intersections"),
    "run_job_dir": (".runner", "run_job_dir"),
}

__all__ = [
    # coords
    "BL_TO_NEDO_MATRIX",
    "NEDO_TO_BL_MATRIX",
    "bl_to_nedo",
    "nedo_to_bl",
    "world_to_local_frames",
    "local_to_world_frames",
    "nedo_world_to_bl_local_frames",
    # pc2
    "PC2_MAGIC",
    "PC2_HEADER_SIZE",
    "PC2_VERSION",
    "write_pc2",
    "read_pc2",
    # manifest
    "MANIFEST_FILENAME",
    "CONFIG_JSON_KEY",
    "sha256_file",
    "validate_safe_job_id",
    "write_manifest",
    "verify_manifest",
    "save_job_npz",
    "load_job_npz",
    # sanitizer
    "SanitizeResult",
    "sanitize_cloth_mesh",
    "restore_orig_cloth_frames",
    "check_character_height",
    "check_cloth_body_clearance",
    # tet_builder
    "TetBuildResult",
    "ensure_positive_tet_volumes",
    "extract_tet_boundary_faces",
    "check_tet_quality",
    "tetrahedralize_cage",
    "compute_barycentric_skinning",
    "apply_barycentric_skinning",
    "compute_body_attachments",
    "evaluate_attachment_targets",
    "build_soft_body_tets",
    # lazy solver-core re-exports
    "HybridModelBundle",
    "HybridModelBuilder",
    "reorder_hybrid",
    "DualDomainOptimizer",
    "HybridSolver",
    "count_domain_intersections",
    "run_job_dir",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = import_module(mod_name, __name__)
    return getattr(module, attr_name)

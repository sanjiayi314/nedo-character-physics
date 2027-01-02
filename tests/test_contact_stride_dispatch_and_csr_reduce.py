# SPDX-License-Identifier: Apache-2.0
"""Tests for bounded dynamic-stride pair dispatch and GPU-gated per-vertex CSR contact reduction."""
from __future__ import annotations

import ctypes as C
import importlib.util
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_native_opencl_async_transfers import _adapter, _load_runtime, _make_epoch_spec

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "amd_opencl" / "runtime"
F = np.dtype("<f4")
I = np.dtype("<i4")
U = np.dtype("<u4")


# ---------------------------------------------------------------------------
# Compiled C11 harness executing the exact OpenCL 1.2 .cl kernel bodies
# with -ffp-contract=off for bit-exact FP32 (0 ULP) verification.
# ---------------------------------------------------------------------------

_OCL_CPP_SHIM = r"""
#include <cmath>
#include <cstdint>
#include <cstddef>

#define __kernel
#define __global
typedef unsigned int uint;
typedef uint64_t ocl_ulong;
#define ulong ocl_ulong

struct float3 {
    float x, y, z;
    float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

static inline float3 operator+(float3 a, float3 b) { return float3{a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline float3 operator-(float3 a, float3 b) { return float3{a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline float3 operator*(float s, float3 a) { return float3{s * a.x, s * a.y, s * a.z}; }
static inline float3 operator*(float3 a, float s) { return float3{a.x * s, a.y * s, a.z * s}; }
static inline float3 operator/(float3 a, float s) { return float3{a.x / s, a.y / s, a.z / s}; }

static size_t _ocl_gid = 0;
static size_t _ocl_gsize = 1;
static inline size_t get_global_id(uint dim) { (void)dim; return _ocl_gid; }
static inline size_t get_global_size(uint dim) { (void)dim; return _ocl_gsize; }
static inline int atomic_inc(volatile int *p) { int old = *p; *p = old + 1; return old; }
static inline int atomic_or(volatile int *p, int v) { int old = *p; *p = old | v; return old; }
static inline uint atomic_or(volatile uint *p, uint v) { uint old = *p; *p = old | v; return old; }

static inline float _cl_sqrt(float x) { return std::sqrt(x); }
static inline float _cl_fabs(float x) { return std::fabs(x); }
static inline float _cl_fmin(float a, float b) { return std::fmin(a, b); }
static inline float _cl_fmax(float a, float b) { return std::fmax(a, b); }
static inline float _cl_fma(float a, float b, float c) { return std::fma(a, b, c); }
static inline int _cl_isfinite(float a) { return std::isfinite(a) ? 1 : 0; }
#define sqrt _cl_sqrt
#define fabs _cl_fabs
#define fmin _cl_fmin
#define fmax _cl_fmax
#define fma _cl_fma
#define isfinite _cl_isfinite
"""

_HARNESS_WRAPPERS = r"""
extern "C" {

void run_bp_csr_build(
    size_t nverts, size_t unzip_lanes,
    const int *gate, const int *fault, const int *counts,
    int nfaces, int nedges,
    const int *faces, const int *edges,
    const int *v_ids, const int *f_ids, const int *e_a, const int *e_b,
    int *vt_deg, int *ee_deg, int *vt_off, int *ee_off,
    int *vt_slots, int *ee_slots,
    int reverse_scatter_order)
{
    _ocl_gsize = nverts;
    for (size_t g = 0; g < nverts; ++g) {
        _ocl_gid = g;
        bp_csr_zero_deg(gate, fault, (int)nverts, vt_deg, ee_deg);
    }
    _ocl_gsize = unzip_lanes;
    for (size_t g = 0; g < unzip_lanes; ++g) {
        _ocl_gid = g;
        bp_csr_count_deg(gate, fault, counts, (int)nverts, nfaces, nedges,
                         faces, edges, v_ids, f_ids, e_a, e_b, vt_deg, ee_deg);
    }
    _ocl_gsize = 2;
    for (size_t g = 0; g < 2; ++g) {
        _ocl_gid = g;
        bp_csr_prefix(gate, fault, (int)nverts, vt_deg, ee_deg, vt_off, ee_off);
    }
    _ocl_gsize = unzip_lanes;
    for (size_t idx = 0; idx < unzip_lanes; ++idx) {
        // Deliberately scatter in reverse lane order when requested to simulate
        // arbitrary GPU atomic scheduling and prove bp_csr_sort restores exact order.
        _ocl_gid = reverse_scatter_order ? (unzip_lanes - 1 - idx) : idx;
        bp_csr_scatter(gate, fault, counts, (int)nverts, nfaces, nedges,
                       faces, edges, v_ids, f_ids, e_a, e_b,
                       vt_deg, ee_deg, vt_slots, ee_slots);
    }
    _ocl_gsize = nverts;
    for (size_t g = 0; g < nverts; ++g) {
        _ocl_gid = g;
        bp_csr_sort(gate, fault, (int)nverts, vt_off, vt_slots, ee_off, ee_slots);
    }
}

void run_contact_stage(
    size_t nverts, size_t nfaces, size_t nedges,
    size_t vt_clear_lanes, size_t ee_clear_lanes,
    size_t vt_pair_lanes, size_t ee_pair_lanes,
    const float *x, const float *prev,
    const int *faces, const int *edges,
    const int *v_ids, const int *f_ids, const int *e_a, const int *e_b,
    const int *counts, int vt_cap, int ee_cap,
    float radius, float stiffness, float mu, float eps, float edge_eps,
    float *vt_spheres, float *ee_spheres,
    float *vt_slots, float *ee_slots,
    unsigned int *vt_bits, unsigned int *vt_groups,
    unsigned int *ee_bits, unsigned int *ee_groups,
    const int *vt_csr_off, const int *vt_csr_slots,
    const int *ee_csr_off, const int *ee_csr_slots,
    int use_gather,
    int *fault, float *grad)
{
    _ocl_gsize = vt_clear_lanes;
    for (size_t g = 0; g < vt_clear_lanes; ++g) {
        _ocl_gid = g;
        vt_grad_clear(counts, vt_cap, ee_cap, vt_bits, vt_groups, fault);
    }
    _ocl_gsize = ee_clear_lanes;
    for (size_t g = 0; g < ee_clear_lanes; ++g) {
        _ocl_gid = g;
        ee_grad_clear(counts, vt_cap, ee_cap, ee_bits, ee_groups, fault);
    }
    _ocl_gsize = nfaces;
    for (size_t g = 0; g < nfaces; ++g) {
        _ocl_gid = g;
        vt_grad_spheres(x, faces, (int)nfaces, (int)nverts, vt_spheres, fault);
    }
    _ocl_gsize = vt_pair_lanes;
    for (size_t g = 0; g < vt_pair_lanes; ++g) {
        _ocl_gid = g;
        vt_grad_pair_terms(x, prev, faces, vt_spheres, v_ids, f_ids,
                           counts, vt_cap, ee_cap, (int)nfaces, (int)nverts,
                           radius, stiffness, mu, eps, vt_slots, vt_bits, vt_groups, fault);
    }
    _ocl_gsize = nedges;
    for (size_t g = 0; g < nedges; ++g) {
        _ocl_gid = g;
        ee_grad_spheres(x, edges, (int)nedges, (int)nverts, ee_spheres, fault);
    }
    _ocl_gsize = ee_pair_lanes;
    for (size_t g = 0; g < ee_pair_lanes; ++g) {
        _ocl_gid = g;
        ee_grad_pair_terms(x, prev, edges, ee_spheres, e_a, e_b,
                           counts, vt_cap, ee_cap, (int)nedges, (int)nverts,
                           radius, stiffness, mu, eps, edge_eps, ee_slots, ee_bits, ee_groups, fault);
    }
    if (use_gather) {
        _ocl_gsize = nverts;
        for (size_t g = 0; g < nverts; ++g) {
            _ocl_gid = g;
            vt_grad_gather_ordered(vt_csr_off, vt_csr_slots, counts, vt_cap, ee_cap,
                                   (int)nverts, vt_slots, vt_bits, fault, grad);
        }
        for (size_t g = 0; g < nverts; ++g) {
            _ocl_gid = g;
            ee_grad_gather_ordered(ee_csr_off, ee_csr_slots, counts, vt_cap, ee_cap,
                                   (int)nverts, ee_slots, ee_bits, fault, grad);
        }
    } else {
        _ocl_gsize = 1;
        _ocl_gid = 0;
        vt_grad_reduce_ordered(faces, v_ids, f_ids, counts, vt_cap, ee_cap,
                               vt_slots, vt_bits, vt_groups, fault, grad);
        ee_grad_reduce_ordered(edges, e_a, e_b, counts, vt_cap, ee_cap,
                               ee_slots, ee_bits, ee_groups, fault, grad);
    }
}

} // extern "C"
"""


@pytest.fixture(scope="module")
def compiled_kernel_harness(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("No C++ compiler available for compiled OpenCL kernel harness")
    tmp = tmp_path_factory.mktemp("ocl_harness")
    unzip_src = (RUNTIME / "broadphase_port" / "resident_catalog_unzip.cl").read_text("utf-8")
    ee_src = (RUNTIME / "contact_grad_port" / "ee_contact_gradient.cl").read_text("utf-8")
    vt_src = (RUNTIME / "contact_grad_port" / "vt_contact_gradient.cl").read_text("utf-8")
    # Strip OpenCL-only pragma lines before C++ compilation; enforce -ffp-contract=off via compiler flag.
    def clean(s: str) -> str:
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("#pragma OPENCL")]
        return "\n".join(lines).replace("(float3){", "float3{")
    cpp_src = "\n".join([_OCL_CPP_SHIM, clean(unzip_src), clean(ee_src), clean(vt_src), _HARNESS_WRAPPERS])
    cpp_file = tmp / "harness.cpp"
    so_file = tmp / "harness.so"
    cpp_file.write_text(cpp_src, encoding="utf-8")
    res = subprocess.run(
        [compiler, "-O2", "-shared", "-fPIC", "-ffp-contract=off", "-std=c++17",
         str(cpp_file), "-o", str(so_file), "-lm"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    return C.CDLL(str(so_file))


def _ptr(arr: np.ndarray, ctype):
    return arr.ctypes.data_as(C.POINTER(ctype))


def _run_csr_and_compare(
    lib,
    *,
    x: np.ndarray,
    prev: np.ndarray,
    grad_init: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    v_ids: np.ndarray,
    f_ids: np.ndarray,
    e_a: np.ndarray,
    e_b: np.ndarray,
    vt_cap: int,
    ee_cap: int,
    vt_pair_lanes: int,
    ee_pair_lanes: int,
    unzip_lanes: int = 128,
    radius: float = 0.08,
    stiffness: float = 500.0,
    mu: float = 0.3,
    eps: float = 1e-3,
    edge_eps: float = 1e-5,
    reverse_scatter: int = 1,
    gate_val: int = 1,
    fault_init: int = 0,
):
    nverts = len(x)
    nfaces = len(faces)
    nedges = len(edges)
    vt_count = len(v_ids)
    ee_count = len(e_a)

    gate = np.array([gate_val], dtype=I)
    bp_fault = np.array([0], dtype=I)
    counts = np.array([vt_count, ee_count], dtype=I)

    vt_deg = np.zeros(nverts, dtype=I)
    ee_deg = np.zeros(nverts, dtype=I)
    vt_off = np.zeros(nverts + 1, dtype=I)
    ee_off = np.zeros(nverts + 1, dtype=I)
    vt_csr_slots = np.zeros(max(1, 4 * vt_cap), dtype=I)
    ee_csr_slots = np.zeros(max(1, 4 * ee_cap), dtype=I)

    lib.run_bp_csr_build(
        C.c_size_t(nverts), C.c_size_t(unzip_lanes),
        _ptr(gate, C.c_int32), _ptr(bp_fault, C.c_int32), _ptr(counts, C.c_int32),
        C.c_int32(nfaces), C.c_int32(nedges),
        _ptr(faces, C.c_int32), _ptr(edges, C.c_int32),
        _ptr(v_ids, C.c_int32), _ptr(f_ids, C.c_int32),
        _ptr(e_a, C.c_int32), _ptr(e_b, C.c_int32),
        _ptr(vt_deg, C.c_int32), _ptr(ee_deg, C.c_int32),
        _ptr(vt_off, C.c_int32), _ptr(ee_off, C.c_int32),
        _ptr(vt_csr_slots, C.c_int32), _ptr(ee_csr_slots, C.c_int32),
        C.c_int32(reverse_scatter),
    )

    def run_one(use_gather: int, vt_pl: int, ee_pl: int):
        vt_sph = np.zeros((nfaces, 4), dtype=F)
        ee_sph = np.zeros((nedges, 4), dtype=F)
        vt_sl = np.zeros((max(1, vt_cap) * 4, 3), dtype=F)
        ee_sl = np.zeros((max(1, ee_cap) * 4, 3), dtype=F)
        vt_b = np.full(max(1, (vt_cap + 31) // 32), 0xFFFFFFFF, dtype=U)
        vt_g = np.full(max(1, (vt_cap + 1023) // 1024), 0xFFFFFFFF, dtype=U)
        ee_b = np.full(max(1, (ee_cap + 31) // 32), 0xFFFFFFFF, dtype=U)
        ee_g = np.full(max(1, (ee_cap + 1023) // 1024), 0xFFFFFFFF, dtype=U)
        fault = np.array([fault_init], dtype=I)
        grad = grad_init.copy()

        vt_cl = max(1, min((vt_cap + 31) // 32, (vt_pl + 31) // 32))
        ee_cl = max(1, min((ee_cap + 31) // 32, (ee_pl + 31) // 32))
        lib.run_contact_stage(
            C.c_size_t(nverts), C.c_size_t(nfaces), C.c_size_t(nedges),
            C.c_size_t(vt_cl), C.c_size_t(ee_cl),
            C.c_size_t(vt_pl), C.c_size_t(ee_pl),
            _ptr(x, C.c_float), _ptr(prev, C.c_float),
            _ptr(faces, C.c_int32), _ptr(edges, C.c_int32),
            _ptr(v_ids, C.c_int32), _ptr(f_ids, C.c_int32),
            _ptr(e_a, C.c_int32), _ptr(e_b, C.c_int32),
            _ptr(counts, C.c_int32), C.c_int32(vt_cap), C.c_int32(ee_cap),
            C.c_float(radius), C.c_float(stiffness), C.c_float(mu),
            C.c_float(eps), C.c_float(edge_eps),
            _ptr(vt_sph, C.c_float), _ptr(ee_sph, C.c_float),
            _ptr(vt_sl, C.c_float), _ptr(ee_sl, C.c_float),
            _ptr(vt_b, C.c_uint32), _ptr(vt_g, C.c_uint32),
            _ptr(ee_b, C.c_uint32), _ptr(ee_g, C.c_uint32),
            _ptr(vt_off, C.c_int32), _ptr(vt_csr_slots, C.c_int32),
            _ptr(ee_off, C.c_int32), _ptr(ee_csr_slots, C.c_int32),
            C.c_int32(use_gather),
            _ptr(fault, C.c_int32), _ptr(grad, C.c_float),
        )
        return grad, int(fault[0]), vt_off, vt_csr_slots, ee_off, ee_csr_slots

    ref_grad, ref_fault, *_ = run_one(0, max(1, vt_cap), max(1, ee_cap))
    new_grad, new_fault, vt_off, vt_csr_slots, ee_off, ee_csr_slots = run_one(1, vt_pair_lanes, ee_pair_lanes)
    return ref_grad, ref_fault, new_grad, new_fault, (vt_off, vt_csr_slots, ee_off, ee_csr_slots)


def test_opencl_12_syntax_all_modified_and_generated_kernels():
    clang = shutil.which("clang")
    if clang is None:
        pytest.skip("clang not installed")
    # 1. Broadphase core + unzip/CSR
    res = subprocess.run(
        [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only",
         "-include", str(RUNTIME / "broadphase_port" / "ordered_broadphase.cl"),
         str(RUNTIME / "broadphase_port" / "resident_catalog_unzip.cl")],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    # 2. Contact gradient EE + VT
    res = subprocess.run(
        [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only",
         "-include", str(RUNTIME / "contact_grad_port" / "ee_contact_gradient.cl"),
         str(RUNTIME / "contact_grad_port" / "vt_contact_gradient.cl")],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    # 3. Generated DAT kernels (both plain and overlap modes)
    spec = importlib.util.spec_from_file_location("_test_dat_cl", RUNTIME / "resident_host" / "native_dat.py")
    dat_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dat_mod)
    for overlap in (False, True):
        for label, src in zip(("vt", "ee", "proj"), dat_mod.make_dat_source(overlap=overlap)):
            res = subprocess.run(
                [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", "-"],
                input=src, capture_output=True,
            )
            assert res.returncode == 0, (overlap, label, res.stderr.decode())


def test_bit_exact_csr_gather_and_grid_stride_vs_single_thread_reference(compiled_kernel_harness):
    """0-ULP FP32 bitwise identity across dense VT+EE contacts, high-degree vertices (>32),
    degenerate corners, inactive pairs, untouched -0.0f vertices, and grid-stride under-dispatch."""
    rng = np.random.default_rng(20270101)
    nverts = 180
    nfaces = 120
    nedges = 160
    # Dense cluster so many VT and EE pairs are active, plus some far-away vertices untouched.
    x = rng.uniform(-0.06, 0.06, (nverts, 3)).astype(F)
    x[-10:] += np.float32(5.0)  # untouched vertices
    prev = (x + rng.uniform(-0.01, 0.01, (nverts, 3))).astype(F)

    faces = rng.integers(0, nverts - 10, (nfaces, 3), dtype=I)
    # Include a degenerate face with repeated vertex index to verify corner ordering (0,1,2,3)
    faces[0] = np.array([3, 7, 7], dtype=I)
    edges = rng.integers(0, nverts - 10, (nedges, 2), dtype=I)
    edges[0] = np.array([5, 5], dtype=I)

    # Create dense VT/EE catalogs including a high-degree hub vertex (v=0) > 64 to exercise heapsort
    vt_n = 2400
    ee_n = 2600
    v_ids = rng.integers(0, nverts - 10, vt_n, dtype=I)
    v_ids[:90] = 0  # guarantee degree >= 90 (> 32 threshold -> heapsort)
    f_ids = rng.integers(0, nfaces, vt_n, dtype=I)
    e_a = rng.integers(0, nedges - 1, ee_n, dtype=I)
    e_b = rng.integers(0, nedges, ee_n, dtype=I)
    # Keep canonical ordering e_a < e_b where possible
    swap = e_a > e_b
    e_a[swap], e_b[swap] = e_b[swap], e_a[swap]
    e_b = np.where(e_a == e_b, np.minimum(e_b + 1, nedges - 1), e_b).astype(I)

    grad_init = rng.uniform(-2.0, 2.0, (nverts, 3)).astype(F)
    # Put explicit -0.0f on untouched vertices to verify gather does not clobber untouched rows
    grad_init[-10:] = np.float32(-0.0)

    # Use small grid-stride lane counts (256 << 2400/2600) to simulate mid-substep count spike!
    ref_grad, ref_fault, new_grad, new_fault, (vt_off, vt_slots, ee_off, ee_slots) = _run_csr_and_compare(
        compiled_kernel_harness,
        x=x, prev=prev, grad_init=grad_init,
        faces=faces, edges=edges,
        v_ids=v_ids, f_ids=f_ids, e_a=e_a, e_b=e_b,
        vt_cap=4096, ee_cap=4096,
        vt_pair_lanes=256, ee_pair_lanes=256,
        unzip_lanes=128, reverse_scatter=1,
    )
    assert ref_fault == 0 and new_fault == 0
    # Verify non-trivial contact gradients were actually accumulated
    assert not np.array_equal(ref_grad.view(U), grad_init.view(U))
    # Strict 0-ULP bitwise FP32 equality (including exact signed zeros on untouched vertices!)
    np.testing.assert_array_equal(new_grad.view(U), ref_grad.view(U))
    # Verify heapsort was actually exercised (vertex 0 degree > 32) and every CSR slice is sorted ascending
    assert int(vt_off[1] - vt_off[0]) >= 90
    for off, slots in ((vt_off, vt_slots), (ee_off, ee_slots)):
        for v in range(nverts):
            s = slots[off[v]:off[v + 1]]
            assert np.all(s[:-1] < s[1:]), f"Unsorted or duplicate CSR slice at vertex {v}"


def test_sticky_fault_all_or_nothing_prevents_grad_mutation(compiled_kernel_harness):
    """If EE pair_terms faults, neither VT nor EE gather may mutate grad."""
    rng = np.random.default_rng(42)
    nverts = 32
    x = rng.uniform(-0.02, 0.02, (nverts, 3)).astype(F)
    prev = x.copy()
    faces = rng.integers(0, nverts, (16, 3), dtype=I)
    edges = rng.integers(0, nverts, (16, 2), dtype=I)
    v_ids = np.array([0, 1, 2, 3], dtype=I)
    f_ids = np.array([0, 1, 2, 3], dtype=I)
    # Inject an out-of-range edge index in EE to trigger EG_INDEX fault
    e_a = np.array([0, 999], dtype=I)
    e_b = np.array([1, 2], dtype=I)
    grad_init = rng.uniform(-1.0, 1.0, (nverts, 3)).astype(F)

    ref_grad, ref_fault, new_grad, new_fault, _ = _run_csr_and_compare(
        compiled_kernel_harness,
        x=x, prev=prev, grad_init=grad_init,
        faces=faces, edges=edges,
        v_ids=v_ids, f_ids=f_ids, e_a=e_a, e_b=e_b,
        vt_cap=64, ee_cap=64,
        vt_pair_lanes=16, ee_pair_lanes=16,
    )
    assert (ref_fault & 4) != 0 and new_fault == ref_fault
    np.testing.assert_array_equal(new_grad.view(U), grad_init.view(U))
    np.testing.assert_array_equal(ref_grad.view(U), grad_init.view(U))


def test_bp_gate_zero_preserves_existing_csr(compiled_kernel_harness):
    """When bp_gate[0] == 0, CSR kernels must not overwrite previously built CSR tables."""
    nverts, nfaces, nedges = 8, 2, 2
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=I)
    edges = np.array([[0, 1], [2, 3]], dtype=I)
    v_ids = np.array([6], dtype=I)
    f_ids = np.array([0], dtype=I)
    e_a = np.array([0], dtype=I)
    e_b = np.array([1], dtype=I)
    counts = np.array([1, 1], dtype=I)
    bp_fault = np.array([0], dtype=I)
    vt_deg = np.full(nverts, 77, dtype=I)
    ee_deg = np.full(nverts, 88, dtype=I)
    vt_off = np.arange(nverts + 1, dtype=I)
    ee_off = np.arange(nverts + 1, dtype=I) + 100
    vt_slots = np.full(16, 123, dtype=I)
    ee_slots = np.full(16, 456, dtype=I)
    gate = np.array([0], dtype=I)

    compiled_kernel_harness.run_bp_csr_build(
        C.c_size_t(nverts), C.c_size_t(4),
        _ptr(gate, C.c_int32), _ptr(bp_fault, C.c_int32), _ptr(counts, C.c_int32),
        C.c_int32(nfaces), C.c_int32(nedges),
        _ptr(faces, C.c_int32), _ptr(edges, C.c_int32),
        _ptr(v_ids, C.c_int32), _ptr(f_ids, C.c_int32),
        _ptr(e_a, C.c_int32), _ptr(e_b, C.c_int32),
        _ptr(vt_deg, C.c_int32), _ptr(ee_deg, C.c_int32),
        _ptr(vt_off, C.c_int32), _ptr(ee_off, C.c_int32),
        _ptr(vt_slots, C.c_int32), _ptr(ee_slots, C.c_int32),
        C.c_int32(0),
    )
    np.testing.assert_array_equal(vt_deg, np.full(nverts, 77, dtype=I))
    np.testing.assert_array_equal(vt_off, np.arange(nverts + 1, dtype=I))
    np.testing.assert_array_equal(vt_slots, np.full(16, 123, dtype=I))
    np.testing.assert_array_equal(ee_slots, np.full(16, 456, dtype=I))


def test_epoch_dynamic_stride_dispatch_and_parallel_csr_gather(monkeypatch):
    """End-to-end Epoch dispatch test:
    - vt_grad_gather_ordered & ee_grad_gather_ordered dispatch with global_size=n (no global_size=1 reduce).
    - Pair-level kernels dynamically shrink/grow global_size from boundary counts/peaks (>90% reduction).
    - Arena.report() confirms inner_transfer==0, inner_wait==0, no forbidden ops, and memory within budget.
    """
    drv, mods = _load_runtime(monkeypatch)
    Epoch = mods["native_epoch"].Epoch
    spec = _make_epoch_spec(mods, with_ground=False, n=64, body_count=0, iterations=3)

    # Inject varying active pair counts & peaks across substeps in the fake driver
    substep_counts = [(1200, 3400), (24000, 36000), (0, 0)]
    substep_idx = [0]
    orig_exec = drv._exec_kernel

    def custom_exec(name, count, args):
        orig_exec(name, count, args)
        if name == "bp_unzip_checked":
            vt_c, ee_c = substep_counts[min(substep_idx[0], len(substep_counts) - 1)]
            fault_h, counts_h = args[2], args[11]
            drv.buffers[counts_h][:] = struct.pack("<2i", vt_c, ee_c)
            drv.buffers[fault_h][:] = struct.pack("<3i", 0, vt_c, ee_c)

    drv._exec_kernel = custom_exec

    recorded_dispatches: list[tuple[str, int]] = []
    orig_ndrange = mods["arena"].cl.ndrange

    def track_ndrange(q, k, dim, goff, gsize_p, lsize, nw, wl, ev):
        recorded_dispatches.append((drv.kernels[k], int(gsize_p._obj.value)))
        return orig_ndrange(q, k, dim, goff, gsize_p, lsize, nw, wl, ev)

    monkeypatch.setattr(mods["arena"].cl, "ndrange", track_ndrange)

    with Epoch(spec, adapter=_adapter()) as ep:
        n = spec.force.n
        x = np.full((n, 3), 0.1, dtype=F)
        h = np.zeros((n, 3), dtype=F)
        s = np.full((1, 3), -8.0, dtype=F)

        per_substep = []
        for idx in range(3):
            substep_idx[0] = idx
            recorded_dispatches.clear()
            res = ep.substep(x, x, x, h if idx == 0 else None, h if idx == 0 else None,
                             s if idx == 0 else None, (), read_history=False)
            assert res.counts == substep_counts[idx]
            per_substep.append(list(recorded_dispatches))

        rep = ep.a.report()
        assert rep["inner_transfer"] == 0
        assert rep["inner_wait"] == 0
        assert rep["forbidden_operations_blocked_before_driver"] == {}
        assert rep["peak_device_bytes_reserved"] <= (384 << 20)
        assert rep["cpu_fallback"] is False

    # 1. Zero global_size=1 contact reductions; gather_ordered runs at global_size=n
    for step_log in per_substep:
        names = [nm for nm, _ in step_log]
        assert "vt_grad_reduce_ordered" not in names
        assert "ee_grad_reduce_ordered" not in names
        vt_gathers = [gs for nm, gs in step_log if nm == "vt_grad_gather_ordered"]
        ee_gathers = [gs for nm, gs in step_log if nm == "ee_grad_gather_ordered"]
        assert vt_gathers == [64, 64, 64]
        assert ee_gathers == [64, 64, 64]
        # CSR build kernels are enqueued by BroadStage
        for csr_k in ("bp_csr_zero_deg", "bp_csr_count_deg", "bp_csr_prefix", "bp_csr_scatter", "bp_csr_sort"):
            assert csr_k in names

    # 2. Pair-level dispatch sizes dynamically adapt across substeps (never fixed at 524,288)
    def pair_sizes(step_log):
        out = {}
        for k in ("vt_grad_pair_terms", "ee_grad_pair_terms", "resident_vt_clip", "resident_ee_clip",
                  "vt_grad_clear", "ee_grad_clear"):
            vals = [gs for nm, gs in step_log if nm == k]
            assert vals and len(set(vals)) == 1
            out[k] = vals[0]
        return out

    s0, s1, s2 = (pair_sizes(log) for log in per_substep)
    # Substep 0 uses initial bounded lanes (16384 << 524288)
    assert s0["vt_grad_pair_terms"] == s0["resident_vt_clip"] == 16384
    assert s0["ee_grad_pair_terms"] == s0["resident_ee_clip"] == 16384
    # Substep 1 shrinks based on substep 0's (1200, 3400) counts + 25% headroom aligned to 256:
    # 1200 + 300 = 1500 -> 1536; 3400 + 850 = 4250 -> 4352
    assert s1["vt_grad_pair_terms"] == s1["resident_vt_clip"] == 1536
    assert s1["ee_grad_pair_terms"] == s1["resident_ee_clip"] == 4352
    assert s1["vt_grad_clear"] == (1536 + 31) // 32
    assert s1["ee_grad_clear"] == (4352 + 31) // 32
    total_s1 = (s1["vt_grad_pair_terms"] + s1["ee_grad_pair_terms"]
                + s1["resident_vt_clip"] + s1["resident_ee_clip"])
    # >99% reduction vs legacy 2,097,152 total work items per iteration!
    assert total_s1 == 2 * (1536 + 4352) < 0.01 * 2_097_152

    # Substep 2 grows based on substep 1's (24000, 36000) counts + 25% headroom aligned to 256:
    # 24000 + 6000 = 30000 -> 30208; 36000 + 9000 = 45000 -> 45056
    assert s2["vt_grad_pair_terms"] == s2["resident_vt_clip"] == 30208
    assert s2["ee_grad_pair_terms"] == s2["resident_ee_clip"] == 45056


def test_memory_budget_within_stage_96mib_and_arena_384mib_at_max_n():
    """Verify default 524,288 capacity + n=32,768 stays strictly under 96 MiB Stage & 384 MiB Arena budgets."""
    contact_spec = importlib.util.spec_from_file_location(
        "_budget_contact", RUNTIME / "contact_grad_port" / "resident_contact_glue.py"
    )
    contact = importlib.util.module_from_spec(contact_spec)
    contact_spec.loader.exec_module(contact)

    broad_spec = importlib.util.spec_from_file_location(
        "_budget_broad", RUNTIME / "broadphase_port" / "resident_catalog_glue.py"
    )
    broad = importlib.util.module_from_spec(broad_spec)
    sys.modules["_budget_broad"] = broad
    broad_spec.loader.exec_module(broad)

    n = 32768
    nf = 65536
    ne = 98304
    cv = ce = 524288

    class _Witness:
        limit = 384 << 20
        used = 0
        def reserve(self, name, size):
            self.used += size
            return SimpleNamespace(name=name, size=size)

    # 1. At maximum n=32,768 and default 524,288 capacity, Stage + CSR stays well under 96 MiB.
    w = _Witness()
    contact.Stage(w, object, n=n, face_count=nf, edge_count=ne, vt_capacity=cv, ee_capacity=ce)
    contact_bytes = w.used
    layout_max_n = broad._layout(n, nf, ne, n, cv, ce)
    csr_bytes = sum(layout_max_n[k] for k in ("vt_csr_deg", "ee_csr_deg", "vt_csr_off", "ee_csr_off",
                                              "vt_csr_slots", "ee_csr_slots"))
    assert contact_bytes <= (96 << 20)
    assert contact_bytes + csr_bytes <= (96 << 20)

    # 2. On a dense character mesh (8k verts, 15k faces, 22.5k edges, 524,288 pair capacity),
    # combined BroadStage (with CSR) + Contact Stage fits cleanly inside the 384 MiB Arena budget.
    w2 = _Witness()
    contact.Stage(w2, object, n=8000, face_count=15000, edge_count=22500, vt_capacity=cv, ee_capacity=ce)
    layout_char = broad._layout(8000, 15000, 22500, 8000, cv, ce)
    assert w2.used + sum(layout_char.values()) <= (384 << 20)


def test_contact_stage_rejects_partial_csr_and_supports_fallback():
    contact_spec = importlib.util.spec_from_file_location(
        "_partial_contact", RUNTIME / "contact_grad_port" / "resident_contact_glue.py"
    )
    contact = importlib.util.module_from_spec(contact_spec)
    contact_spec.loader.exec_module(contact)

    dispatches = []
    class _MiniArena:
        limit = 384 << 20
        used = 0
        def reserve(self, name, size):
            self.used += size
            return SimpleNamespace(name=name, size=size)
        def dispatch(self, name, count, *args):
            dispatches.append((name, count))

    a = _MiniArena()
    st = contact.Stage(a, lambda tp, v: v, n=16, face_count=4, edge_count=4, vt_capacity=32, ee_capacity=32)
    b = lambda name, sz: SimpleNamespace(name=name, size=sz)
    base = dict(
        position=b("x", 12 * 16), previous=b("p", 12 * 16), gradient=b("g", 12 * 16),
        counts=b("c", 8), fault=b("f", 4),
        faces=b("fa", 12 * 4), edges=b("ed", 8 * 4),
        vt_vertex=b("vv", 4 * 32), vt_face=b("vf", 4 * 32),
        ee_first=b("ea", 4 * 32), ee_second=b("eb", 4 * 32),
    )
    # Partial CSR must fail closed
    with pytest.raises(ValueError, match="Partial contact CSR"):
        st.dispatch(contact.Inputs(**base, vt_csr_off=b("voff", 4 * 17)),
                    radius=0.01, stiffness=100.0, friction=0.2, epsilon=1e-3, edge_epsilon=1e-5)
    # Omitted CSR falls back cleanly to reduce_ordered
    st.dispatch(contact.Inputs(**base),
                radius=0.01, stiffness=100.0, friction=0.2, epsilon=1e-3, edge_epsilon=1e-5)
    assert ("vt_grad_reduce_ordered", 1) in dispatches
    assert ("ee_grad_reduce_ordered", 1) in dispatches
    # Full CSR dispatches gather_ordered with global_size=n
    dispatches.clear()
    st.dispatch(contact.Inputs(**base,
                               vt_csr_off=b("voff", 4 * 17), vt_csr_slots=b("vsl", 16 * 32),
                               ee_csr_off=b("eoff", 4 * 17), ee_csr_slots=b("esl", 16 * 32)),
                radius=0.01, stiffness=100.0, friction=0.2, epsilon=1e-3, edge_epsilon=1e-5)
    assert ("vt_grad_gather_ordered", 16) in dispatches
    assert ("ee_grad_gather_ordered", 16) in dispatches
    assert not any(nm.endswith("reduce_ordered") for nm, _ in dispatches)

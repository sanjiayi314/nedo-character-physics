
/* SPDX-License-Identifier: Apache-2.0
 * Isolated forward-only port of the reference stable tiled broad-phase.
 * Packed XYZ strides are exactly 3; AABBs are [primitive, lo/hi, axis].
 * Use one in-order queue with a separate dispatch for each of the five kernels.
 * The reference and candidates are provisional until the boundary fault read.
 * No calls to CUDA, Warp, HIP, or any vendor API; this file is OpenCL C 1.2.
 */
#ifdef BP_SERIAL_X64_QA
/* Same scalar function bodies for offline CPU replay. Not an OpenCL runtime. */
#define __kernel __declspec(dllexport)
#define __global
typedef unsigned int uint;
typedef unsigned long long ulong;
int _fltused = 0;
static ulong qa_gid;
__declspec(dllexport) void bp_qa_set_gid(ulong gid) { qa_gid = gid; }
static ulong get_global_id(uint dim) { (void)dim; return qa_gid; }
static int atomic_or(volatile int *p, int value) { int old = *p; *p = old | value; return old; }
#else
#pragma OPENCL FP_CONTRACT OFF
#endif

#define WIDTH 32
#define I32_MAX 2147483647
#define BAD_STATE 4
#define FINITE_MAX 3.4028234663852886e+38f

static float bp_min(float a, float b) { return a < b ? a : b; }
static float bp_max(float a, float b) { return a > b ? a : b; }
static int finite(float a) { return a >= -FINITE_MAX && a <= FINITE_MAX; }

static void bounds_one(__global const float *x, __global const int *topo, int nverts,
                       int arity, int primitive, float *lo, float *hi) {
    for (int axis = 0; axis < 3; ++axis) {
        lo[axis] = FINITE_MAX;
        hi[axis] = -FINITE_MAX;
        for (int k = 0; k < arity; ++k) {
            int v = topo[(ulong)arity * (ulong)primitive + (ulong)k];
            /* The host admits only checked ID ranges. Never dereference bad IDs. */
            if (0 <= v && v < nverts) {
                float p = x[3UL * (ulong)v + (ulong)axis];
                lo[axis] = bp_min(lo[axis], p);
                hi[axis] = bp_max(hi[axis], p);
            }
        }
    }
}

static void bounds_tile(__global const float *x, __global const int *topo, int size, int nverts,
                        int arity, int tile, float *lo, float *hi) {
    int start = WIDTH * tile;
    int end = size - start < WIDTH ? size : start + WIDTH;
    bounds_one(x, topo, nverts, arity, start, lo, hi);
    for (int row = start + 1; row < end; ++row) {
        float low[3], high[3];
        bounds_one(x, topo, nverts, arity, row, low, high);
        for (int axis = 0; axis < 3; ++axis) {
            lo[axis] = bp_min(lo[axis], low[axis]);
            hi[axis] = bp_max(hi[axis], high[axis]);
        }
    }
}

static void write_bounds(__global float *out, int i, const float *lo, const float *hi) {
    ulong base = 6UL * (ulong)i;
    for (int axis = 0; axis < 3; ++axis) {
        out[base + (ulong)axis] = lo[axis];
        out[base + 3UL + (ulong)axis] = hi[axis];
    }
}

__kernel void bp_gate(__global const int *request, __global const int *fault, __global int *gate) {
    if (get_global_id(0) == 0) gate[0] = request[0] != 0 && fault[0] == 0;
}

__kernel void bp_bounds(__global const float *x, int nverts,
                        __global const int *faces, int nfaces, __global const int *edges, int nedges,
                        __global const int *gate, __global float *reference, __global float *face_boxes,
                        __global float *edge_boxes, __global float *face_tiles, __global float *edge_tiles,
                        volatile __global int *fault) {
    if (!gate[0]) return;
    int i = (int)get_global_id(0);
    float lo[3], hi[3];
    if (i < nverts) {
        for (int axis = 0; axis < 3; ++axis) {
            ulong j = 3UL * (ulong)i + (ulong)axis;
            float p = x[j];
            if (!finite(p)) atomic_or(fault, BAD_STATE);
            reference[j] = p;
        }
    }
    if (i < nfaces) {
        for (int al = 0; al < 3; ++al) {
            int id = faces[3UL * (ulong)i + (ulong)al];
            if (id < 0 || id >= nverts) atomic_or(fault, BAD_STATE);
        }
        bounds_one(x, faces, nverts, 3, i, lo, hi);
        write_bounds(face_boxes, i, lo, hi);
    }
    if (i < nedges) {
        for (int al = 0; al < 2; ++al) {
            int id = edges[2UL * (ulong)i + (ulong)al];
            if (id < 0 || id >= nverts) atomic_or(fault, BAD_STATE);
        }
        bounds_one(x, edges, nverts, 2, i, lo, hi);
        write_bounds(edge_boxes, i, lo, hi);
    }
    /* Build each tile directly from immutable positions, not freshly written
       boxes from another work item within a kernel. */
    if (i < nfaces / WIDTH + (nfaces % WIDTH != 0)) {
        bounds_tile(x, faces, nfaces, nverts, 3, i, lo, hi);
        write_bounds(face_tiles, i, lo, hi);
    }
    if (i < nedges / WIDTH + (nedges % WIDTH != 0)) {
        bounds_tile(x, edges, nedges, nverts, 2, i, lo, hi);
        write_bounds(edge_tiles, i, lo, hi);
    }
}

static int overlaps(const float *lo, const float *hi, __global const float *b, int col) {
    ulong base = 6UL * (ulong)col;
    for (int axis = 0; axis < 3; ++axis) {
        if (!(lo[axis] <= b[base + 3UL + (ulong)axis] && hi[axis] >= b[base + (ulong)axis])) return 0;
    }
    return 1;
}

static int count_row(int row, int first, int cols, const float *lo, const float *hi,
                     __global const float *boxes, __global const float *tiles,
                     __global const uint *exclude, __global uint *mask) {
    int nt = cols / WIDTH + (cols % WIDTH != 0);
    int n = 0;
    for (int t = 0; t < nt; ++t) {
        ulong k = (ulong)row * (ulong)nt + (ulong)t;
        uint word = 0U;
        int from = WIDTH * t;
        int to = cols - from < WIDTH ? cols : from + WIDTH;
        if (to > first && overlaps(lo, hi, tiles, t)) {
            uint blocked = exclude[k];
            if (blocked != 0xffffffffU) {
                for (int col = first > from ? first : from; col < to; ++col) {
                    uint bit = 1U << (uint)(col - from);
                    if (!(blocked & bit) && overlaps(lo, hi, boxes, col)) {
                        word |= bit;
                        ++n;
                    }
                }
            }
        }
        mask[k] = word;
    }
    return n;
}

__kernel void bp_count_rows(__global const float *reference, int nverts, float margin,
                            __global const int *surface, int nvs, int nf, int ne,
                            __global const float *face_boxes, __global const float *edge_boxes,
                            __global const float *face_tiles, __global const float *edge_tiles,
                            __global const uint *excluded_vt, __global const uint *excluded_ee,
                            __global uint *mask_vt, __global uint *mask_ee,
                            __global int *row_vt, __global int *row_ee,
                            __global const int *gate, volatile __global int *fault) {
    if (!gate[0]) return;
    int i = (int)get_global_id(0);
    float lo[3], hi[3];
    if (!(finite(margin) && margin > 0.0f)) {
        atomic_or(fault, BAD_STATE);
        return;
    }
    if (i < nvs) {
        int v = surface[i];
        if (v < 0 || v >= nverts) {
            row_vt[i] = -1;
            atomic_or(fault, BAD_STATE);
        } else {
            for (int axis = 0; axis < 3; ++axis) {
                float p = reference[3UL * (ulong)v + (ulong)axis];
                lo[axis] = p - margin; hi[axis] = p + margin;
            }
            row_vt[i] = count_row(i, 0, nf, lo, hi, face_boxes, face_tiles, excluded_vt, mask_vt);
        }
    }
    if (i < ne) {
        for (int axis = 0; axis < 3; ++axis) {
            ulong j = 6UL * (ulong)i + (ulong)axis;
            lo[axis] = edge_boxes[j] - margin;
            hi[axis] = edge_boxes[j + 3UL] + margin;
        }
        row_ee[i] = count_row(i, i + 1, ne, lo, hi, edge_boxes, edge_tiles, excluded_ee, mask_ee);
    }
}

static int prefix(__global const int *size, int rows, __global int *out) {
    ulong total = 0UL;
    out[0] = 0;
    for (int i = 0; i < rows; ++i) {
        int n = size[i];
        if (n < 0) return -1;
        total += (ulong)n;
        if (total > (ulong)I32_MAX) return -1;
        out[i + 1] = (int)total;
    }
    return (int)total;
}

__kernel void bp_prefix_guard(__global const int *row_vt, int nvs, __global const int *row_ee, int ne,
                              __global int *offset_vt, __global int *offset_ee, int cap_vt, int cap_ee,
                              __global int *gate, __global int *published_counts, __global int *fault) {
    if (get_global_id(0) != 0) return;
    if (fault[0]) {
        gate[0] = 0;
        published_counts[0] = 0; published_counts[1] = 0;
        return;
    }
    if (!gate[0]) return; /* No refresh: preserve accepted previous list. */
    int nv = prefix(row_vt, nvs, offset_vt);
    int ee = prefix(row_ee, ne, offset_ee);
    int failed = 0;
    if (nv < 0 || ee < 0 || cap_vt < 0 || cap_ee < 0) {
        failed = BAD_STATE;
    } else {
        if (nv > fault[1]) fault[1] = nv;
        if (ee > fault[2]) fault[2] = ee;
        if (nv > cap_vt) failed |= 1;
        if (ee > cap_ee) failed |= 2;
    }
    if (failed) {
        gate[0] = 0;
        fault[0] = failed;
        published_counts[0] = 0; published_counts[1] = 0;
    } else {
        published_counts[0] = nv; published_counts[1] = ee;
    }
}

static int write_row(int row, int output_row, int first, int cols,
                     __global const uint *masks, __global const int *off,
                     int capacity, __global int *pairs) {
    int begin = off[row], end = off[row + 1];
    if (begin < 0 || end < begin || end > capacity) return 0;
    int nt = cols / WIDTH + (cols % WIDTH != 0);
    for (int t = first / WIDTH; t < nt; ++t) {
        uint live = masks[(ulong)row * (ulong)nt + (ulong)t];
        while (live) {
            uint lsb = live & (0U - live);
            int bit = 0;
            while ((lsb >> (uint)bit) != 1U) ++bit;
            int col = WIDTH * t + bit;
            if (begin >= end || col < first || col >= cols) return 0;
            pairs[2UL * (ulong)begin] = output_row;
            pairs[2UL * (ulong)begin + 1UL] = col;
            ++begin;
            live &= live - 1U;
        }
    }
    return begin == end;
}

__kernel void bp_scatter(__global const int *surface, int nvs, int nf, int ne,
                         __global const uint *mask_vt, __global const uint *mask_ee,
                         __global const int *offset_vt, __global const int *offset_ee,
                         int cap_vt, int cap_ee, __global int *vt, __global int *ee,
                         __global const int *gate, volatile __global int *fault) {
    if (!gate[0]) return;
    int i = (int)get_global_id(0);
    if (i < nvs && !write_row(i, surface[i], 0, nf, mask_vt, offset_vt, cap_vt, vt))
        atomic_or(fault, BAD_STATE);
    if (i < ne && !write_row(i, i, i + 1, ne, mask_ee, offset_ee, cap_ee, ee))
        atomic_or(fault, BAD_STATE);
}

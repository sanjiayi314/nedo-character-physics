/* SPDX-License-Identifier: Apache-2.0
 * Ordered implementation of the public NeDO stitch.py _stitch_constraints
 * point-to-edge and attachment terms; no changes to either energy.
 * Layout is flat xyz FP32 (12 bytes per point), signed int32 indices.
 * Do not build with fast-relaxed-math, mad-enable, or no-signed-zeros.
 */
#pragma OPENCL FP_CONTRACT OFF

static inline float st_coord(__global const float *x, int vertex, int d)
{
    return x[(size_t)vertex * 3 + (size_t)d];
}

static inline float st_gap(__global const float *x, __global const int *rows,
                           __global const float *ratios, int row, int d)
{
    const size_t idx = (size_t)row * 3;
    const float a = st_coord(x, rows[idx], d);
    const float b = st_coord(x, rows[idx + 1], d);
    const float c = st_coord(x, rows[idx + 2], d);
    const float left = a - b;
    const float right = c - b;
    const float blend = ratios[row] * right;
    return left - blend;
}

static inline float st_at_gap(__global const float *x, __global const int *ids,
                              __global const float *targets, int row, int d)
{
    return st_coord(x, ids[row], d) - st_coord(targets, row, d);
}

static inline float st_force(__global const float *x, __global const int *rows,
                             __global const float *ratios, int row, int slot,
                             int d, float stiffness)
{
    const float f = stiffness * st_gap(x, rows, ratios, row, d);
    if (slot == 0)
        return f;
    if (slot == 1)
        return (-(1.0f - ratios[row])) * f;
    return (-ratios[row]) * f;
}

/* Sparse owned vertices. One thread owns each vertex; no atomics or readback.
 * Host emits slots in increasing upstream row, then i,j,k,attachment order.
 * Begin from existing base gradient (do NOT reduce from zero and add once).
 */
__kernel void stitch_grad_csr(__global const float *x, __global float *grad,
                             __global const int *rows, __global const float *ratios,
                             __global const int *attachment_ids,
                             __global const float *attachment_targets,
                             __global const int *owners, __global const int *offsets,
                             __global const int *slots, int owner_count,
                             float stiffness, float attachment_stiffness)
{
    const size_t gid = get_global_id(0);
    if (gid >= (size_t)owner_count)
        return;
    const size_t base = (size_t)owners[gid] * 3;
    for (int d=0; d<3; ++d) {
        float acc = grad[base + (size_t)d];
        for (int e=offsets[gid]; e<offsets[gid+1]; ++e) {
            const int row = slots[e] >> 2;
            const int kind = slots[e] & 3;
            const float contribution = kind == 3
                ? attachment_stiffness * st_at_gap(x, attachment_ids, attachment_targets, row, d)
                : st_force(x, rows, ratios, row, kind, d, stiffness);
            acc = acc + contribution;
        }
        grad[base + (size_t)d] = acc;
    }
}

/* Fast path: allowed only after checking all rows [i,j,j], r is +0.0 bitwise,
 * owners are distinct across rows, and attachment IDs are empty. Preserve
 * the second j write (k slot) even when its value is a signed zero.
 */
__kernel void stitch_grad_disjoint(__global const float *x, __global float *grad,
                                  __global const int *rows, __global const float *ratios,
                                  int row_count, float stiffness)
{
    const size_t gid = get_global_id(0);
    if (gid >= (size_t)row_count)
        return;
    const size_t i = (size_t)rows[3*gid] * 3;
    const size_t j = (size_t)rows[3*gid+1] * 3;
    for (int d=0; d<3; ++d) {
        const size_t c = (size_t)d;
        const float f = st_force(x, rows, ratios, (int)gid, 0, d, stiffness);
        const float fj = (-(1.0f - ratios[gid])) * f;
        const float fk = (-ratios[gid]) * f;
        grad[i+c] = grad[i+c] + f;
        const float after_j = grad[j+c] + fj;
        grad[j+c] = after_j + fk;
    }
}

static inline float st_norm2(float a, float b, float c)
{
    const float ab = (a*a) + (b*b);
    return ab + (c*c);
}

/* Optional diagnostic only. Resident gradient must not dispatch this kernel.
 * Energy scalar atomics in old parallel code were order-dependent, even when
 * stitch endpoints were disjoint. This matches serial row order.
 */
__kernel void stitch_values_serial(__global const float *x, __global float *values,
                                    __global const int *rows, __global const float *ratios,
                                    __global const int *attachment_ids,
                                    __global const float *attachment_targets,
                                    int row_count, int attachment_count,
                                    float stiffness, float attachment_stiffness)
{
    if (get_global_id(0) != 0)
        return;
    float gs = values[0], ga = values[1];
    const float hs = 0.5f * stiffness, ha = 0.5f * attachment_stiffness;
    for (int row=0; row<row_count; ++row) {
        const float a = st_gap(x, rows, ratios, row, 0);
        const float b = st_gap(x, rows, ratios, row, 1);
        const float c = st_gap(x, rows, ratios, row, 2);
        gs = gs + hs * st_norm2(a,b,c);
    }
    for (int row=0; row<attachment_count; ++row) {
        const float a = st_at_gap(x, attachment_ids, attachment_targets, row, 0);
        const float b = st_at_gap(x, attachment_ids, attachment_targets, row, 1);
        const float c = st_at_gap(x, attachment_ids, attachment_targets, row, 2);
        ga = ga + ha * st_norm2(a,b,c);
    }
    values[0] = gs;
    values[1] = ga;
}


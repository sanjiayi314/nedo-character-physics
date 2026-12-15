/* SPDX-License-Identifier: Apache-2.0
 * Ordered AoS -> SoA publication after all five pinned broad-phase dispatches.
 * Each OpenCL work-item reads the same immutable gate and candidate counts.
 */
__kernel void bp_unzip_checked(
    __global const int *gate,
    __global const int *candidate_counts,
    __global int *fault,
    const int vt_capacity,
    const int ee_capacity,
    __global const int *vt_pairs,
    __global const int *ee_pairs,
    __global int *v_ids,
    __global int *f_ids,
    __global int *e_a,
    __global int *e_b,
    __global int *published_counts)
{
    const ulong lane = (ulong)get_global_id(0);
    if (!gate[0]) {
        // Normal gate=0 must retain the whole previous publication.
        if (lane == 0UL && fault[0] != 0) {
            published_counts[0] = 0;
            published_counts[1] = 0;
        }
        return;
    }

    const int vt = candidate_counts[0];
    const int ee = candidate_counts[1];
    if (vt < 0 || ee < 0 || vt > vt_capacity || ee > ee_capacity) {
        // Uniform invalid branch: no other lane reads or writes fault here.
        if (lane == 0UL) {
            fault[0] |= 4;  // Broad BAD_STATE; never clear an existing fault.
            published_counts[0] = 0;
            published_counts[1] = 0;
        }
        return;
    }
    // In-order queue: a fault detected in bp_scatter is already visible.
    if (fault[0] != 0) {
        if (lane == 0UL) {
            published_counts[0] = 0;
            published_counts[1] = 0;
        }
        return;
    }

    const ulong stride = (ulong)get_global_size(0);
    for (ulong p = lane; p < (ulong)vt; p += stride) {
        v_ids[p] = vt_pairs[2UL * p];
        f_ids[p] = vt_pairs[2UL * p + 1UL];
    }
    for (ulong p = lane; p < (ulong)ee; p += stride) {
        e_a[p] = ee_pairs[2UL * p];
        e_b[p] = ee_pairs[2UL * p + 1UL];
    }
    // Consumers enqueue later on the same queue. They cannot see a partial unzip.
    if (lane == 0UL) {
        published_counts[0] = vt;
        published_counts[1] = ee;
    }
}

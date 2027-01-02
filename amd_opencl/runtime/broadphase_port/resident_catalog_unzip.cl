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

__kernel void bp_csr_zero_deg(
    __global const int *gate,
    __global const int *fault,
    const int nverts,
    __global int *vt_deg,
    __global int *ee_deg)
{
    if (!gate[0] || fault[0] != 0) return;
    const int v = (int)get_global_id(0);
    if (v < nverts) {
        vt_deg[v] = 0;
        ee_deg[v] = 0;
    }
}

__kernel void bp_csr_count_deg(
    __global const int *gate,
    __global const int *fault,
    __global const int *counts,
    const int nverts,
    const int nfaces,
    const int nedges,
    __global const int *faces,
    __global const int *edges,
    __global const int *v_ids,
    __global const int *f_ids,
    __global const int *e_a,
    __global const int *e_b,
    volatile __global int *vt_deg,
    volatile __global int *ee_deg)
{
    if (!gate[0] || fault[0] != 0) return;
    const int vt = counts[0];
    const int ee = counts[1];
    if (vt < 0 || ee < 0) return;
    const ulong lane = (ulong)get_global_id(0);
    const ulong stride = (ulong)get_global_size(0);
    for (ulong r = lane; r < (ulong)vt; r += stride) {
        const int p = v_ids[r];
        const int f = f_ids[r];
        if (p >= 0 && p < nverts) atomic_inc(vt_deg + p);
        if (f >= 0 && f < nfaces) {
            const int a = faces[3UL * (ulong)f];
            const int b = faces[3UL * (ulong)f + 1UL];
            const int c = faces[3UL * (ulong)f + 2UL];
            if (a >= 0 && a < nverts) atomic_inc(vt_deg + a);
            if (b >= 0 && b < nverts) atomic_inc(vt_deg + b);
            if (c >= 0 && c < nverts) atomic_inc(vt_deg + c);
        }
    }
    for (ulong r = lane; r < (ulong)ee; r += stride) {
        const int p = e_a[r];
        const int q = e_b[r];
        if (p >= 0 && p < nedges) {
            const int a = edges[2UL * (ulong)p];
            const int b = edges[2UL * (ulong)p + 1UL];
            if (a >= 0 && a < nverts) atomic_inc(ee_deg + a);
            if (b >= 0 && b < nverts) atomic_inc(ee_deg + b);
        }
        if (q >= 0 && q < nedges) {
            const int c = edges[2UL * (ulong)q];
            const int d = edges[2UL * (ulong)q + 1UL];
            if (c >= 0 && c < nverts) atomic_inc(ee_deg + c);
            if (d >= 0 && d < nverts) atomic_inc(ee_deg + d);
        }
    }
}

__kernel void bp_csr_prefix(
    __global const int *gate,
    __global const int *fault,
    const int nverts,
    __global int *vt_deg,
    __global int *ee_deg,
    __global int *vt_off,
    __global int *ee_off)
{
    if (!gate[0] || fault[0] != 0) return;
    const size_t lane = get_global_id(0);
    if (lane == 0) {
        int acc = 0;
        for (int v = 0; v < nverts; ++v) {
            vt_off[v] = acc;
            const int d = vt_deg[v];
            vt_deg[v] = acc;
            acc += d;
        }
        vt_off[nverts] = acc;
    } else if (lane == 1) {
        int acc = 0;
        for (int v = 0; v < nverts; ++v) {
            ee_off[v] = acc;
            const int d = ee_deg[v];
            ee_deg[v] = acc;
            acc += d;
        }
        ee_off[nverts] = acc;
    }
}

__kernel void bp_csr_scatter(
    __global const int *gate,
    __global const int *fault,
    __global const int *counts,
    const int nverts,
    const int nfaces,
    const int nedges,
    __global const int *faces,
    __global const int *edges,
    __global const int *v_ids,
    __global const int *f_ids,
    __global const int *e_a,
    __global const int *e_b,
    volatile __global int *vt_cursor,
    volatile __global int *ee_cursor,
    __global int *vt_slots,
    __global int *ee_slots)
{
    if (!gate[0] || fault[0] != 0) return;
    const int vt = counts[0];
    const int ee = counts[1];
    if (vt < 0 || ee < 0) return;
    const ulong lane = (ulong)get_global_id(0);
    const ulong stride = (ulong)get_global_size(0);
    for (ulong r = lane; r < (ulong)vt; r += stride) {
        const int base = (int)(4UL * r);
        const int p = v_ids[r];
        const int f = f_ids[r];
        if (p >= 0 && p < nverts) vt_slots[atomic_inc(vt_cursor + p)] = base;
        if (f >= 0 && f < nfaces) {
            const int a = faces[3UL * (ulong)f];
            const int b = faces[3UL * (ulong)f + 1UL];
            const int c = faces[3UL * (ulong)f + 2UL];
            if (a >= 0 && a < nverts) vt_slots[atomic_inc(vt_cursor + a)] = base + 1;
            if (b >= 0 && b < nverts) vt_slots[atomic_inc(vt_cursor + b)] = base + 2;
            if (c >= 0 && c < nverts) vt_slots[atomic_inc(vt_cursor + c)] = base + 3;
        }
    }
    for (ulong r = lane; r < (ulong)ee; r += stride) {
        const int base = (int)(4UL * r);
        const int p = e_a[r];
        const int q = e_b[r];
        if (p >= 0 && p < nedges) {
            const int a = edges[2UL * (ulong)p];
            const int b = edges[2UL * (ulong)p + 1UL];
            if (a >= 0 && a < nverts) ee_slots[atomic_inc(ee_cursor + a)] = base;
            if (b >= 0 && b < nverts) ee_slots[atomic_inc(ee_cursor + b)] = base + 1;
        }
        if (q >= 0 && q < nedges) {
            const int c = edges[2UL * (ulong)q];
            const int d = edges[2UL * (ulong)q + 1UL];
            if (c >= 0 && c < nverts) ee_slots[atomic_inc(ee_cursor + c)] = base + 2;
            if (d >= 0 && d < nverts) ee_slots[atomic_inc(ee_cursor + d)] = base + 3;
        }
    }
}

static void bp_sort_slice(__global int *arr, int lo, int hi)
{
    const int len = hi - lo;
    if (len <= 1) return;
    if (len <= 32) {
        for (int i = lo + 1; i < hi; ++i) {
            const int key = arr[i];
            int j = i - 1;
            while (j >= lo && arr[j] > key) {
                arr[j + 1] = arr[j];
                --j;
            }
            arr[j + 1] = key;
        }
        return;
    }
    __global int *a = arr + lo;
    for (int start = (len - 2) / 2; start >= 0; --start) {
        int root = start;
        const int val = a[root];
        while (2 * root + 1 < len) {
            int child = 2 * root + 1;
            if (child + 1 < len && a[child] < a[child + 1]) ++child;
            if (val < a[child]) {
                a[root] = a[child];
                root = child;
            } else {
                break;
            }
        }
        a[root] = val;
    }
    for (int end = len - 1; end > 0; --end) {
        const int top = a[0];
        const int val = a[end];
        a[end] = top;
        int root = 0;
        while (2 * root + 1 < end) {
            int child = 2 * root + 1;
            if (child + 1 < end && a[child] < a[child + 1]) ++child;
            if (val < a[child]) {
                a[root] = a[child];
                root = child;
            } else {
                break;
            }
        }
        a[root] = val;
    }
}

__kernel void bp_csr_sort(
    __global const int *gate,
    __global const int *fault,
    const int nverts,
    __global const int *vt_off,
    __global int *vt_slots,
    __global const int *ee_off,
    __global int *ee_slots)
{
    if (!gate[0] || fault[0] != 0) return;
    const int v = (int)get_global_id(0);
    if (v >= nverts) return;
    bp_sort_slice(vt_slots, vt_off[v], vt_off[v + 1]);
    bp_sort_slice(ee_slots, ee_off[v], ee_off[v + 1]);
}

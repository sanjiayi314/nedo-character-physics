// SPDX-License-Identifier: Apache-2.0
// The CPU wrappers visit disjoint vertices in each phase. Keep separate rounding
// and execute the phases in the exact order of the host energy wrapper chain.
#pragma OPENCL FP_CONTRACT OFF

__kernel void force_cage_gravity221(__global const int *ids,
                                    __global const float *compensation_y,
                                    __global float *gradient,
                                    volatile __global uint *fault) {
    const size_t row = get_global_id(0);
    const size_t y = 3u * (size_t)ids[row] + 1u;
    const float result = gradient[y] - compensation_y[row];
    if (!isfinite(result)) atomic_or(fault, 0x80000000u);
    gradient[y] = result;
}

__kernel void force_compliant_pins221(__global const int *ids,
                                      __global const float *target,
                                      __global const float *axis_weight,
                                      __global const float *positions,
                                      __global float *gradient,
                                      volatile __global uint *fault) {
    const size_t row = get_global_id(0);
    const size_t v = 3u * (size_t)ids[row];
    const size_t a = 3u * row;
    for (uint k = 0u; k < 3u; ++k) {
        // The zero-weight/released spring still executes the same arithmetic
        // as the Torch gather/add. A shortcut changes signed-zero results.
        const float delta = positions[v + k] - target[a + k];
        const float spring = axis_weight[a + k] * delta;
        const float result = gradient[v + k] + spring;
        if (!isfinite(result)) atomic_or(fault, 0x80000000u);
        gradient[v + k] = result;
    }
}

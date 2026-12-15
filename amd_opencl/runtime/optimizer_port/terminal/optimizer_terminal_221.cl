// SPDX-License-Identifier: Apache-2.0
// Append after legacy_vml_221.cl. Only terminal raw heads through the
// unprojected update/proposal are implemented here. No DAT state accept.
#pragma OPENCL FP_CONTRACT OFF

__kernel void direction_tanh221(__global const float *d0,__global const uint *tanh_lut,
                                __global float *direction) {
    const size_t i=get_global_id(0);
    direction[i]=nedo_tanh221(d0[i],tanh_lut);
}

__kernel void scale_controller221(__global const float *z,__global const float *previous,
                                    __global const uint *tanh_lut,__global const uint *exp_lut,
                                    __global float *raw_scale,__global float *network_safe_scale,
                                    __global float *factors,float lower,float upper,
                                    volatile __global uint *error) {
    const size_t i=get_global_id(0), slot=i/3u, k=i%3u;
    const float shift=2.0f*nedo_tanh221(z[i]/2.0f,tanh_lut)-1.0f;
    const float v=clamp(previous[i],lower,upper)+shift;
    if (!isfinite(v)) atomic_or(error,1u);
    const float raw=fmax(v,-20.0f);
    const float safe=clamp(raw,lower,upper);
    const float a=nedo_exp221(raw,exp_lut);
    const float b=nedo_exp221(safe-raw,exp_lut);
    raw_scale[i]=raw;
    network_safe_scale[i]=safe;
    factors[slot*6u+k]=a;
    factors[slot*6u+k+3u]=b;
    // DAT's separately configured maximum clamps *next history* only.
    // This output intentionally exposes the network-safe scale, not a DAT-capped state.
}

__kernel void scatter_update221(__global const int *ids,__global const int *slots,
                                 __global const float *direction,__global const float *factors,
                                 __global float *update,volatile __global uint *error) {
    const size_t j=get_global_id(0), s=(size_t)slots[j], r=(size_t)ids[j];
    float3 out;
    for (int k=0;k<3;++k) {
        const float scaled=factors[s*6u+k]*direction[j*3u+k];
        out[k]=scaled*factors[s*6u+k+3u];
    }
    if (!all(isfinite(out))) atomic_or(error,2u);
    vstore3(out,r,update);
}

__kernel void apply_pinned_update221(__global const float *current,__global const float *update,
                                     __global const int *pins,__global const float *inertia,
                                     __global float *proposal,volatile __global uint *error) {
    const size_t i=get_global_id(0);
    float3 value=vload3(i,current)+vload3(i,update);
    if (pins[i]!=0) value=vload3(i,inertia);
    if (!all(isfinite(value))) atomic_or(error,4u);
    vstore3(value,i,proposal);
}


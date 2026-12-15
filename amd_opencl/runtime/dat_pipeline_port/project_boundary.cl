// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Direct OpenCL C port of NeDO collision/dat.py:_apply_truncation.
// The VT snapshot and budget readback are diagnostic-only and device resident.
#pragma OPENCL FP_CONTRACT OFF

static inline float proj_dot(float3 a,float3 b) { return (a.x*b.x+a.y*b.y)+a.z*b.z; }
static inline float proj_len(float3 a) { return sqrt(proj_dot(a,a)); }

__kernel void tap_vt_and_reset_refresh(__global const uint* fractions,
                                       __global uint* after_vt,
                                       __global int* refresh,int moved_start) {
    const size_t i=get_global_id(0);
    after_vt[i]=fractions[i];
    if (i==0) {
        refresh[0]=0;
        if (moved_start>=0) refresh[1]=0;
    }
}

__kernel void apply_dat_truncation(__global const float* reference,
                                   __global const float* current,
                                   __global const float* displacement,
                                   __global const uint* shared_fractions,
                                   float radius,__global float* positions,
                                   float refresh_radius,int moved_start,
                                   volatile __global int* refresh,
                                   __global float* budget_trace) {
    const size_t i=get_global_id(0);
    const float3 point=vload3(i,current);
    const float3 direction=vload3(i,displacement)*as_float(shared_fractions[i]);
    const float3 ref=vload3(i,reference);
    const float3 offset=point-ref;
    const float a=proj_dot(direction,direction);
    const float b=2.0f*proj_dot(offset,direction);
    const float c=proj_dot(offset,offset)-radius*radius;
    float budget=1.0f;
    if (proj_len(offset+direction)>radius && a>0.0f) {
        const float disc=sqrt(fmax(b*b-(4.0f*a)*c,0.0f));
        const float root=b>=0.0f ?
           (-2.0f*c)/fmax(b+disc,1.0e-30f) :
           (-b+disc)/fmax(2.0f*a,1.0e-30f);
        budget=clamp(root,0.0f,1.0f);
    }
    const float3 pos=point+direction*budget;
    vstore3(pos,i,positions);
    budget_trace[i]=budget;
    if (budget<1.0f || proj_len(pos-ref)>=refresh_radius) atomic_max(refresh,1);
    if (moved_start>=0 && i>=(size_t)moved_start) {
        if (pos.x!=point.x || pos.y!=point.y || pos.z!=point.z)
            atomic_max(refresh+1,1);
    }
}

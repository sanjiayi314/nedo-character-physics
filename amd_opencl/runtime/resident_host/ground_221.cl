// SPDX-License-Identifier: Apache-2.0
// NeDO cloth_controls.py ground_project, ground_friction and _apply_ground_kkt.
// Uses real cloth solver IDs, not the optimizer normalization graph.
#pragma OPENCL FP_CONTRACT OFF

__kernel void ground_clip_proposal(__global const float *proposal, __global float *clipped,
    __global const int *ground_free, int ncloth, float level, volatile __global uint *fault) {
    const size_t i=get_global_id(0), j=3*i;
    const float x=proposal[j], y=proposal[j+1], z=proposal[j+2];
    if(!isfinite(x) || !isfinite(y) || !isfinite(z)) atomic_or(fault,1u);
    clipped[j]=x;
    clipped[j+1]=(i<(size_t)ncloth && ground_free[i] && y<level) ? level : y;
    clipped[j+2]=z;
}

__kernel void ground_friction_gradient(__global const float *candidate, __global const float *inertial,
    __global const float *previous, __global const float *mass, __global const int *ground_free,
    float level, float gravity_step, float load_scale, float eps,
    __global float *gradient, volatile __global uint *fault) {
    const size_t i=get_global_id(0), j=3*i;
    // Round in the same order as the binary32 Torch tensor operations. The
    // three scalar constants dt-dependent upstream are computed by the host.
    const float fly=level-inertial[j+1];
    const float raw_stop=fly+gravity_step;
    const float stop=raw_stop<0.0f ? 0.0f : raw_stop;
    const float m=(float)ground_free[i]*mass[i];
    const float load=(m*load_scale)*stop;
    const float sx=candidate[j]-previous[j];
    const float sy=(candidate[j+1]-previous[j+1])*0.0f;
    const float sz=candidate[j+2]-previous[j+2];
    const float d=sqrt((sx*sx+sy*sy)+sz*sz);
    const float factor=load/(d<eps ? eps : d);
    const float gx=gradient[j]+sx*factor;
    const float gy=gradient[j+1]+sy*factor;
    const float gz=gradient[j+2]+sz*factor;
    if(!isfinite(raw_stop) || !isfinite(d) || !isfinite(factor) ||
       !isfinite(gx) || !isfinite(gy) || !isfinite(gz)) atomic_or(fault,2u);
    gradient[j]=gx; gradient[j+1]=gy; gradient[j+2]=gz;
}

__kernel void ground_gradient_kkt(__global const float *candidate, __global const int *ground_free,
    float contact_y, __global float *gradient, volatile __global uint *fault) {
    const size_t i=get_global_id(0), j=3*i;
    const float y=candidate[j+1], gy=gradient[j+1];
    if(!isfinite(y) || !isfinite(gy)) atomic_or(fault,4u);
    // dE/dy>0 points *into* the ground. A tensile reaction is forbidden.
    if(ground_free[i] && y<=contact_y && gy>0.0f && isfinite(gy)) gradient[j+1]=0.0f;
}

__kernel void ground_check_accepted(__global const float *accepted, __global const int *ground_free,
    int ncloth, float minimum_y, volatile __global uint *fault) {
    const size_t i=get_global_id(0), j=3*i;
    const float x=accepted[j], y=accepted[j+1], z=accepted[j+2];
    if(!isfinite(x) || !isfinite(y) || !isfinite(z) ||
       (i<(size_t)ncloth && ground_free[i] && y<minimum_y)) atomic_or(fault,8u);
}

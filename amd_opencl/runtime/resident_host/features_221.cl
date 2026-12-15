// SPDX-License-Identifier: Apache-2.0
#pragma OPENCL FP_CONTRACT OFF
__kernel void features_iteration221(__global const int* ids,__global const int* domain,
    __global const int* pinned,__global const float* gradient,__global float* history_g,
    __global const float* history_u,__global const float* scales,__global const float* rms,
    float lower,float upper,__global const uint* tanh_table,__global const uint* exp_table,
    __global float* out) {
    const size_t j=get_global_id(0);
    const int i=ids[j],s=domain[j];
    const float tiny=0x1p-126f;
    for(int k=0;k<3;++k) {
        float g=0.0f,gprev=0.0f,uprev=0.0f;
        if(pinned[i]==0) {
            g=gradient[3*i+k];gprev=history_g[3*i+k];uprev=history_u[3*i+k];
        }
        float h=fmax(nedo_exp221(clamp(scales[3*s+k],lower,upper),exp_table),tiny);
        out[9*j+k]=10.0f*nedo_tanh221((g/rms[s])/10.0f,tanh_table);
        out[9*j+k+3]=10.0f*nedo_tanh221((gprev/rms[s])/10.0f,tanh_table);
        out[9*j+k+6]=10.0f*nedo_tanh221((uprev/h)/10.0f,tanh_table);
        history_g[3*i+k]=g;
    }
}

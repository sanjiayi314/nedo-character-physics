
// SPDX-License-Identifier: Apache-2.0
#pragma OPENCL FP_CONTRACT OFF
// Match the upstream explicitly fused, three-term 3x3 multiply.
static inline float mad3(float a0,float a1,float a2,float b0,float b1,float b2) {
    float s=fma(a0,b0,0.0f);
    s=fma(a1,b1,s);
    return fma(a2,b2,s);
}
static inline float3 mulcol(float3 a,float3 b,float3 c,float s0,float s1,float s2) {
    return (float3)(mad3(a.x,b.x,c.x,s0,s1,s2),mad3(a.y,b.y,c.y,s0,s1,s2),mad3(a.z,b.z,c.z,s0,s1,s2));
}
static inline float dot3(float3 a,float3 b) {
    return (a.x*b.x+a.y*b.y)+a.z*b.z;
}
static inline float3 cross3(float3 a,float3 b) {
    return (float3)(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__kernel void tet_terms(__global const float* x,__global const int4* ids,__global const float* dm0,
                       __global const float* vol,float mu,float lam,__global float* slots) {
    size_t i=get_global_id(0);
    const int4 ix=ids[i];
    const float3 v=vload3(ix.x,x);
    const float3 a=vload3(ix.y,x)-v,b=vload3(ix.z,x)-v,c=vload3(ix.w,x)-v;
    __global const float* d=dm0+i*9;
    const float3 f0=mulcol(a,b,c,d[0],d[3],d[6]), f1=mulcol(a,b,c,d[1],d[4],d[7]), f2=mulcol(a,b,c,d[2],d[5],d[8]);
    const float3 c0=cross3(f1,f2),c1=cross3(f2,f0),c2=cross3(f0,f1);
    float pressure=lam*((dot3(f0,c0)-1.0f)-(mu/lam));
    float3 h0=vol[i]*(mu*f0+pressure*c0),h1=vol[i]*(mu*f1+pressure*c1),h2=vol[i]*(mu*f2+pressure*c2);
    const float3 j=mulcol(h0,h1,h2,d[0],d[1],d[2]), k=mulcol(h0,h1,h2,d[3],d[4],d[5]), l=mulcol(h0,h1,h2,d[6],d[7],d[8]);
    vstore3(((-j)-k)-l,4*i+0,slots);
    vstore3(j,4*i+1,slots);
    vstore3(k,4*i+2,slots);
    vstore3(l,4*i+3,slots);
}
__kernel void tet_gather(__global const int* off,__global const int* ix,__global const float* slots,
                         __global const float* base,__global float* out) {
    size_t j=get_global_id(0);
    float3 y=vload3(j,base);
    for(int q=off[j];q<off[j+1];++q) y=y+vload3(ix[q],slots);
    vstore3(y,j,out);
}

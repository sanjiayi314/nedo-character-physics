// SPDX-License-Identifier: Apache-2.0
// NeDO optimizer arithmetic port: original NeDO/Warp and frozen compatibility work.
// oneDNN 3.3.2 AVX2 GELU reference and coefficients: Intel/oneDNN contributors, Apache-2.0.
// PyTorch 2.2.1 AVX2 RowwiseMoments numerical order: PyTorch contributors.
#pragma OPENCL FP_CONTRACT OFF

// Physically resident stats between kernels. All products and following additions
// round separately as in the locked 96-wide CPU LayerNorm; no tile reshuffling.
__kernel void ln96_stats(__global const float *x, __global float2 *stats,
                         __global const float *eps, uint rows_per_layer) {
    const size_t row=get_global_id(0), base=row*96u;
    float mean=0.0f, ss=0.0f;
    for (int lane=0; lane<8; ++lane) {
        float a=0.0f, acc=0.0f;
        for (int r=0; r<12; ++r) {
            const float t=x[base+8*r+lane];
            const float delta=t-a;
            const float k=1.0f/(float)(r+1);
            a=(delta*k)+a;
            acc=(delta*(t-a))+acc;
        }
        const float c=12.0f/(float)((lane+1)*12);
        const float d=a-mean;
        mean=(c*d)+mean;
        const float d2=d*d;
        const float dc=d2*c;
        const float dv=dc*(float)(lane*12);
        ss=ss+(acc+dv);
    }
    const float epsilon=eps[row/(size_t)rows_per_layer];
    const float rstd=1.0f/sqrt((ss/96.0f)+epsilon);
    stats[row]=(float2)(mean,rstd);
}

__kernel void ln96_affine(__global const float *x, __global const float2 *stats,
                          __global const float *gamma, __global const float *beta,
                          __global float *y, uint rows_per_layer) {
    const size_t idx=get_global_id(0), row=idx/96u;
    const uint col=(uint)(idx%96u);
    const size_t p=(row/(size_t)rows_per_layer)*96u+col;
    const float2 a=stats[row];
    const float n=(x[idx]-a.x)*a.y;
    y[idx]=(n*gamma[p])+beta[p];
}

static inline float onednn_exp(float a) {
    const float lo=as_float((uint)0xc2aeac50), hi=as_float((uint)0x42b17218);
    const float x=clamp(a,lo,hi);
    const float n=floor((x*as_float((uint)0x3fb8aa3b))+0.5f);
    const float z=fma(-n,as_float((uint)0x3f317218),x);
    float t=as_float((uint)0x3c07cfce);
    t=fma(t,z,as_float((uint)0x3d2b9d0d));
    t=fma(t,z,as_float((uint)0x3e2aad40));
    t=fma(t,z,as_float((uint)0x3efffee3));
    t=fma(t,z,as_float((uint)0x3f7ffffb));
    t=fma(t,z,1.0f);
    float scale=as_float(((uint)(convert_int_rtz(n)+126))<<23);
    if (a<lo) scale=0.0f;
    return (t*scale)*2.0f;
}
static inline float onednn_gelu(float a) {
    const float y=a*as_float((uint)0x3f3504f3);
    const float t=1.0f/fma(as_float((uint)0x3ea7ba05),fabs(y),1.0f);
    float p=as_float((uint)0x3f87dc22);
    p=fma(p,t,as_float((uint)0xbfba00e3));
    p=fma(p,t,as_float((uint)0x3fb5f0e3));
    p=fma(p,t,as_float((uint)0xbe91a98e));
    p=fma(p,t,as_float((uint)0x3e827906));
    const float s=(-onednn_exp(-(y*y)))*t;
    const float e0=fma(s,p,1.0f);
    const float e=as_float(as_uint(e0)^(as_uint(a)&((uint)0x80000000)));
    const float h=0.5f*a;
    return fma(h,e,h);
}

// Independent same-input boundary from the saved CPU MLP0 to GELU. This proof
// does not claim that the probe's LayerNorm produced these preactivations.
__kernel void gelu_onednn_221(__global const float *x, __global float *y) {
    const size_t i=get_global_id(0);
    y[i]=onednn_gelu(x[i]);
}


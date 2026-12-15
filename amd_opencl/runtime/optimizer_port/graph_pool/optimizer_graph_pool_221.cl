// SPDX-License-Identifier: Apache-2.0
// NeDO frozen compatdatboth221 CSR mean and radix-16 per-domain mean.
#pragma OPENCL FP_CONTRACT OFF

__kernel void csr_graph96(__global const float *x,__global const int *row,
                          __global const int *src,__global float *y) {
    const size_t i=get_global_id(0), r=i/96u, c=i%96u;
    const int lo=row[r], hi=row[r+1];
    float total=0.0f;
    for (int k=lo;k<hi;++k) total+=x[(size_t)src[k]*96u+c];
    y[i]=total/(float)max(hi-lo,1);
}

__kernel void domain_pool96(__global const float *x,__global const int *off,__global float *y) {
    const size_t i=get_global_id(0), s=i/96u, c=i%96u;
    const int lo=off[s],hi=off[s+1];
    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f;
    for (int j=lo;j<hi;++j) {
        a0+=x[(size_t)j*96u+c];
        const int mask=j-lo+1;
        if (mask%16==0) {
            a1+=a0; a0=0.0f;
            if (mask%256==0) {
                a2+=a1; a1=0.0f;
                if (mask%4096==0) {
                    a3+=a2; a2=0.0f;
                    if (mask%65536==0) {
                        a4+=a3; a3=0.0f;
                    }
                }
            }
        }
    }
    y[i]=((((a0+a1)+a2)+a3)+a4)/(float)(hi-lo);
}


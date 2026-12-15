// SPDX-License-Identifier: Apache-2.0
// Finite-window translation of the project's CPU-compatible SiLU equation.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

static inline int ties_even(double x) {
    int n=convert_int_rtz(x);
    const double r=x-(double)n;
    if (r>0.5 || (r==0.5 && n%2!=0)) ++n;
    else if (r< -0.5 || (r== -0.5 && n%2!=0)) --n;
    return n;
}
static inline float crt_expf(float a,__global const double *table) {
    if (!isfinite(a)) return exp(a); // Outside the signed finite cut.
    const double v=convert_double(a);
    const double s=v*0x1.71547652b82fep+6;
    if (s>=8192.0) return exp(a); // Outside the signed finite cut.
    if (s< -9600.0) return 0.0f;
    const int k=ties_even(s), j=k&63;
    const double t=table[j];
    const double r=fma(-(double)k,0x1.62e42fefa39efp-7,v);
    const double p=fma(r*r,fma(r,0x1.5555555555555p-3,0.5),r);
    const int e=(k-j)/64; // exact integer multiple, equivalent to the original arithmetic right shift.
    const double scale=as_double(((ulong)(e+1023))<<52);
    return convert_float_rte(fma(t,p,t)*scale);
}
__kernel void silu_f64_ref221(__global const float *x,__global const double *table,__global float *y) {
    const size_t i=get_global_id(0);
    const float a=x[i];
    y[i]=a/(1.0f+crt_expf(-a,table));
}


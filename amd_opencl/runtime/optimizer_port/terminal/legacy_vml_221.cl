// SPDX-License-Identifier: Apache-2.0
// OpenCL port of NeDO's locally generated binary32 compatibility catalogues.
// No CUDA, proprietary bitcode, generated PTX, DLL coefficients or model data.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

// Packed table: bucket starts (nb+1 words), sorted magnitude keys, the
// positive-argument result words, then the negative-argument result words.
// Result words are raw binary32, including sign and zero, not corrections
// calculated against the OpenCL implementation.
static inline int nedo_vml_221_lookup(float arg,__global const uint *table,
                                      int first,int last,int rows,float *value) {
    const uint raw=as_uint(arg), key=raw&0x7fffffffu;
    const int nb=last-first+1, header=nb+1, slot=(int)(key>>16)-first;
    if (slot<0 || slot>=nb) return 0;
    int lo=(int)table[slot],hi=(int)table[slot+1];
    while (lo<hi) {
        const int mid=lo+(hi-lo)/2;
        const uint h=table[header+mid];
        if (h<key) lo=mid+1;
        else if (h>key) hi=mid;
        else {
            const int sign=(raw&0x80000000u)!=0;
            *value=as_float(table[header+rows+mid+sign*rows]);
            return 1;
        }
    }
    return 0;
}

static inline float nedo_tanh221(float x,__global const uint *table) {
    float y;
    if (nedo_vml_221_lookup(x,table,0x3800,0x4180,85405,&y)) return y;
    return convert_float_rte(tanh((double)x));
}

static inline float nedo_exp221(float x,__global const uint *table) {
    float y;
    if (nedo_vml_221_lookup(x,table,0x3200,0x4200,2705008,&y)) return y;
    return convert_float_rte(exp((double)x));
}


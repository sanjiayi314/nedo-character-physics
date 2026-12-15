// SPDX-License-Identifier: Apache-2.0
#pragma OPENCL FP_CONTRACT OFF
static inline float nedo_sqrt_rms221(float x,__global const uchar* lut) {
    float y=sqrt(x); uint bits=as_uint(x);
    if(bits<0x00800000u||bits>=0x40800000u) return y;
    uint i=(bits&0x007fffffu)|((((bits>>23)+1u)&1u)<<23);
    uint q=(lut[i>>2]>>((i&3u)<<1))&3u;
    if(q==1u) return as_float(as_uint(y)+1u);
    if(q==2u) return as_float(as_uint(y)-1u);
    return y;
}
static inline float square_at(int flat,int lo,__global const int* ids,__global const int* pinned,__global const float* g,float peak) {
    int i=ids[lo+flat/3];
    float a=pinned[i]==0?g[3*i+(flat%3)]/peak:0.0f;
    return a*a;
}
__kernel void rms_iteration221(__global const int* off,__global const int* ids,__global const int* pinned,
    __global const float* g,__global const uchar* sqrt_lut,__global float* rms,__global float* diagnostic_sum,
    volatile __global int* err,int record_sum) {
    const size_t slot=get_global_id(0);
    const int lo=off[slot],hi=off[slot+1];
    int count=0;float peak=0.0f;
    for(int j=lo;j<hi;++j) {
        int i=ids[j];float3 v=vload3(i,g);
        if(!all(isfinite(v))) atomic_max(err,1);
        if(pinned[i]==0) {peak=fmax(peak,fmax(fabs(v.x),fmax(fabs(v.y),fabs(v.z))));count+=3;}
    }
    float ss=0.0f;
    if(peak>0.0f) {
      int n=(hi-lo)*3, vectors=n/8, groups=vectors/4;
      for(int j=vectors*8;j<n;++j) ss=ss+square_at(j,lo,ids,pinned,g,peak);
      for(int lane=0;lane<8;++lane) {
        float4 a0=(float4)(0.0f),a1=a0,a2=a0,a3=a0,a4=a0;
        for(int j=0;j<groups;++j) {
            int t=32*j+lane;
            a0.x=a0.x+square_at(t,lo,ids,pinned,g,peak);
            a0.y=a0.y+square_at(t+8,lo,ids,pinned,g,peak);
            a0.z=a0.z+square_at(t+16,lo,ids,pinned,g,peak);
            a0.w=a0.w+square_at(t+24,lo,ids,pinned,g,peak);
            int u=j+1;
            if(u%16==0) {
                a1=a1+a0;a0=(float4)(0.0f);
                if(u%256==0) {
                    a2=a2+a1;a1=(float4)(0.0f);
                    if(u%4096==0) {
                        a3=a3+a2;a2=(float4)(0.0f);
                        if(u%65536==0) {a4=a4+a3;a3=(float4)(0.0f);}
                    }
                }
            }
        }
        a0=(((a0+a1)+a2)+a3)+a4;
        for(int j=groups*4;j<vectors;++j) a0.x=a0.x+square_at(j*8+lane,lo,ids,pinned,g,peak);
        ss=ss+(((a0.x+a0.y)+a0.z)+a0.w);
      }
    }
    const float tiny=0x1.0p-126f;
    float ms=ss/convert_float_rte(max(count,1));
    rms[slot]=fmax(peak*nedo_sqrt_rms221(fmax(ms,tiny),sqrt_lut),tiny);
    if(record_sum) diagnostic_sum[slot]=ss;
}

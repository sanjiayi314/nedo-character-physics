// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Source-level port of NeDO collision/body.py:triangle_closest_point,
// collision/separators.py:VT specialization, and collision/dat.py:active VT path.
// Preserve the bounds, candidate ordering, strict comparisons, and clip arithmetic.
#pragma OPENCL FP_CONTRACT OFF
#define TINY 1.0e-9f
#define TINY2 (TINY*TINY)
#define SHAPE_EPS 1.0e-6f
#define ULP4 (4.0f*1.1920929e-7f)
#define MARGIN (1.0f/0.94f)
#define ROW 17

typedef struct { int valid; float3 normal, support; float gap; } PlaneAxis;

static inline float dot3(float3 a, float3 b) {
    return (a.x*b.x + a.y*b.y) + a.z*b.z;
}
static inline float lensq(float3 a) { return dot3(a,a); }
static inline float max3(float3 a) { return fmax(fmax(a.x,a.y),a.z); }
static inline float3 cross3(float3 a, float3 b) {
    return (float3)(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
static inline float sep_eps(float scale) { return fmax(SHAPE_EPS, ULP4*scale); }

static inline void store_expanded(float3 lo, float3 hi, float motion, size_t i, __global float* bounds) {
    const float scale=fmax(1.0f,fmax(max3(fabs(lo)),max3(fabs(hi))));
    const float pad=((motion+24.0f*sep_eps(scale))+0.01f*max3(hi-lo))*MARGIN+1.0e-5f*scale;
    vstore3(lo-pad,2*i,bounds);
    vstore3(hi+pad,2*i+1,bounds);
}

__kernel void init_vt_projection(__global const float* current, __global const float* proposed,
                                  __global float* delta, __global float* bounds, __global uint* fractions) {
    const size_t i=get_global_id(0);
    const float3 pos=vload3(i,current);
    const float3 d=vload3(i,proposed)-pos;
    vstore3(d,i,delta);
    store_expanded(pos,pos,sqrt(lensq(d)),i,bounds);
    fractions[i]=as_uint(1.0f);
}

__kernel void build_vt_face_bounds(__global const float* x, __global const float* d,
                                   __global const int* faces, __global float* bounds) {
    const size_t i=get_global_id(0);
    const int3 abc=vload3(i,faces);
    const float3 a=vload3(abc.x,x),b=vload3(abc.y,x),c=vload3(abc.z,x);
    const float3 lo=fmin(a,fmin(b,c)),hi=fmax(a,fmax(b,c));
    const float motion=sqrt(fmax(lensq(vload3(abc.x,d)),
                                   fmax(lensq(vload3(abc.y,d)),lensq(vload3(abc.z,d)))));
    store_expanded(lo,hi,motion,i,bounds);
}

static inline int separated(float3 lo0,float3 hi0,float3 lo1,float3 hi1) {
    return hi0.x<lo1.x || hi1.x<lo0.x || hi0.y<lo1.y || hi1.y<lo0.y ||
           hi0.z<lo1.z || hi1.z<lo0.z;
}

static inline float3 triangle_closest(float3 a,float3 b,float3 c,float3 p) {
    const float3 ab=b-a,ac=c-a,ap=p-a;
    const float3 n=cross3(ab,ac);
    const float a2=lensq(n);
    if (a2>0.0f) {
        const float v=dot3(cross3(ap,ac),n)/a2;
        const float w=dot3(cross3(ab,ap),n)/a2;
        const float u=(1.0f-v)-w;
        if (fmin(fmin(u,v),w)>=0.0f) return (a+v*ab)+w*ac;
    }
    const float3 tri[3]={a,b,c};
    float3 closest=a;
    float best=lensq(p-a);
    for (int j=0;j<3;++j) {
        const float3 d=tri[(j+1)%3]-tri[j];
        const float length_sq=lensq(d);
        if (length_sq>0.0f) {
            const float t=clamp(dot3(p-tri[j],d)/length_sq,0.0f,1.0f);
            const float3 point=tri[j]+t*d;
            const float distance=lensq(p-point);
            if (distance<best) {best=distance;closest=point;}
        }
    }
    return closest;
}

static inline PlaneAxis certify_vt(float3 raw,float3 v,float3 a,float3 b,float3 c) {
    PlaneAxis r={0,(float3)(0.0f),a,0.0f};
    const float mag=sqrt(lensq(raw));
    if (mag<=TINY) return r;
    r.normal=raw/mag;
    const float plus=dot3(r.normal,v-a);
    float minus=0.0f;
    const float proj_b=dot3(r.normal,b-a);
    if (proj_b>minus) {minus=proj_b;r.support=b;}
    const float proj_c=dot3(r.normal,c-a);
    if (proj_c>minus) {minus=proj_c;r.support=c;}
    r.gap=plus-minus;
    r.valid=r.gap>0.0f;
    return r;
}
static inline PlaneAxis unoriented(float3 raw,float3 v,float3 a,float3 b,float3 c) {
    PlaneAxis q=certify_vt(raw,v,a,b,c);
    if (q.valid) return q;
    return certify_vt(-raw,v,a,b,c);
}

static inline float3 feature_cross(float3 u,float3 v) {
    const float u2=lensq(u),v2=lensq(v);
    if (u2<=TINY2 || v2<=TINY2) return (float3)(0.0f);
    const float3 cr=cross3(u,v);
    const float c2=lensq(cr);
    if (c2<=(1.0e-8f*u2)*v2) return (float3)(0.0f);
    return cr/sqrt(c2);
}

static inline PlaneAxis vt_separator(float3 v,float3 a,float3 b,float3 c,float eps) {
    const float3 raw=v-triangle_closest(a,b,c,v);
    PlaneAxis best=unoriented(raw,v,a,b,c);
    if (best.valid && best.gap>=2.0f*eps) return best;
    if (!best.valid) {
        const PlaneAxis empty={0,(float3)(0.0f),a,0.0f};
        best=empty;
    }
    const float3 ab=b-a,ac=c-a;
    const float3 n=feature_cross(ab,ac);
    for (int j=0;j<4;++j) {
        float3 axis=n;
        if (j==1) axis=cross3(n,ab);
        if (j==2) axis=cross3(n,ac);
        if (j==3) axis=cross3(n,c-b);
        const PlaneAxis q=unoriented(axis,v,a,b,c);
        if (q.valid && q.gap>best.gap) best=q;
    }
    return best;
}

static inline float truncation(float3 v,float3 d,float3 normal,float3 plane,float gamma,float eps) {
    const float s0=dot3(normal,v-plane)-eps;
    const float s1=s0+dot3(normal,d);
    if (s0<0.0f) return s1>=s0 ? 1.0f : 0.0f;
    if (s1>=0.0f) return 1.0f;
    return clamp((s0/(s0-s1))*gamma,0.0f,1.0f);
}
static inline void clip_min(volatile __global uint* dst,float x,volatile __global uint* fault) {
    // This witness fails, rather than canonicalizing signed zeros or bad values.
    if (!isfinite(x) || x<0.0f || x>1.0f || as_uint(x)==0x80000000u) {
        atomic_or(fault,1u);
        return;
    }
    if (!(x<1.0f)) return;
    uint old=atomic_add(dst,0u);
    while (x<as_float(old)) {
        const uint prior=atomic_cmpxchg(dst,old,as_uint(x));
        if (prior==old) break;
        old=prior;
    }
}

__kernel void vt_dat_trace(__global const float* x,__global const float* d,
                           __global const int* faces,__global const int2* pairs,
                           __global const float* vb,__global const float* fb,
                           volatile __global uint* fractions,volatile __global uint* fault,
                           __global float* diagnostics,float gamma) {
    const size_t row=get_global_id(0);
    const int2 pair=pairs[row];
    const int v=pair.x,f=pair.y;
    __global float* out=diagnostics+row*ROW;
    for (uint i=0;i<13u;++i) out[i]=0.0f;
    vstore4((float4)(1.0f),0,out+13);
    if (separated(vload3(2*v,vb),vload3(2*v+1,vb),vload3(2*f,fb),vload3(2*f+1,fb))) return;

    const int3 q=vload3(f,faces);
    const float3 dv=vload3(v,d),da=vload3(q.x,d),db=vload3(q.y,d),dc=vload3(q.z,d);
    if (lensq(dv)==0.0f && lensq(da)==0.0f && lensq(db)==0.0f && lensq(dc)==0.0f) return;

    const float3 p=vload3(v,x),a=vload3(q.x,x),b=vload3(q.y,x),c=vload3(q.z,x);
    const float eps=sep_eps(fmax(1.0f,fmax(fmax(max3(fabs(p)),max3(fabs(a))),
                                               fmax(max3(fabs(b)),max3(fabs(c))))));
    const PlaneAxis s=vt_separator(p,a,b,c,eps);
    out[0]=1.0f; out[1]=s.gap; out[2]=eps;
    if (s.gap<=0.0f) return;

    const float3 n=s.normal;
    const float approach_v=fmax(-dot3(n,dv),0.0f);
    const float approach_t=fmax(fmax(dot3(n,da),dot3(n,db)),fmax(dot3(n,dc),0.0f));
    float ratio=0.5f;
    if (s.gap>=2.0f*eps) {
        const float total=approach_v+approach_t;
        if (total>0.0f) ratio=approach_t/total;
        const float low=fmax(0.05f,eps/s.gap);
        ratio=clamp(ratio,low,1.0f-low);
    }
    const float3 plane=s.support+(ratio*s.gap)*n;
    const float4 raw=(float4)(truncation(p,dv,n,plane,gamma,eps),truncation(a,da,-n,plane,gamma,eps),
                              truncation(b,db,-n,plane,gamma,eps),truncation(c,dc,-n,plane,gamma,eps));
    out[0]=2.0f;out[3]=ratio;
    vstore3(n,0,out+4);vstore3(s.support,0,out+7);vstore3(plane,0,out+10);vstore4(raw,0,out+13);
    clip_min(fractions+v,raw.x,fault);clip_min(fractions+q.x,raw.y,fault);
    clip_min(fractions+q.y,raw.z,fault);clip_min(fractions+q.z,raw.w,fault);
}

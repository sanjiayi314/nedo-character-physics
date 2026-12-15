// SPDX-License-Identifier: Apache-2.0
// NeDO source: Newton Developers (2025-2026), Apache-2.0.
// Warp geometric built-ins: NVIDIA Corporation & Affiliates (2022-2026), Apache-2.0.
// OpenCL translation of the directed edge-only DAT path. No CUDA-derived object code.
#pragma OPENCL FP_CONTRACT OFF

#define SMALL_LEN_EPS 1.0e-9f
#define SMALL_LEN_SQ (SMALL_LEN_EPS * SMALL_LEN_EPS)
#define SEPARATION_EPS 1.0e-6f
#define FP32_EPS 1.1920929e-7f
#define ULP_FACTOR 4.0f
#define MARGIN_SCALE (1.0f / 0.94f)
#define ROW_WORDS 17u

typedef struct { float3 lo, hi; } Bounds;
typedef struct { int valid; float3 n, support; float gap; } Separator;

static inline float dot3(float3 a, float3 b) {
    return (a.x*b.x + a.y*b.y) + a.z*b.z;
}
static inline float len_sq(float3 a) { return dot3(a,a); }
static inline float max3(float3 a) { return fmax(fmax(a.x,a.y),a.z); }
static inline float3 cross3(float3 a, float3 b) {
    return (float3)(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
static inline float separation_eps(float scale) {
    return fmax(SEPARATION_EPS, (ULP_FACTOR * FP32_EPS) * scale);
}
static inline float2 closest_point_edge_edge(float3 p1, float3 q1, float3 p2, float3 q2);

static inline float diff_product(float a,float b,float c,float d) {
    const float cd = c*d;
    const float diff = fma(a,b,-cd);   // preserve the upstream explicit compensation
    const float err = fma(-c,d,cd);
    return diff+err;
}
static inline float2 closest_point_edge_edge(float3 p1, float3 q1, float3 p2, float3 q2) {
    const float3 d1=q1-p1, d2=q2-p2, r=p1-p2;
    const float a=dot3(d1,d1), e=dot3(d2,d2), f=dot3(d2,r);
    float s=0.0f, t=0.0f;
    const int degen1=(a<=SMALL_LEN_SQ), degen2=(e<=SMALL_LEN_SQ);
    if (degen1 && degen2) {
        // both points
    } else if (degen1) {
        t=clamp(f/e,0.0f,1.0f);
    } else if (degen2) {
        s=clamp(-dot3(d1,r)/a,0.0f,1.0f);
    } else {
        const float c=dot3(d1,r), b=dot3(d1,d2);
        const float denom=diff_product(a,e,b,b);
        float s0=0.0f;
        if (denom>0.0f) s0=clamp(diff_product(b,f,c,e)/denom,0.0f,1.0f);
        const float t0=(b*s0+f)/e;
        if (t0<0.0f) {
            s=clamp(-c/a,0.0f,1.0f);
        } else if (t0>1.0f) {
            s=clamp((b-c)/a,0.0f,1.0f);
            t=1.0f;
        } else {
            s=s0;
            t=t0;
        }
    }
    // The upstream distance (third component) is not consumed by EE's separator.
    return (float2)(s,t);
}

static inline Bounds edge_bounds(float3 a,float3 b,float3 da,float3 db) {
    const float3 lo=fmin(a,b), hi=fmax(a,b);
    const float motion=sqrt(fmax(len_sq(da),len_sq(db)));
    const float scale=fmax(1.0f,fmax(max3(fabs(lo)),max3(fabs(hi))));
    const float extent=max3(hi-lo);
    const float pad=((motion+24.0f*separation_eps(scale))+0.01f*extent)*MARGIN_SCALE+1.0e-5f*scale;
    const Bounds result={lo-(float3)(pad),hi+(float3)(pad)};
    return result;
}
static inline int aabbs_separated(float3 lo0,float3 hi0,float3 lo1,float3 hi1) {
    return hi0.x<lo1.x || hi1.x<lo0.x || hi0.y<lo1.y || hi1.y<lo0.y ||
           hi0.z<lo1.z || hi1.z<lo0.z;
}

static inline Separator certify(float3 axis,float3 a0,float3 a1,float3 b0,float3 b1) {
    const float mag=sqrt(len_sq(axis));
    Separator v={0,(float3)(0.0f),b0,0.0f};
    if (mag<=SMALL_LEN_EPS) return v;
    const float3 n=axis/mag;
    float pos_min=dot3(n,a0-b0);
    const float proj=dot3(n,a1-b0);
    if (proj<pos_min) pos_min=proj;
    const float cand=dot3(n,b1-b0);
    float neg_max=0.0f;
    if (cand>neg_max) { neg_max=cand; v.support=b1; }
    v.gap=pos_min-neg_max;
    v.valid=v.gap>0.0f;
    v.n=n;
    return v;
}
static inline Separator certify_unoriented(float3 axis,float3 a0,float3 a1,float3 b0,float3 b1) {
    Separator v=certify(axis,a0,a1,b0,b1);
    if (v.valid) return v;
    return certify(-axis,a0,a1,b0,b1);
}
static inline float3 feature_cross(float3 u,float3 v) {
    const float u2=len_sq(u),v2=len_sq(v);
    if (u2<=SMALL_LEN_SQ || v2<=SMALL_LEN_SQ) return (float3)(0.0f);
    const float3 c=cross3(u,v);
    const float c2=len_sq(c);
    if (c2<=(1.0e-8f*u2)*v2) return (float3)(0.0f);
    return c/sqrt(c2);
}
static inline float3 closest_on_segment(float3 p,float3 a,float3 b) {
    const float3 d=b-a;
    const float d2=len_sq(d);
    if (d2<=SMALL_LEN_SQ) return a;
    if (len_sq(p-a)<=len_sq(p-b)) {
        const float t=clamp(dot3(p-a,d)/d2,0.0f,1.0f);
        return a+t*d;
    }
    const float t=clamp(dot3(p-b,-d)/d2,0.0f,1.0f);
    return b-t*d;
}

static inline Separator ee_separator(float3 a0,float3 a1,float3 b0,float3 b1,float eps) {
    const float3 da=a1-a0, db=b1-b0;
    const float2 st=closest_point_edge_edge(a0,a1,b0,b1);
    const float3 axis0=((a0+st.x*da)-b0)-st.y*db;
    Separator best=certify_unoriented(axis0,a0,a1,b0,b1);
    if (best.valid && best.gap>=2.0f*eps) return best;
    if (!best.valid) best.gap=0.0f;
    const float da2=len_sq(da), db2=len_sq(db);
    const float3 axis_cross=feature_cross(db,da);
    for (int i=1;i<8;++i) {
        float3 axis=axis_cross;
        if (i==2) axis=a0-closest_on_segment(a0,b0,b1);
        else if (i==3) axis=a1-closest_on_segment(a1,b0,b1);
        else if (i==4) axis=closest_on_segment(b0,a0,a1)-b0;
        else if (i==5) axis=closest_on_segment(b1,a0,a1)-b1;
        else if (i==6) {
            axis=(float3)(0.0f);
            if (da2>SMALL_LEN_SQ) axis=axis0-(dot3(axis0,da)/da2)*da;
        } else if (i==7) {
            axis=(float3)(0.0f);
            if (db2>SMALL_LEN_SQ) axis=axis0-(dot3(axis0,db)/db2)*db;
        }
        const Separator v=certify_unoriented(axis,a0,a1,b0,b1);
        if (v.valid && v.gap>best.gap) best=v;
    }
    return best;
}
static inline float truncation(float3 v,float3 dv,float3 n,float3 plane,float gamma,float eps) {
    const float s0=dot3(n,v-plane)-eps;
    const float s1=s0+dot3(n,dv);
    if (s0<0.0f) return s1>=s0 ? 1.0f : 0.0f;
    if (s1>=0.0f) return 1.0f;
    return clamp((s0/(s0-s1))*gamma,0.0f,1.0f);
}
static inline void clip_min(volatile __global uint* fractions,int i,float x) {
    if (!(x<1.0f)) return;
    volatile __global uint* dst=fractions+i;
    uint old=atomic_add(dst,0u);
    while (x<as_float(old)) {
        const uint prior=atomic_cmpxchg(dst,old,as_uint(x));
        if (prior==old) break;
        old=prior;
    }
}

__kernel void build_ee_bounds(__global const float* x,__global const float* d,
                              __global const int2* edges,__global float* bounds) {
    const size_t i=get_global_id(0);
    const int2 ab=edges[i];
    const Bounds e=edge_bounds(vload3(ab.x,x),vload3(ab.y,x),vload3(ab.x,d),vload3(ab.y,d));
    vstore3(e.lo,2*i,bounds);
    vstore3(e.hi,2*i+1,bounds);
}

__kernel void ee_dat_trace(__global const float* x,__global const float* d,
                           __global const int2* edges,__global const int2* pairs,
                           __global const float* bounds,volatile __global uint* fractions,
                           __global float* diagnostics,float gamma) {
    const size_t i=get_global_id(0);
    const int2 ids=pairs[i];
    const int2 ea=edges[ids.x],eb=edges[ids.y];
    __global float* out=diagnostics+i*ROW_WORDS;
    for (uint k=0;k<13u;++k) out[k]=0.0f;
    vstore4((float4)(1.0f),0,out+13);
    if (aabbs_separated(vload3(2*ids.x,bounds),vload3(2*ids.x+1,bounds),
                        vload3(2*ids.y,bounds),vload3(2*ids.y+1,bounds))) return;
    const float3 da0=vload3(ea.x,d), da1=vload3(ea.y,d), db0=vload3(eb.x,d), db1=vload3(eb.y,d);
    if (len_sq(da0)==0.0f && len_sq(da1)==0.0f && len_sq(db0)==0.0f && len_sq(db1)==0.0f) return;
    const float3 a0=vload3(ea.x,x),a1=vload3(ea.y,x),b0=vload3(eb.x,x),b1=vload3(eb.y,x);
    const float first=fmax(max3(fabs(a0)),max3(fabs(a1)));
    const float second=fmax(max3(fabs(b0)),max3(fabs(b1)));
    const float eps=separation_eps(fmax(1.0f,fmax(first,second)));
    const Separator sep=ee_separator(a0,a1,b0,b1,eps);
    out[0]=1.0f;
    out[1]=sep.gap;
    out[2]=eps;
    if (sep.gap<=0.0f) return;
    const float3 n=sep.n;
    const float aa=max3((float3)(-dot3(n,da0),-dot3(n,da1),0.0f));
    const float bb=max3((float3)(dot3(n,db0),dot3(n,db1),0.0f));
    float ratio=0.5f;
    if (sep.gap>=2.0f*eps) {
        const float total=aa+bb;
        if (total>0.0f) ratio=bb/total;
        const float lo=fmax(0.05f,eps/sep.gap);
        ratio=clamp(ratio,lo,1.0f-lo);
    }
    const float3 plane=sep.support+(ratio*sep.gap)*n;
    const float4 t=(float4)(truncation(a0,da0,n,plane,gamma,eps),truncation(a1,da1,n,plane,gamma,eps),
                            truncation(b0,db0,-n,plane,gamma,eps),truncation(b1,db1,-n,plane,gamma,eps));
    out[0]=2.0f; out[3]=ratio;
    vstore3(n,0,out+4);
    vstore3(sep.support,0,out+7);
    vstore3(plane,0,out+10);
    vstore4(t,0,out+13);
    clip_min(fractions,ea.x,t.x); clip_min(fractions,ea.y,t.y);
    clip_min(fractions,eb.x,t.z); clip_min(fractions,eb.y,t.w);
}


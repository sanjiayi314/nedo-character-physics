/* SPDX-License-Identifier: Apache-2.0
 * Ordered NeDO edge/edge CONTACT GRADIENT only; no DAT, no threshold changes.
 * Sources: zhojyu/nedo 50b39c715a5c energy/kernels.py, energy/contact.py,
 * collision/separators.py (Newton Developers), and NVIDIA Warp v1.18.0
 * native/intersect.h closest_point_edge_edge (Apache-2.0).
 * Split FP32 arithmetic except the original explicit compensated fma pair.
 * Do not use fast-relaxed-math, mad-enable, or no-signed-zeros.
 */
#pragma OPENCL FP_CONTRACT OFF

#define EG_COUNT 2
#define EG_INDEX 4
#define EG_FORCE 8
#define EG_FAULT 14
#define EG_LIMIT 2097152

static inline float3 eg_v3(float a,float b,float c)
{
    return (float3){a,b,c};
}
static inline float3 eg_zero(void) { return eg_v3(0.0f,0.0f,0.0f); }
static inline float3 eg_load(__global const float *a,int i)
{
    const size_t p=3*(size_t)i;
    return eg_v3(a[p],a[p+1],a[p+2]);
}
static inline void eg_store(__global float *a,int i,float3 z)
{
    const size_t p=3*(size_t)i;
    a[p]=z.x; a[p+1]=z.y; a[p+2]=z.z;
}
static inline float eg_dot(float3 a,float3 b)
{
    return (a.x*b.x+a.y*b.y)+a.z*b.z;
}
static inline float eg_len(float3 p) { return sqrt(eg_dot(p,p)); }
static inline float eg_max3(float3 a) { return fmax(fmax(a.x,a.y),a.z); }
static inline float3 eg_abs(float3 a) { return eg_v3(fabs(a.x),fabs(a.y),fabs(a.z)); }
static inline float3 eg_min(float3 a,float3 b)
{
    return eg_v3(fmin(a.x,b.x),fmin(a.y,b.y),fmin(a.z,b.z));
}
static inline float3 eg_max(float3 a,float3 b)
{
    return eg_v3(fmax(a.x,b.x),fmax(a.y,b.y),fmax(a.z,b.z));
}
static inline float3 eg_cross(float3 a,float3 b)
{
    return eg_v3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
static inline float eg_clamp(float a) { return fmin(fmax(a,0.0f),1.0f); }
static inline float eg_sep_eps(float mag) { return fmax(1.0e-6f,(4.0f*1.1920929e-7f)*mag); }

static inline float eg_diffprod(float a,float b,float c,float d)
{
    const float cd=c*d;
    const float first=fma(a,b,-cd);
    const float second=fma(-c,d,cd);
    return first+second;
}
static inline void eg_closest(float3 a,float3 b,float3 c,float3 d,float eps,
                              float* s,float* t)
{
    const float3 d1=b-a,d2=d-c,r=a-c;
    const float aa=eg_dot(d1,d1),ee=eg_dot(d2,d2),ff=eg_dot(d2,r);
    const int deg1=aa<=eps,deg2=ee<=eps; /* raw edge_eps against squared lengths */
    *s=0.0f; *t=0.0f;
    if (deg1&&deg2) return;
    if (deg1) { *t=eg_clamp(ff/ee); return; }
    if (deg2) { *s=eg_clamp(-eg_dot(d1,r)/aa); return; }
    const float cc=eg_dot(d1,r),bb=eg_dot(d1,d2);
    const float denom=eg_diffprod(aa,ee,bb,bb);
    const float s0=denom>0.0f ? eg_clamp(eg_diffprod(bb,ff,cc,ee)/denom) : 0.0f;
    const float t0=(bb*s0+ff)/ee;
    if (t0<0.0f) *s=eg_clamp(-cc/aa);
    else if(t0>1.0f) { *s=eg_clamp((bb-cc)/aa); *t=1.0f; }
    else { *s=s0; *t=t0; }
}

static inline int eg_pair(float3 a,float3 b,float3 c,float3 d,float radius,float edge_eps,
                          float3* separation,float* s,float* t)
{
    const float3 l1=eg_min(a,b),u1=eg_max(a,b),l2=eg_min(c,d),u2=eg_max(c,d);
    float mag=fmax(1.0f,fmax(eg_max3(eg_abs(l1)),eg_max3(eg_abs(u1))));
    mag=fmax(mag,fmax(eg_max3(eg_abs(l2)),eg_max3(eg_abs(u2))));
    const float cut=radius+40.0f*eg_sep_eps(mag);
    const float3 gap=eg_max(eg_max(l1-u2,l2-u1),eg_zero());
    if(eg_dot(gap,gap)>cut*cut) return 0;
    const float3 ab=b-a,cd=d-c,axis=eg_cross(ab,cd);
    const float axis2=eg_dot(axis,axis);
    const float bax=eg_dot(ab,axis),cax=eg_dot(c-a,axis),dax=eg_dot(d-a,axis);
    const float sepax=fmax(0.0f,fmax(fmin(0.0f,bax)-fmax(cax,dax),
                                     fmin(cax,dax)-fmax(0.0f,bax)));
    if(axis2>(1.0e-8f*eg_dot(ab,ab))*eg_dot(cd,cd) && sepax*sepax>(cut*cut)*axis2)
        return 0;
    eg_closest(a,b,c,d,edge_eps,s,t);
    *separation=(a+(*s)*ab)-(c+(*t)*cd);
    return 1;
}

static inline int eg_force(__global const float *x,__global const float *previous,
                           const int ids[4], const float weights[4], float3 sep,
                           float radius,float stiffness,float mu,float eps,float3* result)
{
    const float dist=eg_len(sep);
    if(!isfinite(dist)||dist>=radius) return 0;
    const float pen=fmax(radius-dist,0.0f);
    float load=(stiffness*(pen/radius))*pen;
    float3 normal=eg_zero();
    if(dist>0.0f) normal=sep/dist;
    else load=0.0f;
    float3 relative=eg_zero();
    for (int i=0;i<4;++i)
        relative=relative+weights[i]*(eg_load(x,ids[i])-eg_load(previous,ids[i]));
    const float3 tangent=relative-eg_dot(relative,normal)*normal;
    const float slip_dist=eg_len(tangent);
    const float ratio=fmin(slip_dist/eps,1.0f);
    const float friction_load=mu*load;
    float derivative=friction_load;
    if(slip_dist<eps) derivative=(friction_load*ratio)*(2.0f-ratio);
    float3 slip=eg_zero();
    if(slip_dist>0.0f) {
        slip=derivative*(tangent/slip_dist);
        slip=slip-eg_dot(slip,normal)*normal;
    }
    *result=(-load)*normal+slip;
    return 1;
}

static inline int eg_valid_count(int n,int capacity)
{
    return capacity>=0 && capacity<=EG_LIMIT && n>=0 && n<=capacity;
}
static inline int eg_valid_id(int a,int n) { return a>=0 && a<n; }

__kernel void ee_grad_spheres(__global const float *x,__global const int *edges,
                              int edge_count,int vertex_count,__global float *spheres,
                              volatile __global int *fault)
{
    const size_t i=get_global_id(0);
    if(i>=(size_t)edge_count) return;
    const int a=edges[2*i],b=edges[2*i+1];
    if(!eg_valid_id(a,vertex_count)||!eg_valid_id(b,vertex_count)) {
        atomic_or(fault,EG_INDEX); return;
    }
    const float3 ea=eg_load(x,a),eb=eg_load(x,b),ec=0.5f*(ea+eb);
    const float er=0.5f*eg_len(eb-ea);
    const float mag=fmax(1.0f,fmax(eg_max3(eg_abs(ea)),eg_max3(eg_abs(eb))));
    spheres[4*i]=ec.x; spheres[4*i+1]=ec.y; spheres[4*i+2]=ec.z;
    spheres[4*i+3]=er+1.0e-5f*mag;
}

/* Existing shared fault is sticky; the substep caller clears it between resets,
 * never between VT and EE. Clear dictionary coverage for the live interval.
 */
__kernel void ee_grad_clear(__global const int *counts,int vt_capacity,int ee_capacity,
                            __global unsigned int *bits,__global unsigned int *groups,
                            volatile __global int *fault)
{
    const size_t lane=get_global_id(0);
    const size_t stride=get_global_size(0);
    const int vt=counts[0],ee=counts[1];
    if(!eg_valid_count(vt,vt_capacity)||!eg_valid_count(ee,ee_capacity)) {
        if(lane==0) atomic_or(fault,EG_COUNT);
        return;
    }
    const size_t nb=((size_t)ee+31u)>>5;
    const size_t ng=((size_t)ee+1023u)>>10;
    for(size_t i=lane;i<nb;i+=stride) bits[i]=0u;
    for(size_t i=lane;i<ng;i+=stride) groups[i]=0u;
}

/* Grid-stride over original edge pairs. NO compaction/remap; row retains
 * sorted broad-phase ID identity even when its contribution is inactive.
 * slots = 4*ee_capacity packed xyz FP32. bits=ceil(cap/32) group=ceil(cap/1024).
 */
__kernel void ee_grad_pair_terms(__global const float *x,__global const float *previous,
                                 __global const int *edges,__global const float *spheres,
                                 __global const int *edge_a,__global const int *edge_b,
                                 __global const int *counts,int vt_capacity,int ee_capacity,
                                 int edge_count,int vertex_count,float radius,float stiffness,
                                 float mu,float eps,float edge_eps,__global float *slots,
                                 volatile __global unsigned int *bits,
                                 volatile __global unsigned int *groups,
                                 volatile __global int *fault)
{
    const int vt=counts[0],n=counts[1];
    if(!eg_valid_count(vt,vt_capacity)||!eg_valid_count(n,ee_capacity)) return;
    const size_t stride=get_global_size(0);
    for(size_t r=get_global_id(0);r<(size_t)n;r+=stride) {
        const int row=(int)r;
        const int p=edge_a[row],q=edge_b[row];
        if(!eg_valid_id(p,edge_count)||!eg_valid_id(q,edge_count)) { atomic_or(fault,EG_INDEX); continue; }
        const size_t m=4*(size_t)p,j=4*(size_t)q;
        const float dx=spheres[m]-spheres[j],dy=spheres[m+1]-spheres[j+1],dz=spheres[m+2]-spheres[j+2];
        const float cut=spheres[m+3]+spheres[j+3]+radius;
        if(!((dx*dx+dy*dy)+dz*dz<=cut*cut)) continue;
        const int ids[4]={edges[2*p],edges[2*p+1],edges[2*q],edges[2*q+1]};
        int bad_id=0;
        for(int i=0;i<4;++i) if(!eg_valid_id(ids[i],vertex_count)) { atomic_or(fault,EG_INDEX); bad_id=1; break; }
        if(bad_id) continue;
        float3 sep=eg_zero(),force=eg_zero(); float s=0.0f,t=0.0f;
        if(!eg_pair(eg_load(x,ids[0]),eg_load(x,ids[1]),eg_load(x,ids[2]),eg_load(x,ids[3]),
                    radius,edge_eps,&sep,&s,&t)) continue;
        const float weights[4]={1.0f-s,s,t-1.0f,-t};
        if(!eg_force(x,previous,ids,weights,sep,radius,stiffness,mu,eps,&force)) continue;
        int bad_f=0;
        for(int i=0;i<4;++i) {
            const float3 v=weights[i]*force;
            if(!(isfinite(v.x)&&isfinite(v.y)&&isfinite(v.z))) { atomic_or(fault,EG_FORCE); bad_f=1; break; }
            eg_store(slots,4*row+i,v);
        }
        if(bad_f) continue;
        const unsigned int w=(unsigned int)row>>5;
        atomic_or(bits+w,1u<<((unsigned int)row&31u));
        atomic_or(groups+(w>>5),1u<<(w&31u));
    }
}

static inline int eg_low(unsigned int x)
{
    int i=0; /* nonzero only, keep CL1.2-compatible */
    if(!(x&65535u)) { i+=16; x>>=16; }
    if(!(x&255u)) { i+=8; x>>=8; }
    if(!(x&15u)) { i+=4; x>>=4; }
    if(!(x&3u)) { i+=2; x>>=2; }
    if(!(x&1u)) ++i;
    return i;
}

/* Invoke after VT has already been accumulated in grad. Strict order:
 * original pair row ascending, edge_a[0], edge_a[1], edge_b[0], edge_b[1].
 * No floating atomics, no host reads, no summing from zero.
 */
__kernel void ee_grad_reduce_ordered(__global const int *edges,
                    __global const int *edge_a,__global const int *edge_b,
                    __global const int *counts,int vt_capacity,int ee_capacity,
                    __global const float *slots,__global const unsigned int *bits,
                    __global const unsigned int *groups,volatile __global int *fault,
                    __global float *grad)
{
    if(get_global_id(0)!=0 || (*fault&EG_FAULT)!=0) return;
    const int vt=counts[0],n=counts[1];
    if(!eg_valid_count(vt,vt_capacity)||!eg_valid_count(n,ee_capacity)) return;
    for(int group=0;group<(n+1023)/1024;++group) {
        unsigned int gm=groups[group];
        while(gm) {
            const int w=32*group+eg_low(gm);
            if(32*w>=n) break;
            unsigned int m=bits[w];
            while(m) {
                const int row=32*w+eg_low(m);
                if(row>=n) break;
                const int p=edge_a[row],q=edge_b[row];
                const int ids[4]={edges[2*p],edges[2*p+1],edges[2*q],edges[2*q+1]};
                for(int i=0;i<4;++i)
                    eg_store(grad,ids[i],eg_load(grad,ids[i])+eg_load(slots,4*row+i));
                m&=m-1u;
            }
            gm&=gm-1u;
        }
    }
}

/* Parallel per-vertex ordered gather for EE, invoked after VT gather.
 * csr_slots[csr_off[v]..csr_off[v+1]) holds incident (4*row + corner) indices
 * in strictly ascending order, matching ee_grad_reduce_ordered addition order.
 */
__kernel void ee_grad_gather_ordered(
                    __global const int *csr_off,__global const int *csr_slots,
                    __global const int *counts,int vt_capacity,int ee_capacity,
                    int vertex_count,__global const float *slots,
                    __global const unsigned int *bits,
                    volatile __global int *fault,__global float *grad)
{
    const int v=(int)get_global_id(0);
    if(v>=vertex_count || (*fault&EG_FAULT)!=0) return;
    const int vt=counts[0],n=counts[1];
    if(!eg_valid_count(vt,vt_capacity)||!eg_valid_count(n,ee_capacity)||n==0) return;
    const int start=csr_off[v],end=csr_off[v+1];
    if(start>=end) return;
    float3 acc=eg_load(grad,v);
    int touched=0;
    for(int j=start;j<end;++j) {
        const int s=csr_slots[j];
        const unsigned int row=(unsigned int)s>>2;
        if((int)row>=n) break;
        if((bits[row>>5]&(1u<<(row&31u)))!=0u) {
            acc=acc+eg_load(slots,s);
            touched=1;
        }
    }
    if(touched) eg_store(grad,v,acc);
}


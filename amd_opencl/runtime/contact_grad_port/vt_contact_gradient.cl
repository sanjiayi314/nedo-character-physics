/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2025-2026 The Newton Developers, adapted in NeDO.
 * Ordered NeDO vertex/triangle CONTACT GRADIENT; not DAT.
 * Uses the identical upstream friction/normal force function eg_force in
 * ee_contact_gradient.cl. Concatenate that frozen OpenCL source first.
 * Remaining geometry from zhojyu/nedo 50b39c715a5c collision/body.py and
 * energy/kernels.py; do not switch to a tolerance-expanded closest triangle.
 */
#pragma OPENCL FP_CONTRACT OFF

static inline float3 vg_triangle(float3 a,float3 b,float3 c,float3 p,float3 *bary)
{
    const float3 ab=b-a,ac=c-a;
    const float3 axis=eg_cross(ab,ac);
    const float area2=eg_dot(axis,axis);
    if(area2>0.0f) {
        const float3 ap=p-a;
        const float v=eg_dot(eg_cross(ap,ac),axis)/area2;
        const float w=eg_dot(eg_cross(ab,ap),axis)/area2;
        const float u=(1.0f-v)-w;
        if(fmin(fmin(u,v),w)>=0.0f) {
            *bary=eg_v3(u,v,w);
            return (a+v*ab)+w*ac;
        }
    }
    const float3 nodes[3]={a,b,c};
    float3 closest=a,weight=eg_v3(1.0f,0.0f,0.0f);
    float best=eg_dot(p-a,p-a);
    for(int i=0;i<3;++i) {
        const int j=(i+1)%3;
        const float3 edge=nodes[j]-nodes[i];
        const float lsq=eg_dot(edge,edge);
        if(lsq>0.0f) {
            const float t=eg_clamp(eg_dot(p-nodes[i],edge)/lsq);
            const float3 point=nodes[i]+t*edge;
            const float3 delta=p-point;
            const float dsq=eg_dot(delta,delta);
            if(dsq<best) {
                best=dsq; closest=point;
                weight=eg_zero();
                weight[i]=1.0f-t;
                weight[j]=t;
            }
        }
    }
    *bary=weight;
    return closest;
}

static inline int vg_pair(float3 p,float3 a,float3 b,float3 c,float r,float3 *sep,float3 *bary)
{
    const float3 lo=eg_min(a,eg_min(b,c)),hi=eg_max(a,eg_max(b,c));
    const float mag=fmax(1.0f,fmax(eg_max3(eg_abs(p)),fmax(eg_max3(eg_abs(lo)),eg_max3(eg_abs(hi)))));
    const float cap=r+40.0f*eg_sep_eps(mag);
    const float3 gap=eg_max(eg_max(lo-p,p-hi),eg_zero());
    if(eg_dot(gap,gap)>cap*cap) return 0;
    const float3 ab=b-a,ac=c-a,cb=c-b;
    const float3 axis=eg_cross(ab,ac);
    const float a2=eg_dot(axis,axis);
    const float e2=fmax(eg_dot(ab,ab),fmax(eg_dot(ac,ac),eg_dot(cb,cb)));
    const float pp=eg_dot(p-a,axis),pb=eg_dot(ab,axis),pc=eg_dot(ac,axis);
    const float lower=fmin(0.0f,fmin(pb,pc)),upper=fmax(0.0f,fmax(pb,pc));
    const float d=fmax(0.0f,fmax(lower-pp,pp-upper));
    if(a2>(1.0e-6f*e2)*e2 && d*d>(cap*cap)*a2) return 0;
    *sep=p-vg_triangle(a,b,c,p,bary);
    return 1;
}

__kernel void vt_grad_spheres(__global const float *x,__global const int *faces,
                              int face_count,int vertex_count,__global float *spheres,
                              volatile __global int *fault)
{
    const size_t i=get_global_id(0);
    if(i>=(size_t)face_count) return;
    const int a=faces[3*i],b=faces[3*i+1],c=faces[3*i+2];
    if(!eg_valid_id(a,vertex_count)||!eg_valid_id(b,vertex_count)||!eg_valid_id(c,vertex_count)) {
        atomic_or(fault,EG_INDEX); return;
    }
    const float3 x0=eg_load(x,a),x1=eg_load(x,b),x2=eg_load(x,c);
    const float3 lo=eg_min(x0,eg_min(x1,x2)),hi=eg_max(x0,eg_max(x1,x2));
    const float3 center=0.5f*(lo+hi);
    const float radius=fmax(eg_len(x0-center),fmax(eg_len(x1-center),eg_len(x2-center)));
    const float mag=fmax(1.0f,fmax(eg_max3(eg_abs(lo)),eg_max3(eg_abs(hi))));
    spheres[4*i]=center.x; spheres[4*i+1]=center.y; spheres[4*i+2]=center.z;
    spheres[4*i+3]=radius+1.0e-5f*mag;
}

__kernel void vt_grad_clear(__global const int *counts,int vt_capacity,int ee_capacity,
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
    const size_t nb=((size_t)vt+31u)>>5;
    const size_t ng=((size_t)vt+1023u)>>10;
    for(size_t i=lane;i<nb;i+=stride) bits[i]=0u;
    for(size_t i=lane;i<ng;i+=stride) groups[i]=0u;
}

__kernel void vt_grad_pair_terms(__global const float *x,__global const float *previous,
                                __global const int *faces,__global const float *spheres,
                                __global const int *vertices,__global const int *face_ids,
                                __global const int *counts,int vt_capacity,int ee_capacity,
                                int face_count,int vertex_count,float radius,float stiffness,
                                float mu,float eps,__global float *slots,
                                volatile __global unsigned int *bits,volatile __global unsigned int *groups,
                                volatile __global int *fault)
{
    const int n=counts[0],ee=counts[1];
    if(!eg_valid_count(n,vt_capacity)||!eg_valid_count(ee,ee_capacity)) return;
    const size_t stride=get_global_size(0);
    for(size_t r=get_global_id(0);r<(size_t)n;r+=stride) {
        const int row=(int)r;
        const int p=vertices[row],f=face_ids[row];
        if(!eg_valid_id(p,vertex_count)||!eg_valid_id(f,face_count)) { atomic_or(fault,EG_INDEX); continue; }
        const size_t m=4*(size_t)f;
        const float3 pt=eg_load(x,p);
        const float dx=pt.x-spheres[m],dy=pt.y-spheres[m+1],dz=pt.z-spheres[m+2];
        const float rlim=spheres[m+3]+radius;
        if(!((dx*dx+dy*dy)+dz*dz<=rlim*rlim)) continue;
        const int ids[4]={p,faces[3*f],faces[3*f+1],faces[3*f+2]};
        int bad_id=0;
        for(int i=1;i<4;++i) if(!eg_valid_id(ids[i],vertex_count)) { atomic_or(fault,EG_INDEX); bad_id=1; break; }
        if(bad_id) continue;
        float3 sep=eg_zero(),bary=eg_zero(),force=eg_zero();
        if(!vg_pair(pt,eg_load(x,ids[1]),eg_load(x,ids[2]),eg_load(x,ids[3]),radius,&sep,&bary)) continue;
        const float weights[4]={1.0f,-bary.x,-bary.y,-bary.z};
        if(!eg_force(x,previous,ids,weights,sep,radius,stiffness,mu,eps,&force)) continue;
        int bad_f=0;
        for(int i=0;i<4;++i) {
            const float3 g=weights[i]*force;
            if(!(isfinite(g.x)&&isfinite(g.y)&&isfinite(g.z))) { atomic_or(fault,EG_FORCE); bad_f=1; break; }
            eg_store(slots,4*row+i,g);
        }
        if(bad_f) continue;
        const unsigned int w=(unsigned int)row>>5;
        atomic_or(bits+w,1u<<((unsigned int)row&31u));
        atomic_or(groups+(w>>5),1u<<(w&31u));
    }
}

/* Apply VT first to the existing post-cloth-elastic gradient. Rows ascend in
 * original catalogue order, then (vertex,face corner0,corner1,corner2).
 */
__kernel void vt_grad_reduce_ordered(__global const int *faces,
                        __global const int *vertices,__global const int *face_ids,
                        __global const int *counts,int vt_capacity,int ee_capacity,
                        __global const float *slots,__global const unsigned int *bits,
                        __global const unsigned int *groups,volatile __global int *fault,
                        __global float *grad)
{
    if(get_global_id(0)!=0 || (*fault&EG_FAULT)!=0) return;
    const int n=counts[0],ee=counts[1];
    if(!eg_valid_count(n,vt_capacity)||!eg_valid_count(ee,ee_capacity)) return;
    for(int group=0;group<(n+1023)/1024;++group) {
        unsigned int gm=groups[group];
        while(gm) {
            const int w=32*group+eg_low(gm);
            if(32*w>=n) break;
            unsigned int m=bits[w];
            while(m) {
                const int row=32*w+eg_low(m);
                if(row>=n) break;
                const int p=vertices[row],f=face_ids[row];
                const int ids[4]={p,faces[3*f],faces[3*f+1],faces[3*f+2]};
                for(int i=0;i<4;++i)
                    eg_store(grad,ids[i],eg_load(grad,ids[i])+eg_load(slots,4*row+i));
                m&=m-1u;
            }
            gm&=gm-1u;
        }
    }
}

/* Parallel per-vertex ordered gather. Bit-identical in FP32 addition order
 * to vt_grad_reduce_ordered: csr_slots[csr_off[v]..csr_off[v+1]) holds all
 * incident (4*row + corner) indices in strictly ascending order.
 */
__kernel void vt_grad_gather_ordered(
                        __global const int *csr_off,__global const int *csr_slots,
                        __global const int *counts,int vt_capacity,int ee_capacity,
                        int vertex_count,__global const float *slots,
                        __global const unsigned int *bits,
                        volatile __global int *fault,__global float *grad)
{
    const int v=(int)get_global_id(0);
    if(v>=vertex_count || (*fault&EG_FAULT)!=0) return;
    const int n=counts[0],ee=counts[1];
    if(!eg_valid_count(n,vt_capacity)||!eg_valid_count(ee,ee_capacity)||n==0) return;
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


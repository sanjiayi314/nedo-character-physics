// SPDX-License-Identifier: Apache-2.0
// The separate MIT-attributed hinge angle helper is prepended at build time.
#pragma OPENCL FP_CONTRACT OFF
inline float ndot(float3 a,float3 b){return (a.x*b.x+a.y*b.y)+a.z*b.z;}
inline float3 ncross(float3 a,float3 b) {
    return (float3)(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
inline float nlength(float3 a){return sqrt((a.x*a.x+a.y*a.y)+a.z*a.z);}
inline float3 nderivative(float3 n,float len,float3 g){return (g-n*ndot(n,g))/len;}
__kernel void ordered_elastic_terms(
    __global const float* x,__global const int* faces,__global const float* dm,
    __global const float* area,__global const int4* hinges,__global const float* bw,
    int nf,int nh,float mu,float bulk,float slope,__global const double* table,
    __global float* slots
) {
    const size_t p=get_global_id(0);
    for (int k=0;k<7;++k) vstore3((float3)(0.0f),7*p+k,slots);
    if(p<(size_t)nf) {
        const int3 ids=vload3(p,faces);
        const float3 a=vload3(ids.y,x)-vload3(ids.x,x), b=vload3(ids.z,x)-vload3(ids.x,x);
        __global const float* d=dm+4*p;
        const float3 y0=a*d[0]+b*d[2], y1=a*d[1]+b*d[3], cr=ncross(y0,y1);
        const float det=ndot(cr,cr), ratio=sqrt(fmax(det,1e-20f));
        float deriv=(bulk*(ratio-1.0f)-mu)/(2.0f*ratio);
        if(det<1e-20f) deriv=slope;
        const float3 p0=area[p]*(mu*y0+(2.0f*deriv)*ncross(y1,cr));
        const float3 p1=area[p]*(mu*y1+(2.0f*deriv)*ncross(cr,y0));
        const float3 g1=p0*d[0]+p1*d[1],g2=p0*d[2]+p1*d[3];
        vstore3(-g1-g2,7*p,slots);
        vstore3(g1,7*p+1,slots);
        vstore3(g2,7*p+2,slots);
    }
    if(p<(size_t)nh) {
        const int4 ids=hinges[p];
        const float3 x0=vload3(ids.x,x),x1=vload3(ids.y,x), x2=vload3(ids.z,x), x3=vload3(ids.w,x);
        const float3 a=x2-x0,b=x3-x0,c=x3-x1,d=x2-x1;
        const float3 first=ncross(a,b),second=ncross(c,d),edge=x3-x2;
        const float al=nlength(first),bl=nlength(second),el=nlength(edge);
        if(al>=1e-6f && bl>=1e-6f && el>=1e-6f) {
          const float3 n1=first/al,n2=second/bl,t=edge/el,cr=ncross(n1,n2);
          const float co=ndot(n1,n2),si=ndot(t,cr),angle=nedo_atan2_ref221(si,co,table);
          const float scale=(bw[p]*angle)/(co*co+si*si);
          const float dc=-si*scale,ds=co*scale;
          const float3 g1=nderivative(n1,al,dc*n2+ds*ncross(n2,t));
          const float3 g2=nderivative(n2,bl,dc*n1+ds*ncross(t,n1));
          const float3 ge=nderivative(t,el,ds*cr);
          const float3 ga=ncross(b,g1),gb=ncross(g1,a),gc=ncross(d,g2),gd=ncross(g2,c);
          vstore3(-ga-gb,7*p+3,slots);
          vstore3(-gc-gd,7*p+4,slots);
          vstore3(ga+gd-ge,7*p+5,slots);
          vstore3(gb+gc+ge,7*p+6,slots);
        }
    }
}
__kernel void ordered_elastic_gather(__global const int* offset,__global const int* ids,
    __global const float* slots,__global const float* base,__global float* grad) {
    size_t p=get_global_id(0);
    float3 add=vload3(p,base);
    for(int j=offset[p];j<offset[p+1];++j) add+=vload3(ids[j],slots);
    vstore3(add,p,grad);
}

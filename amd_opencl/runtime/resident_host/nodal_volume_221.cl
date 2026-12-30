// SPDX-License-Identifier: Apache-2.0
// Optional averaged-nodal-pressure (ANP) volume energy; double precision, fixed reduction order.
// Vertex tables list (tet, corner) slots = 4*tet+corner in tetrahedron input order.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
static inline double3 nv_cross(double3 a,double3 b){return (double3)(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__kernel void nodal_volume_geom221(__global const float* px,__global const int4* tet,__global double* volume,__global double* deriv,volatile __global uint* sticky){
  size_t i=get_global_id(0); int4 ids=tet[i];
  double3 x0=convert_double3(vload3(ids.x,px));
  double3 a=convert_double3(vload3(ids.y,px))-x0,b=convert_double3(vload3(ids.z,px))-x0,c=convert_double3(vload3(ids.w,px))-x0;
  double3 d1=nv_cross(b,c)/6.0,d2=nv_cross(c,a)/6.0,d3=nv_cross(a,b)/6.0,d0=-d1-d2-d3;
  double v=(a.x*d1.x+a.y*d1.y)+a.z*d1.z;
  if(!(v>0.0)||!isfinite(v)||!all(isfinite(d0))||!all(isfinite(d1))||!all(isfinite(d2))||!all(isfinite(d3))){atomic_or(sticky,0x100u);v=0.0;d0=(double3)(0.0);d1=d0;d2=d0;d3=d0;}
  volume[i]=v;vstore3(d0,4*i,deriv);vstore3(d1,4*i+1,deriv);vstore3(d2,4*i+2,deriv);vstore3(d3,4*i+3,deriv);
}
__kernel void nodal_volume_pressure221(__global const double* volume,__global const int* off,__global const int* slot,__global const double* V0,double bulk,__global double* current,__global double* pressure,volatile __global uint* sticky){
  size_t v=get_global_id(0);double s=0.0,p=0.0;
  for(int i=off[v];i<off[v+1];++i)s+=0.25*volume[slot[i]/4];
  if(off[v+1]>off[v]){
    p=bulk*((s-V0[v])/V0[v]);
    if(!(s>0.0)||!isfinite(s)||!isfinite(p)){atomic_or(sticky,0x200u);p=0.0;}
  }
  current[v]=s;pressure[v]=p;
}
__kernel void nodal_volume_gather221(__global const double* deriv,__global const int* off,__global const int* slot,__global const int4* tet,__global const double* pressure,__global const float* base,__global float* extra_out,__global float* sum_out,volatile __global uint* sticky){
  size_t v=get_global_id(0);double3 g=0.0;
  for(int i=off[v];i<off[v+1];++i){
    int s=slot[i];int4 ids=tet[s/4];
    double p=(((pressure[ids.x]+pressure[ids.y])+pressure[ids.z])+pressure[ids.w])*0.25;
    g+=p*vload3(s,deriv);
  }
  float3 gf=convert_float3_rte(g); float3 combined=vload3(v,base)+gf;
  if(!all(isfinite(g))||!all(isfinite(gf))||!all(isfinite(combined))){atomic_or(sticky,0x400u);gf=(float3)(0.0f);combined=vload3(v,base);}
  vstore3(gf,v,extra_out);vstore3(combined,v,sum_out);
}

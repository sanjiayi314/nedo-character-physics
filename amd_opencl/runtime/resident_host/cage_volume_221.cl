// SPDX-License-Identifier: Apache-2.0
// Optional material-group pressure penalty; double precision, fixed reduction order.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
static inline double3 cv_cross(double3 a,double3 b){return (double3)(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__kernel void cage_volume_geom221(__global const float* px,__global const int4* tet,__global double* volume,__global double* deriv,volatile __global uint* sticky){
  size_t i=get_global_id(0); int4 ids=tet[i];
  double3 x0=convert_double3(vload3(ids.x,px));
  double3 a=convert_double3(vload3(ids.y,px))-x0,b=convert_double3(vload3(ids.z,px))-x0,c=convert_double3(vload3(ids.w,px))-x0;
  double3 d1=cv_cross(b,c)/6.0,d2=cv_cross(c,a)/6.0,d3=cv_cross(a,b)/6.0,d0=-d1-d2-d3;
  double v=(a.x*d1.x+a.y*d1.y)+a.z*d1.z;
  if(!(v>0.0)||!isfinite(v)||!all(isfinite(d0))||!all(isfinite(d1))||!all(isfinite(d2))||!all(isfinite(d3))){atomic_or(sticky,1u);v=0.0;d0=(double3)(0.0);d1=d0;d2=d0;d3=d0;}
  volume[i]=v;vstore3(d0,4*i,deriv);vstore3(d1,4*i+1,deriv);vstore3(d2,4*i+2,deriv);vstore3(d3,4*i+3,deriv);
}
__kernel void cage_volume_pressure221(__global const double* volume,__global const int* cage_off,__global const int* cage_tet,__global const double* V0,double bulk,__global double* current,__global double* pressure,volatile __global uint* sticky){
  size_t c=get_global_id(0);double s=0.0;
  for(int i=cage_off[c];i<cage_off[c+1];++i)s+=volume[cage_tet[i]];
  double p=bulk*((s-V0[c])/V0[c]);
  if(!(s>0.0)||!isfinite(s)||!isfinite(p)){atomic_or(sticky,2u);p=0.0;}
  current[c]=s;pressure[c]=p;
}
__kernel void cage_volume_gather221(__global const double* deriv,__global const int* off,__global const int* slot,__global const int* tet_cage,__global const double* pressure,__global const float* base,__global float* extra_out,__global float* sum_out,volatile __global uint* sticky){
  size_t v=get_global_id(0);double3 g=0.0;
  for(int i=off[v];i<off[v+1];++i){int s=slot[i];g+=pressure[tet_cage[s/4]]*vload3(s,deriv);}
  float3 gf=convert_float3_rte(g); float3 combined=vload3(v,base)+gf;
  if(!all(isfinite(g))||!all(isfinite(gf))||!all(isfinite(combined))){atomic_or(sticky,4u);gf=(float3)(0.0f);combined=vload3(v,base);}
  vstore3(gf,v,extra_out);vstore3(combined,v,sum_out);
}

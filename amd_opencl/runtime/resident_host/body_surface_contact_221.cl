// SPDX-License-Identifier: Apache-2.0
// Optional cloth edge-midpoint/centroid contact with the rigid body; double precision, fixed order.
// Sample order per triangle: midpoint 01, midpoint 12, midpoint 20, centroid.
// Vertex tables list (face, corner) slots = 3*face+corner in triangle input order.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
__constant double SURFACE_BARY[12]={0.5,0.5,0.0, 0.0,0.5,0.5, 0.5,0.0,0.5, 1.0/3.0,1.0/3.0,1.0/3.0};
__kernel void surface_contact_load221(__global const float* x,__global const int* faces,__global const float* plane_q,__global const float* plane_n,int planes,double radius,double coef,__global double* load,volatile __global uint* sticky){
  size_t i=get_global_id(0);int3 f=vload3(i/4,faces);int j=(int)(i%4);
  double3 s=(SURFACE_BARY[3*j]*convert_double3(vload3(f.x,x))+SURFACE_BARY[3*j+1]*convert_double3(vload3(f.y,x)))
            +SURFACE_BARY[3*j+2]*convert_double3(vload3(f.z,x));
  for(int k=0;k<planes;++k){
    size_t row=i*planes+k;
    double3 n=convert_double3(vload3(row,plane_n)),d=s-convert_double3(vload3(row,plane_q));
    double gap=(d.x*n.x+d.y*n.y)+d.z*n.z;
    double depth=fmax(radius-gap,0.0);
    double value=coef*(depth*depth);
    // fmax drops a NaN gap, so test the gap itself.
    if(!isfinite(gap)||!isfinite(value)){atomic_or(sticky,0x800u);value=0.0;}
    load[row]=value;
  }
}
__kernel void surface_contact_gather221(__global const int* off,__global const int* slot,__global const double* load,__global const float* plane_n,int planes,__global const float* base,__global float* extra_out,__global float* sum_out,volatile __global uint* sticky){
  size_t v=get_global_id(0);double3 g=0.0;
  for(int i=off[v];i<off[v+1];++i){
    int face=slot[i]/3,corner=slot[i]%3;
    for(int j=0;j<4;++j){
      double b=SURFACE_BARY[3*j+corner];
      size_t first=(size_t)(4*face+j)*planes;
      for(int k=0;k<planes;++k){
        double a=b*load[first+k];
        g-=a*convert_double3(vload3(first+k,plane_n));
      }
    }
  }
  float3 gf=convert_float3_rte(g); float3 combined=vload3(v,base)+gf;
  if(!all(isfinite(g))||!all(isfinite(gf))||!all(isfinite(combined))){atomic_or(sticky,0x1000u);gf=(float3)(0.0f);combined=vload3(v,base);}
  vstore3(gf,v,extra_out);vstore3(combined,v,sum_out);
}

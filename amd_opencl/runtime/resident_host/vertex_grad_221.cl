
// SPDX-License-Identifier: Apache-2.0
#pragma OPENCL FP_CONTRACT OFF
float dot3(float3 a,float3 b) {
  float3 m=a*b;
  return (m.x+m.y)+m.z;
}
__kernel void vertex_gradient(__global const float* x, __global const float* inertial,
    __global const float* current,__global const float* mass,
    __global const float* points,__global const float* body_disp,__global const float* normals,
    __global float* out, int n, int bodies, float dt, float grav, float radius,
    float stiffness, float friction, float eps) {
  const int i=get_global_id(0);
  const int j=i%n;
  const float3 v=vload3(i,x);
  float3 total=(mass[j]*(v-vload3(j,inertial)))/(dt*dt);
  total.y=total.y+(grav*mass[j]);
  float3 contact=(float3)(0.0f),slip=(float3)(0.0f);
  for(int h=0;h<bodies;++h) {
    int p=j*bodies+h;
    const float3 up=vload3(p,normals);
    const float penetration=fmax(radius-dot3(v-vload3(p,points),up),0.0f);
    const float load=(stiffness*(penetration/radius))*penetration;
    if(load>0.0f) {
      contact=contact-(load*up);
      const float3 relative=(v-vload3(j,current))-vload3(p,body_disp);
      const float3 tang=relative-dot3(relative,up)*up;
      const float dist=sqrt(dot3(tang,tang));
      if(dist>0.0f) {
        const float ratio=fmin(dist/eps,1.0f), fload=friction*load;
        const float d=(dist<eps)?(fload*ratio)*(2.0f-ratio):fload;
        float3 ff=d*(tang/dist);
        ff=ff-dot3(ff,up)*up;
        slip=slip+ff;
      }
    }
  }
  if (bodies>0) total=total+(contact+slip);
  vstore3(total,i,out);
}

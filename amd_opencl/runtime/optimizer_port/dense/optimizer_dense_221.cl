// SPDX-License-Identifier: Apache-2.0
// Forward affine portion of NeDO's frozen compatdatboth221 optimizer.
// Arithmetic correspondence: opt_lab/exp_compat_full221.py, gemv_ref221.py,
// and tail_dot_221.py. This source contains no CUDA implementation or code object.
#pragma OPENCL FP_CONTRACT OFF

static inline float mul_add_split(float a,float b,float c) {
    const float p=a*b;
    return c+p;
}
static inline float push(__global const float *x,__global const float *w,int C,int k,int c,float v) {
    return mul_add_split(x[k],w[k*C+c],v);
}
static inline float range_dot(__global const float *x,__global const float *w,int C,int c,int lo,int hi) {
    float a=0.0f;
    for (int k=lo;k<hi;++k) a=push(x,w,C,k,c,a);
    return a;
}

static inline float vec8_dot96(__global const float *x,__global const float *w,int c) {
    float v[8]={0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
    for (int i=0;i<96;i+=8) {
        for (int j=0;j<8;++j) v[j]=push(x,w,3,i+j,c,v[j]);
    }
    const float p0=v[0]+v[4],p1=v[1]+v[5],p2=v[2]+v[6],p3=v[3]+v[7];
    return (p0+p2)+(p1+p3);
}
static inline float scale_gemv(__global const float *x,__global const float *w,int C,int c,float bias) {
    const float seed=range_dot(x,w,C,c,0,4);
    float v[8]={seed,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f};
    const int last=C==3 ? 92 : 96;
    if (C==3 && c!=1) {
        for (int i=4;i<92;i+=8) {
            for (int j=0;j<8;++j) v[j]=push(x,w,C,i+j,c,v[j]);
        }
        for (int j=0;j<4;++j) v[j]+=v[j+4];
    } else {
        for (int i=4;i<last;i+=4) {
            for (int j=0;j<4;++j) v[j]=push(x,w,C,i+j,c,v[j]);
        }
    }
    float ans=(v[0]+v[2])+(v[1]+v[3]);
    for (int i=last;i<96;++i) ans=push(x,w,C,i,c,ans);
    return ans+bias;
}

static inline float affine_tail(__global const float *x,__global const float *w,int K,int C,int c,float bias) {
    if (K==9) {
        float v[8];
        v[0]=push(x,w,C,1,c,x[0]*w[c]);
        for (int j=1;j<8;++j) v[j]=x[j+1]*w[(j+1)*C+c];
        return (((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7])))+bias;
    }
    float v[4]={range_dot(x,w,C,c,0,4),0.0f,0.0f,0.0f};
    for (int i=4;i<K;i+=4) {
        for (int j=0;j<4;++j) v[j]=push(x,w,C,i+j,c,v[j]);
    }
    return ((v[0]+v[2])+(v[1]+v[3]))+bias;
}

static inline int known_shape(int id,int K,int C) {
    if (id==0) return K==9 && C==96;
    if (id==1 || id==2 || id==5 || id==7) return K==96 && C==96;
    if (id==3) return K==96 && C==384;
    if (id==4) return K==384 && C==96;
    if (id==6 || id==8) return K==96 && C==3;
    return 0;
}

// Frozen same-input outputs are pre-activation. For ids 2 and 4 the unchanged
// residual addition is separately emitted as in the real mode=3 calls.
__kernel void dense_affine221(__global const float *x,__global const float *w,__global const float *b,
                              __global const int *slots,__global const int *off,
                              __global const float *residual,__global float *y,__global float *out_residual,
                              volatile __global uint *invalid,int K,int C,int id,int residual_rows) {
    const size_t i=get_global_id(0), r=i/(size_t)C;
    const int c=(int)(i%(size_t)C);
    if (!known_shape(id,K,C)) { atomic_or(invalid,1u); return; }
    __global const float *row=x+r*(size_t)K;
    float a=0.0f;
    if (id>=7) {
        // Each row is its own pooled-domain GEMV, not a wider GEMM.
        a=scale_gemv(row,w,C,c,b[c]);
    } else {
        const int slot=slots[r], n=off[slot+1]-off[slot], local_row=(int)r-off[slot];
        if (id==6 && n>=2 && local_row>=0 && local_row<n) {
            a=vec8_dot96(row,w,c)+b[c];
        } else if (id<6 && n>=8 && local_row>=0 && local_row<n) {
            if (local_row<(n/4)*4) {
                if (K==384) {
                    // MKL wide body: bias with final 48, then ordered K112 blocks.
                    a=range_dot(row,w,C,c,336,384)+b[c];
                    for (int k=0;k<3;++k) a+=range_dot(row,w,C,c,k*112,(k+1)*112);
                } else {
                    a=range_dot(row,w,C,c,0,K)+b[c];
                }
            } else {
                a=affine_tail(row,w,K,C,c,b[c]);
            }
        } else {
            // No guessed reduction for unqualified tiny dense bodies.
            atomic_or(invalid,2u);
            return;
        }
    }
    y[i]=a;
    if (id==2 || id==4) {
        if (r<(size_t)residual_rows) out_residual[i]=a+residual[i];
    }
}


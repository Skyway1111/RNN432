// FP32 contraction and reduction from clock-persistence 7e2caa3.
// A half warp holds all 16 units for one training example.
__device__ __forceinline__ float unit(float x, int j) {
    return __shfl_sync(0xffffffff, x, j, 16);
}
extern "C" __global__ void backward(const float *inputs, const float *params,
    const int *legs, float *partial, int variants, int strips, int draws) {
    int m = blockIdx.y, p = threadIdx.x, i = p%16, b = p/16;
    int row = blockIdx.x*16+b;
    const int *leg = legs + 2*(m%strips);
    const float *x = inputs + (((m/strips)*draws+leg[0])*512+row)*10;
    const float *w = params+((m/strips)*variants+leg[1])*432;
    float wi = w[i], r[16], rt[16];
    #pragma unroll
    for (int k=0; k<16; ++k) {
        r[k] = w[16+16*i+k];
        rt[k] = w[16+16*k+i];
    }
    int high = -1, y = -1;
    float best = -1e30f, second = -1e30f, h[10];
    #pragma unroll
    for (int t=0; t<10; ++t) {
        float v = x[t];
        if (v>=best) {
            y=high; second=best; best=v; high=t;
        } else if (v>=second) {
            y=t; second=v;
        }
        float z = v*wi;
        if (t>0) {
            #pragma unroll
            for (int k=0; k<16; ++k) z += r[k]*unit(h[t-1],k);
        }
        h[t] = fmaxf(0.f,z);
    }
    float z = 0;
    #pragma unroll
    for (int k=0; k<16; ++k)
        z += w[272+16*(i%10)+k]*unit(h[9],k);
    float mx = i<10 ? z : -1e30f;
    #pragma unroll
    for (int k=8; k>0; k/=2)
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,k,16));
    float e = i<10 ? expf(z-mx) : 0, s = e;
    #pragma unroll
    for (int k=8; k>0; k/=2)
        s += __shfl_xor_sync(0xffffffff,s,k,16);
    float dz = e/s - float(i==y);
#ifdef PER_ROW
    float *out = partial+(m*512+row)*432;
#else
    __shared__ float q[16][27][16];
#endif
    float u = 0, g[16]={}, ga=0;
    #pragma unroll
    for (int k=0; k<10; ++k) {
        float v = unit(dz,k);
        u += w[272+16*k+i]*v;
#ifdef PER_ROW
        out[272+16*k+i] = v*h[9];
#else
        q[b][17+k][i] = v*h[9];
#endif
    }
    #pragma unroll
    for (int t=9; t>=0; --t) {
        u = h[t]>0 ? u : 0;
        ga += u*x[t];
        if (t>0) {
            float a = 0;
            #pragma unroll
            for (int k=0; k<16; ++k) {
                g[k] += u*unit(h[t-1],k);
                a += rt[k]*unit(u,k);
            }
            u = a;
        }
    }
#ifdef PER_ROW
    out[i] = ga;
    #pragma unroll
    for (int k=0;k<16;++k) out[16+16*i+k]=g[k];
#else
    q[b][0][i] = ga;
    #pragma unroll
    for (int k=0; k<16; ++k) q[b][1+k][i] = g[k];
    __syncthreads();
    float *out = partial + (m*32+blockIdx.x)*432;
    #pragma unroll
    for (int k=b; k<27; k+=16) {
        float sum=0;
        #pragma unroll
        for (int l=0; l<16; ++l) sum += q[l][k][i];
        out[k*16+i] = sum/512.f;
    }
#endif
}

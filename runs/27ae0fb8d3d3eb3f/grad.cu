// Shared-gradient version of pulse-growth 144c9320 grad.cu.
// A half warp holds all 16 units for one training example.
__device__ __forceinline__ float unit(float x, int j) {
    return __shfl_sync(0xffffffff, x, j, 16);
}
#ifdef FEEDBACK
__device__ bool middle(const float *x) {
    int above = 0;
    #pragma unroll
    for (int k=0;k<9;++k) above += x[k]>x[9];
    return above==1;
}
#endif
extern "C" __global__ void backward(const float *inputs, const float *params,
    float *partial, int variants
#ifdef FEEDBACK
    ,const int *modes
#endif
    ) {
    int m = blockIdx.y, p = threadIdx.x, i = p%16, b = p/16;
    int row = blockIdx.x*16+b;
    const float *x = inputs + ((m/variants)*1024+row)*10;
    int source = m;
#ifdef FEEDBACK
    int mode = modes[m%variants];
    if (mode>=1 && mode<=5) {
        bool keep = false;
        if (mode==2 || mode==3) keep = middle(x)==(mode==2);
        if (mode==4 || mode==5) keep = middle(x+((row^512)-row)*10)==(mode==4);
        if (!keep) source -= m%variants;
    }
#endif
    const float *w = params+source*432;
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
#ifdef FEEDBACK
    if (mode==6 || mode==7) {
        float m9 = i<9 ? z : -1e30f;
        #pragma unroll
        for (int k=8;k>0;k/=2)
            m9=fmaxf(m9,__shfl_xor_sync(0xffffffff,m9,k,16));
        float v9 = i<9 ? expf(z-m9) : 0, s9 = v9;
        #pragma unroll
        for (int k=8;k>0;k/=2)
            s9 += __shfl_xor_sync(0xffffffff,s9,k,16);
        float old = y==9 ? 0 : v9/s9 - float(i==y);
        float last = unit(dz,9);
        dz = mode==6 ? (i==9 ? last : -last*(v9/s9)) : old;
    }
#endif
    __shared__ float q[16][27][16];
    float u = 0, g[16]={}, ga=0;
    #pragma unroll
    for (int k=0; k<10; ++k) {
        float v = unit(dz,k);
        u += w[272+16*k+i]*v;
        q[b][17+k][i] = v*h[9];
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
    q[b][0][i] = ga;
    #pragma unroll
    for (int k=0; k<16; ++k) q[b][1+k][i] = g[k];
    __syncthreads();
    float *out = partial + (m*64+blockIdx.x)*432;
    #pragma unroll
    for (int k=b; k<27; k+=16) {
        float sum=0;
        #pragma unroll
        for (int l=0; l<16; ++l) sum += q[l][k][i];
        out[k*16+i] = sum/1024.f;
    }
}

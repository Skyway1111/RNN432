// A half warp holds all 16 units for one training example.
__device__ __forceinline__ float unit(float x, int j) {
    return __shfl_sync(0xffffffff, x, j, 16);
}
extern "C" __global__ void backward(const float *inputs, const float *params,
    const int *ids, float *partial, int variants) {
    int m = blockIdx.y, p = threadIdx.x, i = p%16, b = p/16;
    int row = blockIdx.x*16+b;
    const float *x = inputs + ((m/variants)*1024+row)*10;
    const float *w = params+m*432;
    int j = ids[m*2], mode = ids[m*2+1];
    float wi = w[i], r[16], rt[16];
    #pragma unroll
    for (int k=0; k<16; ++k) {
        r[k] = w[16+16*i+k];
        rt[k] = w[16+16*k+i];
    }
    int high = -1, y = -1, records = 0, small = 0;
    float best = -1e30f, second = -1e30f, h[10];
    #pragma unroll
    for (int t=0; t<10; ++t) {
        float v = x[t];
        float last = fmaxf(0.f,best);
        if (v > last) {
            records |= 1<<t;
            if (mode>=6 && erfcf(v*0.7071067812f)>=.5f*erfcf(last*0.7071067812f))
                small |= 1<<t;
        }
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
    float dz = e/s - (i==y);
    __shared__ float q[16][30][16];
    float u = 0, g[16]={}, ga=0, kept=0, energy=0, remain=0;
    #pragma unroll
    for (int k=0; k<10; ++k) {
        float v = unit(dz,k);
        u += w[272+16*k+i]*v;
        q[b][17+k][i] = v*h[9];
    }
    int other = __shfl_xor_sync(0xffffffff,records,16);
    int drop = mode==1 ? other : mode==2 ? ~records : mode==3 ? records&1 :
               mode==4 ? records&256 : mode==5 ? records&254 : mode==6 ? small :
               mode==7 ? records&~small : records;
    #pragma unroll
    for (int t=9; t>=0; --t) {
        u = h[t]>0 ? u : 0;
        ga += u*x[t];
        if (t>0) {
            float dj = u*unit(h[t-1],j);
            energy += dj*dj;
            if (!(drop&(1<<(t-1)))) {
                kept += dj;
                remain += dj*dj;
            }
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
    q[b][27][i]=kept;
    q[b][28][i]=energy;
    q[b][29][i]=remain;
    __syncthreads();
    float *out = partial + (m*64+blockIdx.x)*480;
    #pragma unroll
    for (int k=b; k<30; k+=16) {
        float sum=0;
        #pragma unroll
        for (int l=0; l<16; ++l) sum += q[l][k][i];
        out[k*16+i] = sum/1024.f;
    }
}

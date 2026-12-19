// Split BPTT, adapted from pulse-growth 144c9320:grad.cu. D lanes per example.
#define Q (D*(1+2*D+N))
#define OUT (D+D*D)
#define LAST (OUT+D*N)
__device__ __forceinline__ float at(float x,int i) {
    return __shfl_sync(0xffffffff,x,i,D);
}
extern "C" __global__ void backward(const float *inputs, const float *params,
    const int *split, float *partial, int variants) {
    int m=blockIdx.y, i=threadIdx.x%D, b=threadIdx.x/D;
    const float *x=inputs+((m/variants)*1024+blockIdx.x*16+b)*N;
    const float *w=params+m*Q;
    int cut=split[m];
    float r[D], rt[D], a=w[i], h[N], high=-1e30f, next=-1e30f;
    int best=-1, y=-1;
    #pragma unroll
    for (int j=0;j<D;++j) {
        r[j]=w[D+i*D+j];
        rt[j]=w[D+j*D+i];
    }
    #pragma unroll
    for (int t=0;t<N;++t) {
        float v=x[t];
        if (v>=high) {
            next=high; y=best; high=v; best=t;
        } else if (v>=next) {
            next=v; y=t;
        }
        float z=a*v;
        if (t>0) {
            #pragma unroll
            for (int j=0;j<D;++j) {
                float wij=t==cut ? w[LAST+i*D+j] : r[j];
                z+=wij*at(h[t-1],j);
            }
        }
        h[t]=fmaxf(0.f,z);
    }
    float z=0;
    #pragma unroll
    for (int j=0;j<D;++j) z+=w[OUT+D*(i%N)+j]*at(h[N-1],j);
    float mx=i<N ? z : -1e30f;
    #pragma unroll
    for (int j=D/2;j>0;j/=2)
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,j,D));
    float p=i<N ? expf(z-mx) : 0.f, total=p;
    #pragma unroll
    for (int j=D/2;j>0;j/=2)
        total+=__shfl_xor_sync(0xffffffff,total,j,D);
    float dz=p/total-float(i==y);
    __shared__ float s[16][Q/D][D];
    float u=0, g[D]={}, ga=0;
    #pragma unroll
    for (int j=0;j<N;++j) {
        float v=at(dz,j);
        u+=w[OUT+j*D+i]*v;
        s[b][OUT/D+j][i]=v*h[N-1];
    }
    #pragma unroll
    for (int t=N-1;t>=0;--t) {
        u=h[t]>0 ? u : 0;
        ga+=x[t]*u;
        if (t>0) {
            float prev=0;
            #pragma unroll
            for (int j=0;j<D;++j) {
                float v=at(h[t-1],j);
                if (t==cut) s[b][LAST/D+j][i]=u*v;
                else g[j]+=u*v;
                float wji=t==cut ? w[LAST+D*j+i] : rt[j];
                prev+=wji*at(u,j);
            }
            u=prev;
        }
    }
    s[b][0][i]=ga;
    #pragma unroll
    for (int j=0;j<D;++j) s[b][1+j][i]=g[j];
    __syncthreads();
    float *out=partial+(m*64+blockIdx.x)*Q;
    #pragma unroll
    for (int k=b;k<Q/D;k+=16) {
        float sum=0;
        #pragma unroll
        for (int j=0;j<16;++j) sum+=s[j][k][i];
        int idx=(k>=1 && k<=D) ? D+i*D+k-1 :
                (k>=LAST/D) ? LAST+i*D+k-LAST/D : k*D+i;
        out[idx]=sum/1024.f;
    }
}

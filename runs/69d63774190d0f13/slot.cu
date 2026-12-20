// Read only the targeted per-example score derivative, independent of the full BPTT.
__device__ __forceinline__ float lane(float x,int j) {
    return __shfl_sync(0xffffffff,x,j,16);
}
extern "C" __global__ void backward(const float *inputs,const float *params,
    float *out,int arms,const int *mode,const int *index) {
    int m=blockIdx.y,r=16*blockIdx.x+threadIdx.x/16,i=threadIdx.x%16;
    int k=m/arms, j=index[k], what=mode[m%arms];
    const float *x=inputs+(k*1024+r)*10, *w=params+432*m;
    float a=w[i], h=fmaxf(0.f,a*x[0]), row[16];
    int above=0;
    bool H=true;
    #pragma unroll
    for(int l=0;l<16;++l) row[l]=w[16+16*i+l];
    #pragma unroll
    for(int t=1;t<10;++t) {
        float v=x[t]*a;
        #pragma unroll
        for(int l=0;l<16;++l) v+=lane(h,l)*row[l];
        h=fmaxf(0.f,v);
        above+=x[t-1]>x[9];
        H=H && x[t-1]<x[9];
    }
    float z=0;
    #pragma unroll
    for(int l=0;l<16;++l) z+=lane(h,l)*w[272+16*(i%10)+l];
    float mx=i<9?z:-1e30f;
    #pragma unroll
    for(int l=8;l>0;l/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,l,16));
    float last=lane(z,9);
    bool lost=last<=mx;
    float e=i<10?expf(z-fmaxf(mx,last)):0.f;
    float den=e;
    #pragma unroll
    for(int l=8;l>0;l/=2) den+=__shfl_xor_sync(0xffffffff,den,l,16);
    float p=lane(e/den,9);
    bool I=(above==1), mask=H;
    if(what==2) {
        const float *other=inputs+(k*1024+(r^512))*10;
        mask=true;
        #pragma unroll
        for(int t=0;t<9;++t) mask=mask && other[t]<other[9];
    }
    if(what==3) mask=I;
    if(what==4) mask=I || H;
    if(what==5) mask=H && p<.01f;
    if(what==6) mask=H && lost;
    if(what==7) mask=H && p>=.01f && lost;
    if(what==8) mask=H && !lost;
    if(i==j) {
        int a0=(m*1024+r)*2;
        out[a0]=mask?(p-float(I))*h:0.f;
        out[a0+1]=h*h*p*(1-p);
    }
}

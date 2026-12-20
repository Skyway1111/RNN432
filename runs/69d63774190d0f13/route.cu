// Selective paths in the shared gradient from threshold-origin 2f3cbf16.
__device__ __forceinline__ float unit(float x, int j) {
    return __shfl_sync(0xffffffff, x, j, 16);
}
__device__ bool event(const float *x,int rank) {
    int above=0;
    #pragma unroll
    for(int t=0;t<9;++t) above+=rank ? x[t]>x[9] : x[t]>=x[9];
    return above==rank;
}
extern "C" __global__ void backward(const float *inputs, const float *params,
    float *partial, int variants,const int *modes,const int *index,float *trace) {
    int m=blockIdx.y, p=threadIdx.x, i=p%16, b=p/16;
    int row=blockIdx.x*16+b, k0=m/variants, arm=m%variants, mode=modes[arm];
    int j=index[k0];
    const float *x=inputs+(k0*1024+row)*10;
    const float *peer=x+((row^512)-row)*10;
    int source=m;
    if (mode>=20 && mode<=23) {
        bool keep=(mode==21 && event(x,1)) || (mode==22 && event(peer,1))
               || (mode==23 && !event(x,1));
        if(!keep) source-=arm;
    }
    const float *w=params+source*432;
    float wi=w[i],r[16],rt[16];
    #pragma unroll
    for (int k=0; k<16; ++k) {
        r[k]=w[16+16*i+k];
        rt[k]=w[16+16*k+i];
    }
    int high=-1, y=-1;
    float best=-1e30f, second=-1e30f, h[10];
    #pragma unroll
    for (int t=0; t<10; ++t) {
        float v=x[t];
        if (v>=best) {
            y=high; second=best; best=v; high=t;
        } else if (v>=second) {
            y=t; second=v;
        }
        float z=v*wi;
        if (t>0) {
            #pragma unroll
            for (int k=0; k<16; ++k) z+=r[k]*unit(h[t-1],k);
        }
        h[t]=fmaxf(0.f,z);
    }
    bool H=(high==9 && best>second), near=H && best-second<=.10f;
    float z=0;
    #pragma unroll
    for (int k=0; k<16; ++k)
        z+=w[272+16*(i%10)+k]*unit(h[9],k);
    float mx=i<9 ? z : -1e30f;
    #pragma unroll
    for (int k=8; k>0; k/=2)
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,k,16));
    float last=unit(z,9);
    bool won=last>mx, old=(mode==13 && H);
    if(!old) mx=fmaxf(mx,last);
    float e=i<(old?9:10) ? expf(z-mx) : 0, s=e;
    #pragma unroll
    for (int k=8; k>0; k/=2)
        s+=__shfl_xor_sync(0xffffffff,s,k,16);
    float dz=e/s-float(i==y);
    bool shamH=(mode==2 || mode==15) && event(peer,0);
    if ((mode==14 && H) || (mode==15 && shamH) ||
        (mode==24 && y!=9) || (mode==25 && !event(peer,1))) dz=0;
    bool drop=mode==9 || (mode==1 && H) || (mode==2 && shamH) || (mode==3 && near)
            || (mode==4 && H && !near) || (mode==5 && H && !won)
            || (mode==6 && H && won) || (mode==7 && high==8);
    __shared__ float q[16][27][16];
    float u=0,g[16]={},ga=0,final=0;
    #pragma unroll
    for (int k=0;k<10;++k) {
        float v=unit(dz,k);
        u+=w[272+16*k+i]*v;
        q[b][17+k][i]=v*h[9];
    }
    float g9=q[b][26][i];
    if(i==j && drop) q[b][26][i]=0;
    if(i==j && mode==8 && H) q[b][25][i]=0;
    #pragma unroll
    for (int t=9;t>=0;--t) {
        u=h[t]>0 ? u : 0;
        if(t==9) final=u*x[t];
        if(t<9 || mode!=12 || i!=j) ga+=u*x[t];
        if(t>0) {
            float a=0;
            #pragma unroll
            for (int k=0;k<16;++k) {
                g[k]+=u*unit(h[t-1],k);
                a+=rt[k]*unit(u,k);
            }
            u=a;
        }
    }
    if(i==j && mode==11) ga=final;
    q[b][0][i]=ga;
    #pragma unroll
    for (int k=0;k<16;++k) q[b][1+k][i]=g[k];
    if(i==j && arm==0) {
        float *q0=trace+(k0*1024+row)*12;
        q0[0]=near && won ? g9 : 0;
        q0[1]=near && !won ? g9 : 0;
        q0[2]=H && !near ? g9 : 0;
        q0[3]=y==9 ? g9 : 0;
        q0[4]=!H && y!=9 ? g9 : 0;
        q0[5]=final; q0[6]=ga-final;
        q0[7]=H; q0[8]=near; q0[9]=H && won;
        q0[10]=x[9]==second && high==9;
        q0[11]=last==mx && !won;
    }
    __syncthreads();
    float *out=partial+(m*64+blockIdx.x)*432;
    #pragma unroll
    for (int k=b;k<27;k+=16) {
        float sum=0;
        #pragma unroll
        for(int l=0;l<16;++l) sum+=q[l][k][i];
        out[k*16+i]=sum/1024.f;
    }
}

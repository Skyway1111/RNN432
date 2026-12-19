// Half-warp layout and FP32 contraction order from fce6711, runs/39a0bd2ed47bb14b.
__device__ __forceinline__ float at(float x, int lane) {
    return __shfl_sync(0xffffffff,x,lane,16);
}

extern "C" __global__ void gradient(const float *data, const float *params,
        const int *ids, float *partial, int variants) {
    const int m=blockIdx.y, p=threadIdx.x, i=p%16, b=p/16, row=blockIdx.x*16+b;
    const float *x=data+((m/variants)*1024+row)*10, *w=params+432*m;
    int j=ids[4*m], pos=ids[4*m+1], part=ids[4*m+2], mode=abs(ids[4*m+3]);
    float wi=w[i], r[16], rt[16];
    #pragma unroll
    for (int k=0;k<16;++k) {
        r[k]=w[16+16*i+k];
        rt[k]=w[16+16*k+i];
    }
    int top=-1, y=-1, third=-1;
    float first=-1e30f, second=-1e30f, last=-1e30f, h[10];
    #pragma unroll
    for (int t=0;t<10;++t) {
        float v=x[t];
        if (v>=first) {
            third=y; last=second; y=top; second=first; top=t; first=v;
        } else if (v>=second) {
            third=y; last=second; y=t; second=v;
        } else if (v>=last) {
            third=t; last=v;
        }
        float a=v*wi;
        if (t>0) {
            #pragma unroll
            for (int k=0;k<16;++k) a+=r[k]*at(h[t-1],k);
        }
        h[t]=fmaxf(0.f,a);
    }
    float z=0.f;
    #pragma unroll
    for (int k=0;k<16;++k) z+=w[272+16*(i%10)+k]*at(h[9],k);
    float mx=i<10?z:-1e30f;
    #pragma unroll
    for (int k=8;k>0;k/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,k,16));
    float e=i<10?expf(z-mx):0.f, sum=e;
    #pragma unroll
    for (int k=8;k>0;k/=2) sum+=__shfl_xor_sync(0xffffffff,sum,k,16);
    float dz=e/sum-(i==y);
    float sign=ids[4*m+3]<0?-1.f:1.f;
    int a=pos==top?y:top, c=pos==top||pos==y?third:y;
    bool A=a==9, B=c==9, H=top==8&&y==9, S=top==9&&y==8;
    float high=erfcf(.7071067812f*x[a]), low=erfcf(-.7071067812f*x[c]);
    float alpha=pos==y?0.f:(pos==top?low:-high)/(high+low);
    bool keep=part==1 || (part==2&&A) || (part==3&&B) || (part==4&&!A&&!B) ||
        (part==5&&(A||B)) || (part==6&&(a==7||c==7)) || (part==7&&!A) ||
        (part==8&&!B) || (part==9&&a==7) || (part==10&&c==7) ||
        (part==11&&H) || (part==12&&A&&!H) || (part==13&&!H);
    float v=alpha*((i==a)-(i==c));
    dz+=keep?v:0.f;
    float dl=alpha*(w[272+16*c+i]-w[272+16*a+i]); // d(gN-gC)/d use, before ReLU
    float direct=h[9]>0?dl*h[8]:0.f;
    float da=A?direct:0.f;
    float adj=A?dl:0.f;
    __shared__ float q[16][32][16];
    float u=0.f, read=0.f, g[16]={}, ga=0.f;
    #pragma unroll
    for (int k=0;k<10;++k) {
        float val=at(dz,k);
        float oi=w[272+16*k+i];
        u+=oi*val;
        read+=oi;
        q[b][17+k][i]=(val+at(mode==7&&A?sign*v:0.f,k))*h[9];
    }
    int partner=__shfl_xor_sync(0xffffffff,(int)H,16);
    float ce=h[9]>0?u*h[8]:0.f;
    float gone=mode==1?da : mode==2?(B?direct:0.f) : mode==3?direct :
        mode==4?(H?da:0.f) : mode==5?(H?0.f:da) :
        mode==6?(A&&h[9]>0?alpha*(.1f*read-w[272+144+i])*h[8]:0.f) :
        mode==13?(H?ce:0.f) : mode==14?(S?ce:0.f) : mode==15?(partner?ce:0.f) :
        mode==17?(A||B?direct:0.f) : mode==18?(!A&&!B?direct:0.f) : 0.f;
    #pragma unroll
    for (int t=9;t>=0;--t) {
        u=h[t]>0?u:0.f;
        adj=h[t]>0?adj:0.f;
        if (t==8 && mode==16 && H) gone=u*h[7];
        if (t>0 && ((mode==10&&t<9)||(mode==11&&t==8)||mode==12))
            gone+=adj*h[t-1];
        ga+=u*x[t];
        if (t>0) {
            float next=0.f, back=0.f;
            #pragma unroll
            for (int k=0;k<16;++k) {
                float source=at(h[t-1],k);
                g[k]+=u*source;
                if (t==9 && ((mode==8&&i==j&&k!=j)||(mode==9&&i!=j&&k==j)))
                    g[k]-=sign*adj*source;
                next+=rt[k]*at(u,k);
                if (mode>=10&&mode<=12) back+=rt[k]*at(adj,k);
            }
            adj=back;
            u=next;
        }
    }
    q[b][0][i]=ga;
    #pragma unroll
    for (int k=0;k<16;++k) q[b][1+k][i]=g[k];
    q[b][27][i]=gone;
    q[b][28][i]=da;
    q[b][29][i]=H?da:0.f;
    q[b][30][i]=H?ce:0.f;
    q[b][31][i]=S?ce:0.f;
    __syncthreads();
    float *out=partial+(m*64+blockIdx.x)*512;
    #pragma unroll
    for (int k=b;k<32;k+=16) {
        float total=0.f;
        #pragma unroll
        for (int l=0;l<16;++l) total+=q[l][k][i];
        out[k*16+i]=total/1024.f;
    }
}

// Re-evaluate only logits at a different point from the path for backpropagation.
__device__ float alternate(const float *x,const float *w,int i) {
    float h=fmaxf(0.f,x[0]*w[i]);
    #pragma unroll
    for(int t=1;t<10;++t) {
        float v=w[i]*x[t];
        #pragma unroll
        for(int k=0;k<16;++k) v+=w[16+16*i+k]*unit(h,k);
        h=fmaxf(0.f,v);
    }
    float z=0;
    #pragma unroll
    for(int k=0;k<16;++k) z+=w[272+16*(i%10)+k]*unit(h,k);
    return z;
}

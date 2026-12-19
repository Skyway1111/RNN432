// Statistics of individual gradients for a forecast node. Compensate training noise separately.
extern "C" __global__ void batch(const float *rows, float *stats, int models, int packs) {
    int j=blockIdx.x*128+threadIdx.x;
    if (j>=432) return;
    int trial=blockIdx.y/models, model=blockIdx.y%models;
    const float *src=rows+((trial*packs*models+model)*1024)*432+j;
    float a=0,b=0,c=0,d=0;
    for(int k=0;k<packs;++k) {
        #pragma unroll 8
        for(int i=0;i<512;++i){
            float x=src[i*432],y=src[(i+512)*432],p=x+y;
            a+=x; b+=x*x; c+=p; d+=p*p;
        }
        src+=models*1024*432;
    }
    float q=1.f/(packs*512), m=a*q;
    float *out=stats+(trial*models+model)*3*432+j;
    out[0]=m;
    out[432]=fmaxf(0.f,b*q-m*m);
    out[864]=fmaxf(0.f,.5f*q*(d-c*q*c));
}

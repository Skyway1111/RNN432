// One half-warp per first member. Ranks descend. Identity on any tied row.
__device__ __forceinline__ float get(float x, int j) {
    return __shfl_sync(0xffffffff,x,j,16);
}
__device__ __forceinline__ int indexof(bool b) {
    unsigned mask = __ballot_sync(0xffffffff,b);
    return max(0,__ffs((mask >> (threadIdx.x & 16)) & 0xffff)-1);
}
extern "C" __global__ void mates(float *x, const float *coins, const int *modes,
                                 int draws, int raw, const int *masks) {
    int n=blockIdx.y, b=blockIdx.x*16+threadIdx.x/16, i=threadIdx.x%16;
    float *row = x+(n*draws*512+b)*10;
    float u = i<10 ? row[i] : -1e30f;
    int rank=0, equal=0;
    #pragma unroll
    for (int j=0;j<10;j++) {
        float a=get(u,j);
        rank += a>u;
        equal += a==u;
    }
    unsigned tied=__ballot_sync(0xffffffff,equal>1);
    bool tie = ((tied>>(threadIdx.x&16))&0xffff)!=0;
    float f = 4*coins[n*512+b];
    int coin=int(f);
    bool flip = f-coin<.5f;
    int h=indexof(rank==0),s=indexof(rank==1),t=indexof(rank==2);
    float a=get(u,h),v=get(u,s),c=get(u,t);
    int near=a-v<=v-c ? 0 : 2;
    for (int j=raw;j<draws;j++) {
        int mode=modes[j];
        int m=mode<10 ? mode : mode<12 ? 4 : mode<14 ? 2 : mode<16 ? 6 : 4;
        int r=m==2 ? 0 : m==3 ? 2 : m==4 ? near : m==5 ? 2-near :
              m==6 ? 6+coin : m==7 ? 9 : (coin<2 ? 0 : 2);
        int q=m==7 ? 8 : 1;
        int left=indexof(rank==r), right=indexof(rank==q);
        bool edit = !tie;
        if (mode>=10) {
            int mask = masks[n];
            int count = ((mask>>left)&1)+((mask>>right)&1);
            bool yes = count==2 || (count==1 && flip);
            edit &= mode==16 ? flip : yes!=(mode&1);
        }
        float z=get(u,edit && i==left ? right : edit && i==right ? left : i);
        if (i<10) row[j*5120+i]=z;
    }
}

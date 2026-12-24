"""Race thousands of 432-weight learners on one GPU. One block is one learner, and everything it touches stays in shared memory.
Same update rule as az/learner.cpp. Rounding differs, so compare populations rather than single runs."""
import numpy as np, cupy as cp
SRC=r'''
#define B 32
#define SYNC __syncthreads();
#define UN _Pragma("unroll")
typedef unsigned char u8;
extern "C" __global__ void train(float*S,const float*X,const u8*Y,const float*C,int U){
  __shared__ float w[432],h[10][16][B],d[10][16][B],x[10][B],p[10][B]; __shared__ int y[B];
  const int q=threadIdx.x,r=q&31,b=q>>5; float*W=S+(size_t)blockIdx.x*1296;
  for(int i=q;i<432;i+=128) w[i]=W[i];
  SYNC
  for(int u=0;u<U;++u){
    float A[4],R[4][16],Q[4][16],O[3][16],P[4][10];
    UN for(int k=0;k<4;++k){ A[k]=w[4*b+k]; UN for(int j=0;j<16;++j){ R[k][j]=w[16+16*(4*b+k)+j]; Q[k][j]=w[16+16*j+4*b+k]; } UN for(int o=0;o<10;++o) P[k][o]=w[272+16*o+4*b+k]; }
    UN for(int k=0;k<3;++k) UN for(int j=0;j<16;++j) O[k][j]= b+4*k<10 ? w[272+16*(b+4*k)+j] : 0.f;
    float G[4][4]={},Ga[4]={},Go[3][4]={}; const int ti=(q&15)>>2,tj=q&3,grp=q>>4;
    for(int row=0;row<1024;row+=B){
      const float*xx=X+((size_t)u*1024+row+r)*10;
      for(int t=b;t<10;t+=4) x[t][r]=xx[t];
      if(!b) y[r]=Y[u*1024+row+r];
      SYNC
      for(int t=0;t<10;++t){
        float z[4],v=x[t][r]; UN for(int k=0;k<4;++k) z[k]=A[k]*v;
        if(t) UN for(int j=0;j<16;++j){ float e=h[t-1][j][r]; UN for(int k=0;k<4;++k) z[k]+=R[k][j]*e; }
        UN for(int k=0;k<4;++k) h[t][4*b+k][r]=fmaxf(z[k],0.f);
        SYNC
      }
      { float z[3]={0,0,0}; UN for(int j=0;j<16;++j){ float e=h[9][j][r]; UN for(int k=0;k<3;++k) z[k]+=O[k][j]*e; } UN for(int k=0;k<3;++k) if(b+4*k<10) p[b+4*k][r]=z[k]; }
      SYNC
      { float m=p[0][r],den=0,z[3]; UN for(int o=1;o<10;++o) m=fmaxf(m,p[o][r]); UN for(int o=0;o<10;++o) den+=expf(p[o][r]-m);
        UN for(int k=0;k<3;++k) z[k]= b+4*k<10 ? expf(p[b+4*k][r]-m)/den-(y[r]==b+4*k) : 0.f;
        SYNC
        UN for(int k=0;k<3;++k) if(b+4*k<10) p[b+4*k][r]=z[k]; }
      SYNC
      for(int t=9;t>=0;--t){
        float z[4]={0,0,0,0};
        if(t==9){ UN for(int o=0;o<10;++o){ float e=p[o][r]; UN for(int k=0;k<4;++k) z[k]+=P[k][o]*e; } }
        else { UN for(int j=0;j<16;++j){ float e=d[t+1][j][r]; UN for(int k=0;k<4;++k) z[k]+=Q[k][j]*e; } }
        UN for(int k=0;k<4;++k) d[t][4*b+k][r]= h[t][4*b+k][r]>0 ? z[k] : 0.f;
        SYNC
      }
      // Each 4x4 tile of the gradient is shared by eight threads, four rows apiece.
      UN for(int s0=0;s0<4;++s0){ const int s=4*grp+s0;
        for(int t=0;t<10;++t){ float a[4]; UN for(int k=0;k<4;++k) a[k]=d[t][4*ti+k][s];
          if(!tj){ float v=x[t][s]; UN for(int k=0;k<4;++k) Ga[k]+=a[k]*v; }
          if(t) UN for(int l=0;l<4;++l){ float e=h[t-1][4*tj+l][s]; UN for(int k=0;k<4;++k) G[k][l]+=a[k]*e; } }
        UN for(int o=0;o<3;++o) if(ti+4*o<10){ float a=p[ti+4*o][s]; UN for(int l=0;l<4;++l) Go[o][l]+=a*h[9][4*tj+l][s]; } }
      SYNC
    }
    const float lr=C[3*u],eta=C[3*u+1],sc=C[3*u+2];
    float*red=&h[0][0][0]+432*grp;
    UN for(int k=0;k<4;++k){ if(!tj) red[4*ti+k]=Ga[k]; UN for(int l=0;l<4;++l) red[16+16*(4*ti+k)+4*tj+l]=G[k][l]; }
    UN for(int o=0;o<3;++o) if(ti+4*o<10) UN for(int l=0;l<4;++l) red[272+16*(ti+4*o)+4*tj+l]=Go[o][l];
    SYNC
    for(int I=q;I<432;I+=128){ float g=0; UN for(int k=0;k<8;++k) g+=(&h[0][0][0])[432*k+I]; g*=1.f/1024.f;
      float m=W[432+I],v=W[864+I]; m+=.1f*(g-m); v=.999f*v+.001f*g*g; W[432+I]=m; W[864+I]=v; w[I]=(1.f-.001f*lr)*w[I]-eta*m/(sqrtf(v)*sc+1e-8f); }
    SYNC
  }
  for(int i=q;i<432;i+=128) W[i]=w[i];
}
extern "C" __global__ void score(const float*S,const float*X,const u8*Y,int n,int*hits){
  __shared__ float w[432]; __shared__ int H[128]; const int q=threadIdx.x; const float*W=S+(size_t)blockIdx.x*1296;
  for(int i=q;i<432;i+=128) w[i]=W[i];
  SYNC
  int c=0;
  for(int row=q;row<n;row+=128){
    float h[16]; UN for(int i=0;i<16;++i) h[i]=0;
    for(int t=0;t<10;++t){ float v=X[row*10+t],z[16]; UN for(int i=0;i<16;++i){ z[i]=w[i]*v; UN for(int j=0;j<16;++j) z[i]+=w[16+16*i+j]*h[j]; } UN for(int i=0;i<16;++i) h[i]=fmaxf(z[i],0.f); }
    float best=-1e30f; int a=0; for(int o=0;o<10;++o){ float z=0; UN for(int j=0;j<16;++j) z+=w[272+16*o+j]*h[j]; if(z>best){best=z;a=o;} }
    c+=a==Y[row];
  }
  H[q]=c; SYNC
  if(!q){ int s=0; for(int k=0;k<128;++k) s+=H[k]; hits[blockIdx.x]=s; }
}'''
MOD=cp.RawModule(code=SRC,options=("-use_fast_math",)); TRAIN,SCORE=MOD.get_function("train"),MOD.get_function("score")
STEP,CAP=512,24064
def second(x): return cp.argpartition(x,-2,axis=-1)[...,-2].astype(cp.uint8)
def rates(t):
    t=np.asarray(t,float); lr=.01*np.minimum(t/16384,1)*np.maximum(.01**(2*t/1048576),.01); return np.stack([lr,lr/(1-.9**(t+1)),1/np.sqrt(1-.999**(t+1))],-1)
def pack(W,M=None,V=None):
    W=np.asarray(W,"f"); z=np.zeros_like(W); return np.stack([W,z if M is None else M,z if V is None else V],1).astype("f")
def update(S,t,x,part=4096):
    """Apply batches x (updates, 1024, 10) to every learner in S (learners, 3, 432) in place."""
    y,c=second(x),cp.asarray(rates(np.arange(t,t+len(x))),cp.float32)
    for k in range(0,len(S),part): q=S[k:k+part]; TRAIN((len(q),),(128,),(q,x,y,c,cp.int32(len(x))))
def accuracy(S,x):
    h=cp.zeros(len(S),cp.int32); SCORE((len(S),),(128,),(S,x,second(x),cp.int32(len(x)),h)); return h.get()/len(x)
def race(S,seed,start=0,end=24576,keep=(),rows=32768,chunk=2):
    """Finish time and accuracy curve of each learner on one shared stream, plus requested states."""
    S=cp.asarray(S,cp.float32).copy(); g=cp.random.default_rng(seed); e=cp.random.default_rng(seed+10**6); curve=[]; kept={}
    for t in range(start,end,chunk):
        update(S,t,g.standard_normal((chunk,1024,10),dtype=cp.float32)); n=t+chunk
        if n%STEP==0:
            curve.append(accuracy(S,e.standard_normal((rows,10),dtype=cp.float32)))
            if n in keep: kept[n]=S.get()
    c=np.array(curve).T; ok=c>=.75; r=ok[:,:-2]&ok[:,1:-1]&ok[:,2:]
    return np.where(r.any(1),start+(r.argmax(1)+1)*STEP,CAP),c,kept

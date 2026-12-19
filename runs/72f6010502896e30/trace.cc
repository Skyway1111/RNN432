// Compare the propagated piecewise-linear representation to a direct FP32 recurrence.
#include "crossing.cc"
extern "C" void trace_row(const double *weights,const Row *r,int n,const float *x,float *out) {
    Weights w(weights);
    Knots b[2];
    Stats s{};
    Solve<true,Full> solve{w,*r,s,1<<30};
    int k=int(r->k);
    V z=w.start(r->x[0],r->x[1]),v=w.a;
    for(int t=2;t<=k;t++)z=w.step(z,r->x[t]);
    b[k&1].n=0;
    for(int t=k;t<=10;t++) {
        auto &knots=b[t&1];
        for(int i=0;i<n;i++){
            V y=z,d=v;
            float left=r->x[k];
            for(int j=0;j<knots.n && knots.x[j]<=x[i];j++){
                y+=d*(knots.x[j]-left);
                d+=knots.jump[j];
                left=knots.x[j];
            }
            y+=d*(x[i]-left);
            V a=w.start(r->x[0],r->x[1]);
            for(int j=2;j<=std::min(t,9);j++)a=w.step(a,j==k?x[i]:r->x[j]);
            if(t==10)a=apply(w.o,relu(a),V{});
            float *o=out+(n*(t-k)+i)*48;
            _mm512_storeu_ps(o,y);
            _mm512_storeu_ps(o+16,a);
            _mm512_storeu_ps(o+32,d);
        }
        if(t<10 && !solve.layer(z,v,knots,b[(t+1)&1],t))__builtin_trap();
    }
}

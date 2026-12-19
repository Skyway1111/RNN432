#include "../../az/tiny.cpp"

// Stop before consuming the next training batch. Exact support is checked in Python.
extern "C" int approach(int t, int n, const double *data, double *state, int *who) {
    int end=t+n;
    while (t<end) {
        train(t, 1, 1, data, state, state); // train's output aliases the updated weight
        data += 2*batch;
        ++t;
        double a=state[0], b=state[1];
        if (a*b<=0) continue;
        int j=std::abs(a)<=std::abs(b) ? 0 : 1;
        double lr=.04/std::sqrt(2.) * (t/16384.) * std::pow(.01,2.*t/1048576.);
        double m=state[weights+j] / (1.-std::pow(.9,t));
        double v=state[2*weights+j] / (1.-std::pow(.999,t));
        if (std::abs(state[j])<=lr*std::copysign(1.,a)*m/(std::sqrt(v)+1e-8)) {
            *who=j;
            return t;
        }
    }
    *who=-1;
    return end;
}

// Intervene for 256 updates. The unedited paths always use the stock kernel.
extern "C" double controlled(int t, int n, int arms, const double *data, double *state, double *out) {
    constexpr int C=8, I=12, G=14, Z=16, J=18, S=20;
    double error=0;
    for (int i=0; i<n; ++i, ++t, data+=2*batch, out+=arms*weights) {
        double prior[22][weights];
        auto row=[&](int a){return state+3*weights*a;};
        double lr=.04/std::sqrt(2.) * (t/16384.) * std::pow(.01,2.*t/1048576.);
        double decay=1.-.001*lr;
        for (int a=0;a<arms;++a) std::copy_n(row(a),weights,prior[a]);
        train(t,1,arms,data,state,out);
        auto first=[&](int a,int ref) {
            std::copy_n(row(ref)+weights,2*weights,row(a)+weights);
            for (int j=0;j<weights;++j)
                row(a)[j]=row(ref)[j]+decay*(prior[a][j]-prior[ref][j]);
        };
        auto norm=[&](int a) {
            double q=0;
            for (int j=0;j<weights;++j) {
                double x=row(a)[j]-decay*prior[a][j];
                q+=x*x;
            }
            return std::sqrt(q);
        };
        auto length=[&](int a,int ref) {
            double v=norm(ref), u=norm(a);
            if (u>0) {
                for (int j=0;j<weights;++j) {
                    double base=decay*prior[a][j];
                    row(a)[j]=base+(row(a)[j]-base)*(v/u);
                }
            }
            error=std::max(error,std::abs(norm(a)-v));
        };
        for(int h=0;h<2;++h) {
            if (i==0) {
                first(I+h,C);
                first(G+h,3*h);
            }
            length(J+h,Z+h);
            length(S+h,3*h);
        }
        for(int a=I;a<arms;++a) std::copy_n(row(a),weights,out+a*weights);
    }
    return error;
}

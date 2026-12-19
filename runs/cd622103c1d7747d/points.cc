// Same SIMD recurrence as the iid comparator. The layout supplies the label.
#include "direct.cpp"
extern "C" double weighted(const double *w,const double *x,int n){
    Net<double> net(w);
    D sum{};
    for(int i=0;i<n;i+=8){
        auto at=[&](int k){return load(x+n*k+i);};
        D h[2][16];
        net.first(at(0),at(1),h[1]);
        for(int j=2;j<10;j++)net.step<8>(h[(j-1)&1],at(j),h[j&1]);
        sum+=net.predict(h[1])==at(10)?at(11):D{};
    }
    return _mm512_reduce_add_pd(sum);
}

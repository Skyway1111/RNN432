// Within each batch, group eight signs by column. Columns can be true or shuffled cubes.
// Return both recurrent derivatives, T and a smooth proxy for the strict fraction.
template<int D>
static void pressure(const float *w,const float *panel,int n,float *total,float *margin) {
    const int k=n/8, O=D*(D+1);
    V T[D*D]{}, M[D*D]{};
    for (int b=0;b<k;b+=16) {
        V h[8][D],r[8][D],live[8][D], gap[8][D],outer[8][D];
        V worst=_mm512_set1_ps(1.e30f), corner{};
        for (int s=0;s<8;++s) {
            auto input=[&](int j){return read(panel+j*n+s*k+b);};
            V x=input(0), y=input(1), z=input(2), l[D];
            for (int i=0;i<D;++i) h[s][i]=_mm512_max_ps(x*w[i],V{});
            for (int i=0;i<D;++i) {
                V a=y*w[i];
                for (int j=0;j<D;++j) a+=w[D+i*D+j]*h[s][j];
                r[s][i]=_mm512_max_ps(a,V{});
            }
            V f[3]{};
            for (int i=0;i<D;++i) {
                V a=z*w[i];
                for (int j=0;j<D;++j) a+=w[D+i*D+j]*r[s][j];
                l[i]=_mm512_max_ps(a,V{});
                live[s][i]=flag(a);
                for (int j=0;j<3;++j) f[j]+=w[O+j*D+i]*l[i];
            }
            V u[3],v[3],m{},other{};
            for (int j=0;j<3;++j) {
                V a=hot(input(3),j), q=hot(input(4),j);
                u[j]=a-q;
                v[j]=2.f*(a-(1.f-a-q));
                m+=f[j]*u[j];
                other+=f[j]*v[j];
            }
            V value=_mm512_min_ps(m,other);
            corner=(value<worst) ? _mm512_set1_ps(s) : corner;
            worst=_mm512_min_ps(value,worst);
            for (int i=0;i<D;++i) {
                V a{},p{};
                for (int j=0;j<3;++j) {
                    a+=w[O+j*D+i]*u[j];
                    p+=w[O+j*D+i]*v[j];
                }
                gap[s][i]=live[s][i]*a;
                outer[s][i]=live[s][i]*((m<=other) ? a : p);
            }
        }
        // Derivative of atan(m/.20)/.20 at the bottleneck m.
        V weight=1.f/(.04f+worst*worst);
        for (int s=0;s<8;++s) {
            V t[D]{}, v[D]{}, pick=weight*hot(corner,s);
            for (int i=0;i<D;++i) {
                outer[s][i]*=pick;
                for (int j=0;j<D;++j) {
                    t[j]+=gap[s][i]*w[D+i*D+j];
                    v[j]+=outer[s][i]*w[D+i*D+j];
                }
            }
            for (int i=0;i<D;++i) {
                t[i]*=flag(r[s][i]);
                v[i]*=flag(r[s][i]);
                for (int j=0;j<D;++j) {
                    T[i*D+j]+=gap[s][i]*r[s][j]+t[i]*h[s][j];
                    M[i*D+j]+=outer[s][i]*r[s][j]+v[i]*h[s][j];
                }
            }
        }
    }
    for (int j=0;j<D*D;++j) {
        total[D+j]=_mm512_reduce_add_ps(T[j])/n;
        margin[D+j]=_mm512_reduce_add_ps(M[j])/k;
    }
}

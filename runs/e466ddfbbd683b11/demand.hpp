// Within each batch, group eight signs by column. Columns can be true or shuffled cubes.
// Return both recurrent derivatives, T and a smooth proxy for the strict fraction.
template<int D,int S=8>
static void pressure(const float *w,const float *panel,int n,float *total,float *margin,int mode=1) {
    const int k=n/S, O=D*(D+1);
    V T[D*D]{}, M[D*D]{};
    for (int b=0;b<k;b+=16) {
        V h[S][D],r[S][D],live[S][D], gap[S][D],outer[S][D];
        V worst=_mm512_set1_ps(1.e30f), corner{}, low{}, low_id{};
        for (int s=0;s<S;++s) {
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
            if constexpr(S==16) if (s==8) {
                low=worst;
                low_id=corner;
                worst=_mm512_set1_ps(1.e30f);
            }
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
        if constexpr(S==16) if (mode==2) {
            corner=low<=worst ? low_id : corner;
            worst=_mm512_min_ps(low,worst);
        }
        V weight=1.f/(.04f+worst*worst);
        for (int s=0;s<S;++s) {
            V t[D]{}, v[D]{}, pick=weight*hot(corner,s);
            for (int i=0;i<D;++i) {
                if constexpr(S==16) {
                    // 2 joint, 3 independent, 4 lower only, 5 higher only, 6 transfer.
                    if (mode==6) outer[s][i]=s<8 ? gap[s][i]*.125f : V{};
                    else if (mode==2) outer[s][i]*=pick;
                    else if (s<8) outer[s][i]*=(mode==5 ? V{} : hot(low_id,s)/(.04f+low*low));
                    else outer[s][i]*=(mode==4 ? V{} : pick);
                    if (mode==3) outer[s][i]*=.5f;
                } else outer[s][i]*=pick;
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

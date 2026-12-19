// Independent CPU traversal of each sequence, with three forks after position eight.
#include <algorithm>
#include <cmath>
#include <cstdint>

struct Model {
    double a[16], transposed[16][16], o[10][16];

    explicit Model(const float *p) {
        for (int i=0; i<16; i++) {
            a[i]=p[i];
            for (int j=0; j<16; j++) transposed[j][i]=p[16+16*i+j];
        }
        for (int i=0; i<10; i++)
            for (int j=0; j<16; j++) o[i][j]=p[272+16*i+j];
    }

    void step(const double *u, double x, double *v) const {
        for (int i=0; i<16; i++) v[i]=a[i]*x;
        for (int j=0; j<16; j++)
            for (int i=0; i<16; i++) v[i]+=u[j]*transposed[j][i];
        for (int i=0; i<16; i++) v[i]=std::max(0.,v[i]);
    }

    void eight(const double *x, double *h) const {
        double b[16];
        std::fill_n(h,16,0.);
        for (int t=0; t<8; t+=2) {
            step(h,x[t],b);
            step(b,x[t+1],h);
        }
    }

    int answer(const double *h, const double *x, double *z) const {
        double m[16], l[10]={};
        step(h,x[8],m);
        step(m,x[9],z);
        for (int j=0; j<10; j++)
            for (int k=0; k<16; k++) l[j]+=o[j][k]*z[k];
        return int(std::max_element(l,l+10)-l);
    }
};

static void add(const double *v,double *total,double *square) {
    for (int i=0; i<16; i++) {
        total[i]+=v[i];
        square[i]+=v[i]*v[i];
    }
}

static double spread(double sum,double ss,int n) {
    return std::sqrt(std::max(0.,ss/n-(sum/n)*(sum/n)));
}

extern "C" void check(int nmodels,int nc,int n,const float *w,const double *cal,
                      const double *input,const double *direction,double *signal,uint8_t *answer) {
    for (int m=0; m<nmodels; m++) {
        const Model net(w+432*m);
        double total[16]={}, square[16]={}, sd[16], h[16], z[16], sumx[10]={};
        for (int k=0; k<nc; k++) {
            net.eight(cal+10*k,h);
            add(h,total,square);
        }
        for (int i=0; i<16; i++) {
            sd[i]=spread(total[i],square[i],nc);
            total[i]=square[i]=0.;
        }
        double *hidden=signal+m*480, *read=hidden+160, *choices=hidden+320;
        uint8_t *observed=answer+3*n*m;
        for (int k=0; k<n; k++) {
            const double *x=input+10*k, *eta=direction+16*k;
            net.eight(x,h);
            observed[3*k]=net.answer(h,x,z);
            add(z,total,square);
            for (int j=0; j<10; j++) {
                sumx[j]+=x[j];
                for (int i=0; i<16; i++) hidden[16*j+i]+=x[j]*z[i];
            }
            for (int t=0; t<2; t++) {
                double u[16];
                int sign=1-2*t;
                for (int i=0; i<16; i++) u[i]=h[i]+.1*sign*sd[i]*eta[i];
                int c=net.answer(u,x,z);
                observed[3*k+1+t]=c;
                for (int i=0; i<16; i++) choices[16*c+i]+=sign*eta[i]/n;
            }
        }
        for (int i=0; i<16; i++) {
            double s=spread(total[i],square[i],n);
            double mu=0;
            for (int j=0; j<10; j++) mu+=net.o[j][i]/10;
            for (int j=0; j<10; j++) {
                double &v=hidden[16*j+i];
                v=s ? (v-sumx[j]*total[i]/n)/(n*s) : 0;
                read[16*j+i]=(net.o[j][i]-mu)*s;
            }
        }
    }
}

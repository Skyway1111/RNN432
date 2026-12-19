// The odd output makes reflected final signs exact duplicates for P and Q.
// Sum the teacher contrast between first signs before mixing in common CE.
static void scalar(const double *x,double center,int teacher,double *g) {
    constexpr double v=6./9;
    const double r=.9/(1.+std::exp(-x[0])), *B=x+3;
    double A[2], W[2][2], dw[2][2]{}, dr=0.;
    for(int j=0;j<2;++j) {
        A[j]=x[1+j]-center*B[j];
        W[j][0]=(B[j]-r*A[j])/(1.-r);
        W[j][1]=(A[j]-B[j])/(1.-r);
    }
    std::fill(g,g+7,0.);
    double carry[2][2];
    for(int j=0;j<2;++j) {
        for(int i=0;i<2;++i) {
            double first=v*A[i], d=x[1+j]+B[j]*(first-center);
            // Only needed when the second step has crossed a gate.
            for(int pair=0;pair<2;++pair) {
                double b=pair?r:1.;
                if(b*first< -1.) d+=W[j][pair]*(-1.-b*first);
                if(b*first>  1.) d+=W[1-j][pair]*(b*first-1.);
            }
            carry[j][i]=d;
            double dk=0.;
            for(int k=0;k<2;++k) {
                double z=k?H:L;
                double f=z+std::clamp(d,-z,z), h=z+std::clamp(r*d,-z,z);
                double a=x[5]*f+x[6]*h;
                double e=std::exp(-std::abs(a));
                double common=-std::copysign((1.-e*e)/(1.+e+e*e),a)/8.;
                double label=teacher==2 ? (k ? (j?1.:-1.) : 0.)/8.
                                       : teacher*((i^j^k)?-.125:.125);
                g[5]+=common*f;
                g[6]+=common*h;
                if(teacher==2) {
                    g[5]+=label*f;
                    g[6]+=label*h;
                }
                if(-z<d && d<=z) dk+=(common+label)*x[5];
                if(-z<r*d && r*d<=z) {
                    dk+=(common+label)*r*x[6];
                    dr+=(common+label)*d*x[6];
                }
            }
            g[1+j]+=dk;
            g[3+j]+=dk*(first-center);
            double df=dk*B[j];
            for(int pair=0;pair<2;++pair) {
                double b=pair?r:1.;
                if(std::abs(b*first)<=1.) continue;
                double sign=first>0 ? 1. : -1.;
                int who=first>0 ? 1-j : j;
                dw[who][pair]+=dk*(b*std::abs(first)-1.);
                df+=dk*sign*b*W[who][pair];
                if(pair) dr+=dk*std::abs(first)*W[who][pair];
            }
            g[1+i]+=v*df;
            g[3+i]-=v*center*df;
        }
    }
    if(teacher!=2) for(int pair=0;pair<2;++pair) {
        double b=pair?r:1., force=0.;
        bool linear=std::abs(v*A[0])<1. && std::abs(v*A[1])<1.;
        for(int j=0;j<2;++j) {
            double a=b*carry[j][0], c=b*carry[j][1];
            auto wedge=[](double z){return std::clamp(z,-L,L)-std::clamp(z,-H,H);};
            force+=(j?-1.:1.)*(wedge(a)-wedge(c));
            linear=linear && L<a && a<H && L<c && c<H;
        }
        // Avoid inventing a label signal on the exact flat direction B+ = B-.
        if(linear) force=-b*v*(A[0]-A[1])*(B[0]-B[1]);
        g[5+pair]+=teacher*.125*force;
    }
    for(int j=0;j<2;++j) {
        double delta=dw[j][0]-dw[j][1];
        double da=(dw[j][1]-r*dw[j][0])/(1.-r);
        g[1+j]+=da;
        g[3+j]+=delta/(1.-r)-center*da;
        dr-=delta*W[j][1]/(1.-r);
    }
    g[0]=dr*r*(1.-r/.9);
}

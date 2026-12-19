// Split only high-slope sectors near a possible zero of the logit contrast.
thread_local int orientation=1;
inline int refine(const double *cuts, double *points, double a, double b, double c, double f,
                  double d, double e, int s) {
    if ((REFINE==2 && s==orientation) || (REFINE==3 && s!=orientation)) {
        std::copy_n(cuts,5,points);
        return 4;
    }
    int n=0;
    points[0]=cuts[0];
    for (int i=0;i<4;++i) {
        double lo=cuts[i], hi=cuts[i+1], mid=.5*(lo+hi);
        double x=std::cos(mid), y=std::sin(mid);
        double p=c*x+a*y>0 ? d : 0., q=f*x+b*y>0 ? e : 0.;
        double A=p*a+q*b, C=p*c+q*f;
        double K=std::hypot(A,C);
        if(K>8) {
            double z=std::atan2(-C,A);
            if(z>M_PI_2) z-=M_PI;
            if(z<-M_PI_2) z+=M_PI;
            for(double root : {z-M_PI,z,z+M_PI}) {
                if (root<lo-8/K || root>hi+8/K) continue;
                for(double offset : {-8.,-1.,0.,1.,8.}) {
                    double theta=root+offset/K;
                    if (theta>lo && theta<hi) points[++n]=theta;
                }
            }
        }
        points[++n]=hi;
    }
    return n;
}

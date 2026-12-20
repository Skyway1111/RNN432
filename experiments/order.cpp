#include <algorithm>
#include <cmath>
// Four separator values are actual H,L and the two largest prefix inputs M,S.
extern "C" void measure(int n, const double *a, const double *drive, const double *weight,
                        const double *x, double *out) {
    for(int i=0;i<n;i++, drive+=32,weight+=16,x+=4,out+=22) {
        double gain[16],span[16],offset[16],lo=0,hi=0,bound=0;
        double knots[36],value[36];
        int count=4;
        std::copy(x,x+4,knots);
        for(int j=0;j<16;j++){
            double plus=drive[j],minus=drive[j+16],gap=plus-minus;
            span[j]=std::abs(gap);
            gain[j]=gap>=0 ? weight[j] : -weight[j];
            offset[j]=std::max(plus,minus);
            double c=gap*weight[j];
            bound+=std::abs(c);
            if(a[j]!=0){
                knots[count++]=-plus/a[j];
                knots[count++]=-minus/a[j];
                if(a[j]>0)hi+=c;else lo+=c;
            }else{
                double v=gain[j]*std::clamp(offset[j],0.,span[j]);
                hi+=v;lo+=v;
            }
        }
        std::sort(knots,knots+count);
        auto eval=[&](double u){
            double v=0;
            for(int j=0;j<16;j++)v+=gain[j]*std::clamp(offset[j]+a[j]*u,0.,span[j]);
            return v;
        };
        for(int j=0;j<count;j++)value[j]=eval(knots[j]);
        for(int j=0;j<4;j++)out[j]=eval(x[j]);
        out[4]=hi;out[5]=lo;out[6]=bound;
        // Extrema and normal masses, using the survival function on the high side.
        for(int k=0;k<2;k++){
            double sign=k ? -1.:1.,edge=sign*x[k+2],observed=sign*x[k];
            auto tail=[](double x){return .5*std::erfc(x/std::sqrt(2.));};
            double plateau=k ? -lo : hi,prob=0,after=0;
            double best=plateau,beyond=plateau,worst=plateau;
            double prev=edge,v=sign*out[k+2];
            int crossings=0;
            for(int j=0;j<count;j++){
                int ix=k ? count-1-j:j;
                double u=sign*knots[ix],q=sign*value[ix];
                if(u<edge)continue;
                best=std::max(best,q);
                if(u>=observed)beyond=std::max(beyond,q);
                worst=std::min(worst,q);
                if(u>prev && (v>0 || q>0)){
                    double left=prev,right=u;
                    if((v>0)!=(q>0)){
                        double root=prev+(u-prev)*(v/(v-q));
                        if(q>0)left=root;else right=root;
                        ++crossings;
                    }
                    double width=tail(left)-tail(right);
                    prob+=width;
                    if(prev>=observed)after+=width;
                }
                prev=u;v=q;
            }
            if(plateau>0){
                prob+=tail(prev);
                after+=tail(prev);
            }
            double *p=out+7+7*k;
            p[0]=best;p[1]=beyond;p[2]=worst;
            p[3]=prob/tail(edge);p[4]=after/tail(observed);p[5]=crossings;p[6]=sign*eval(sign*(prev+1.))-plateau;
        }
        out[21]=std::max(std::abs(value[count-1]-hi),std::abs(value[0]-lo));
    }
}

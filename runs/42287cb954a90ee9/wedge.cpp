// Label-matched and radius-matched interventions use the identical training primitive.
#include "train.cpp"

namespace {
constexpr int arms=10,near128=6;
struct Pairs {
    double xy[arms][2*b];
    void fill(const double *batch,const double *threshold,double S,double *metrics) {
        for(int i=0;i<b/2;i++){
            int j=i+b/2;
            double u=abs(batch[i]),y=batch[i+b];
            bool pick=y>0&&abs(u-y)<threshold[4]*(u+y);
            bool far=y>0&&std::min(u,y)<threshold[4]*max(u,y);
            double r=u,t=y;
            if(pick||far) {
                r=(u>y?u+y:y-u)/std::sqrt(2.);
                t=(u>y?u-y:u+y)/std::sqrt(2.);
            }
            double e=std::exp(-S*abs(u-y));
            double weight=y>0?u*(u+y)*e*e/((1+e)*(1+e)):0.;
            metrics[0]+=1.;
            metrics[1]+=weight;
            metrics[2]+=pick;
            metrics[3]+=pick?2*(u-y)*(u-y):0.;
            metrics[4]+=pick?2*(r-t)*(r-t):0.;
            metrics[5]=max(metrics[5],abs(u*u+y*y-r*r-t*t));
            metrics[6]+=pick!=(t>0&&std::min(r,t)<threshold[4]*max(r,t));
            metrics[7]+=far?weight:0.;
            for(int k=0;k<arms;k++){
                double a=k<8?u:r,c=k<8?y:t;
                bool shift=false;
                if(k==1) shift=y>0;
                else if(k>=2&&k<8){
                    shift=y>0&&abs(u-y)<threshold[k-2]*(u+y);
                    metrics[8+k-2]+=shift?weight:0.;
                    metrics[14+k-2]+=shift;
                }else if(k==9) shift=pick;
                xy[k][i]=a; xy[k][i+b]=c;
                xy[k][j]=shift?-c:-a;
                xy[k][j+b]=shift?-a:-c;
            }
            for(int l:{i,j})
                metrics[20]+=(xy[near128][l]>xy[near128][l+b])!=(xy[9][l]>xy[9][l+b]);
        }
    }
};
}

extern "C" void wedge(int start,int steps,const double *data,const double *threshold,
                      double S,State *state,double *hist,double *sums,double *metrics) {
    Pairs z;
    for(int t=0;t<steps;t++,data+=2*b){
        int it=start+t;
        double rate=.04/sqrt(2.)*it/16384.*std::pow(.01,it/524288.);
        z.fill(data,threshold,S,metrics);
        for(int k=0;k<arms;k++){
            double gm[n],gv[n],norm=0.;
            State &st=state[k];
            double *lag=hist+6*k;
            if(it==8192) {deviations(Shape(st.w),lag); std::copy(lag,lag+2,lag+2);}
            lag[4]*=.9; lag[5]*=.999;
            double scale=rate/(1.-lag[4]),bias=1./sqrt(1.-lag[5]);
            grad<b>(st.w,z.xy[k],z.xy[k]+b,gm);
            grad<b>(st.w,data,data+b,gv);
            for(int i=0;i<n;i++){
                st.m[i]=.9*st.m[i]+(1.-.9)*gm[i];
                st.v[i]=.999*st.v[i]+(1.-.999)*gv[i]*gv[i];
                double step=-scale*st.m[i]/(bias*sqrt(st.v[i])+1.e-8);
                st.w[i]=st.w[i]*(1.-rate*.001)+step;
                norm+=step*step;
            }
            if(it>=10240)
                measure(st.w,lag,lag+2,gm,gv,norm,true,sums+k*24);
            std::copy(lag,lag+2,lag+2);
            deviations(Shape(st.w),lag);
        }
    }
}

// Four-dimensional motion only. Linear restoring force, state-dependent random kicks.
#include <algorithm>
#include <cmath>

extern "C" void motion(int count, int arms, int reps, const double *lookup,
                       const double *data, const double *noise, double *state, double *stats) {
#ifdef PUSH
    constexpr int stride=18;
#else
    constexpr int stride=12;
#endif
    for (int h=0;h<arms;h++,data+=stride,stats+=10) {
        const double S=data[0], H=data[1], *K=data+2, *C=data+5;
        for(int j=0;j<reps;j++,state+=4) {
            double x=state[0], y=state[1], r=state[2], s=state[3];
            for(int t=0;t<count;t++,noise+=2) {
                double add[2];
                const double pos[] = {x,y};
                for(int i=0;i<2;i++) {
                    double b=std::abs(pos[i])*S*1024;
                    if(b>24575) stats[9]++;
                    b=std::min(24575.,b);
                    int q=int(b);
                    const double *p=lookup+2*q;
                    double u=(p[0]+(b-q)*(p[2]-p[0]))*H;
                    double v=(p[1]+(b-q)*(p[3]-p[1])+0.316302575782/S/S)*H;
                    double avg=H*H*pos[i]*pos[i];
                    auto corr=[&](double k) {
                        return std::max(0.,k ? k*(u-avg) : v-avg) / 1024;
                    };
                    add[i]=corr(data[8+i]);
                    stats[3+i]+=corr(data[10+i]);
                }
#ifdef PUSH
                add[0]+=2*data[14]*x;
                add[1]+=2*data[17]*y;
                double ab=C[1]+data[15]*x+data[16]*y;
                if(C[0]+add[0]<0 || (C[0]+add[0])*(C[2]+add[1])<ab*ab) stats[9]++;
                double a=sqrt(std::max(0.,C[0]+add[0])), b=a>0 ? ab/a : 0.;
#else
                double a=sqrt(C[0]+add[0]), b=a>0 ? C[1]/a : 0.;
#endif
                double c=sqrt(std::max(0.,C[2]+add[1]-b*b));
                r=.9*r+.1*(-H*x+a*noise[0]);
                s=.9*s+.1*(-H*y+b*noise[0]+c*noise[1]);
#ifdef PUSH
                r+=.1*data[12];
                s+=.1*data[13];
#endif
                x+=K[0]*r+K[1]*s;
                y+=K[1]*r+K[2]*s;
                stats[0]+=x*x; stats[1]+=x*y; stats[2]+=y*y;
                stats[5]+=std::abs(x); stats[6]+=std::abs(y);
                stats[7]+=x; stats[8]+=y;
            }
            state[0]=x; state[1]=y; state[2]=r; state[3]=s;
        }
    }
}

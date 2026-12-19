// Polar integration of first and second gradient moments for two normal inputs.
constexpr double pi=M_PI, tau=2*pi;
constexpr int LUT=4096;
struct Radial { double first, square, linear; };
struct Sector { double u,y,uu,uy,yy; };

static inline Radial radial(double b, const Radial *table) {
    double h=LUT*std::abs(b)/(1+std::abs(b));
    int i=std::min(int(h),LUT-1);
    double x=h-i;
    auto l=table[i],r=table[i+1];
    return {l.first+x*(r.first-l.first),l.square+x*(r.square-l.square),
            l.linear+x*(r.linear-l.linear)};
}

template<bool precise> static Sector integrate(double lo,double hi,double x,double y,double label,
                                              const Radial* table) {
    // Split the angular interval at the margin zero and resolve its confidence layer.
    constexpr double p4[]={-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526};
    constexpr double w4[]={.3478548451374539,.6521451548625461,.6521451548625461,.3478548451374539};
    double cuts[64]={lo,hi};
    int n=2;
    double slope=std::sqrt(x*x+y*y);
    if(slope>1.) {
        double root=std::atan2(-x,y);
        if(root>pi/2) root-=pi;
        if(root<-pi/2) root+=pi;
        for(double z:{root,root+(root<0 ? pi:-pi)}) {
            if(lo<z&&z<hi) cuts[n++]=z;
            for(double h=1.5/slope;h<1.65;h*=precise?2.:5.) {
                if(lo<z+h&&z+h<hi) cuts[n++]=z+h;
                if(lo<z-h&&z-h<hi) cuts[n++]=z-h;
                if(n>=60) break;
            }
            if(n>=60)break;
        }
    }
    std::sort(cuts,cuts+n);
    Sector m={};
    for(int i=1;i<n;i++) {
        int split=precise ? int(1+(cuts[i]-cuts[i-1])*4) : 1;
        double h=(cuts[i]-cuts[i-1])/(2*split);
        for(int r=0;r<split;r++) {
            double mid=cuts[i-1]+(2*r+1)*h;
            for (int q=0;q<4;q++) {
                double theta=mid+h*p4[q], u=std::cos(theta), v=std::sin(theta);
                double b=label*(u*x+v*y), weight=h*w4[q]/tau;
                Radial f=radial(b,table);
                double d=label*weight*(b>0 ? std::sqrt(pi/2)-f.first : f.first);
                double dd=weight*(f.square+(b>0 ? 2-2*f.linear:0));
                m.u+=d*u; m.y+=d*v;
                m.uu+=dd*u*u; m.uy+=dd*u*v; m.yy+=dd*v*v;
            }
        }
    }
    return m;
}

struct Moments { Grad avg, draw; double square[N]; };

template<bool precise=false> static Moments field(const double* w, const Radial *table,
                                                  const double* normal) {
    Moments f={};
    double count=0;
    for(double sign:{-1.,1.}) {
        double h=std::max(0.,sign*w[A]), r=std::max(0.,sign*w[B]);
        double j=h*w[L]+r*w[J], k=h*w[C]+r*w[K];
        double cuts[]={-pi/2,pi/2,sign*pi/4,
                       w[A]?std::atan(-j/w[A]):0., w[B]?std::atan(-k/w[B]):0.};
        std::sort(cuts,cuts+5);
        for(int i=0;i<4;i++,normal+=3) {
            double lo=cuts[i],hi=cuts[i+1],mid=.5*(lo+hi);
            if(hi<=lo)continue;
            double p=(hi-lo)/tau, sp=std::sqrt(p);
            count+=sp*normal[0];
            bool gj=j*std::cos(mid)+w[A]*std::sin(mid)>0;
            bool gk=k*std::cos(mid)+w[B]*std::sin(mid)>0;
            if(!gj&&!gk)continue;
            double d=gj ? w[D] : 0., e=gk ? w[E] : 0.;
            auto m=integrate<precise>(lo,hi,d*j+e*k,d*w[A]+e*w[B],mid<sign*pi/4?-1.:1.,table);
            double ru=m.u/sp,ry=m.y/sp;
            double a=std::sqrt(std::max(m.uu-ru*ru,0.));
            double b=a>0?(m.uy-ru*ry)/a:0.;
            double c=std::sqrt(std::max(m.yy-ry*ry-b*b,0.));
            double du=ru*normal[0]+a*normal[1],dy=ry*normal[0]+b*normal[1]+c*normal[2];
            double cross=h>0 ? sign*e*w[C]:0.;
            double su[]={cross+(h>0?sign*d*w[L]:0.), r>0?sign*(d*w[J]+e*w[K]):0.,
                         e*h,e*r,d*h,d*r,gj?j:0.,gk?k:0.};
            double sy[]={d,e,0.,0.,0.,0.,gj?w[A]:0.,gk?w[B]:0.};
            for(int v=0;v<N;v++) {
                f.avg.g[v]+=su[v]*m.u+sy[v]*m.y;
                f.draw.g[v]+=su[v]*du+sy[v]*dy;
                f.square[v]+=su[v]*su[v]*m.uu+2*su[v]*sy[v]*m.uy+sy[v]*sy[v]*m.yy;
            }
            f.avg.cross+=cross*m.u;
            f.draw.cross+=cross*du;
        }
    }
    for(int v=0;v<N;v++) {
        double mu=f.avg.g[v];
        f.draw.g[v]=mu+(f.draw.g[v]-mu*count)/std::sqrt(M);
        f.square[v]=mu*mu+(f.square[v]-mu*mu)/M;
    }
    f.draw.cross=f.avg.cross+(f.draw.cross-f.avg.cross*count)/std::sqrt(M);
    return f;
}

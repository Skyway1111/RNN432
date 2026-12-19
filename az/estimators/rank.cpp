// Piecewise-affine sweep over the last of the three leading inputs.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using Vector = std::array<double,16>;
struct Jump {
    double x;
    Vector d;
};
struct Crossing {
    double x;
    int unit;
};
using Jumps = std::vector<Jump>;
constexpr double INF = std::numeric_limits<double>::infinity();
enum Mode { EXACT, THREE, FROZEN, CHORD, SHORT, TERMINAL };

double survival(double x) { return .5*std::erfc(x*.7071067811865475244); }

struct Line {
    const double *a, *R, *O, *x;
    int i, j, k, mode;
    bool sparse;
    long limit;
    long ops=0, dense=0;
    int roots=0, pieces=0;
    double result[3]={};

    void charge(int n) {
        if (ops+n>limit) throw 0;
        ops+=n;
        dense+=n;
    }

    template<int Rows>
    void project(Vector &out,const double *m,const Vector &in) {
        out={};
        const bool close=ops+16*(Rows+1)>limit;
        if (close && ops+16>limit) throw 0;
        int count=0;
        for (int g=0;g<16;g++) {
            if (sparse && in[g]==0.) continue;
            ++count;
            if (close && ops+16+Rows*count>limit) throw 0;
            for (int r=0;r<Rows;r++) out[r]+=m[Rows*g+r]*in[g];
        }
        ops+=Rows*count+(sparse ? 16 : 0);
        dense+=Rows*16;
    }

    // Each new ReLU root sends a single column of the next matrix.
    template<int Rows>
    void propagate(int t,double lo,double hi,Vector &z,Vector &d,Jumps &ev,Jumps &next,const double *m) {
        Vector c{}, v{}, a0{}, b0{};
        charge(16);
        for (int r=0;r<16;r++) if (z[r]>0 || (z[r]==0 && d[r]>0)) {
            a0[r]=z[r];
            b0[r]=d[r];
        }
        project<Rows>(c,m,a0);
        project<Rows>(v,m,b0);
        if (t!=9) {
            charge(16);
            for (int r=0;r<16;r++) c[r]+=a[r]*x[t+1];
        }
        next.clear();
        for (size_t e=0;e<=ev.size();e++) {
            charge(33);
            const double end=e==ev.size()?hi:ev[e].x;
            Vector b{};
            Crossing changes[16];
            int n=0;
            for (int r=0;r<16;r++) {
                b[r]=z[r]+(end-lo)*d[r];
                if ((z[r]<0 && b[r]>0) || (z[r]>0 && b[r]<0)) {
                    charge(4+Rows);
                    const double cut=lo-z[r]/d[r];
                    int l=n++;
                    while (l && changes[l-1].x>cut) {
                        charge(1);
                        changes[l]=changes[l-1];
                        --l;
                    }
                    changes[l]={cut,r};
                }
            }
            roots+=n;
            for (int l=0;l<n;l++) {
                const int r=changes[l].unit;
                Jump h{changes[l].x,{}};
                for (int u=0;u<Rows;u++) h.d[u]=m[Rows*r+u]*std::abs(d[r]);
                next.push_back(h);
            }
            if (e==ev.size()) break;
            // Pass an inherited jump through the gates open at that knot.
            charge(16);
            Vector dz=ev[e].d;
            // Simultaneous jumps share one left and one right derivative at a zero.
            while (e+1<ev.size() && ev[e+1].x==end) {
                charge(16);
                ++e;
                for (int r=0;r<16;r++) dz[r]+=ev[e].d[r];
            }
            for (int r=0;r<16;r++) {
                const double old=d[r];
                d[r]+=dz[r];
                if (b[r]<0) dz[r]=0;
                else if (b[r]==0) dz[r]=std::max(0.,d[r])-std::min(0.,old);
            }
            Jump jump{end,{}};
            project<Rows>(jump.d,m,dz);
            next.push_back(jump);
            z=b;
            lo=end;
        }
        z=c;
        d=v;
        ev.swap(next);
    }

    template<int Rows>
    double winning(const Vector &v,const Vector &d,double x0,double x1,int q) {
        charge(1);
        double low=0, high=x1-x0;
        ++pieces;
        for (int g=0;g<Rows;g++) if (g!=q) {
            charge(4);
            const double delta=v[g]-v[q],s=d[q]-d[g];
            if (s>0) low=std::max(low,delta/s);
            else if (s<0) high=std::min(high,delta/s);
            else if (delta>0 || (delta==0 && g<q)) return 0;
            if (low>=high) return 0;
        }
        charge(26);
        return survival(x0+low)-survival(x0+high);
    }

    // True labels are j, k, i as x passes the two earlier leaders.
    template<int Rows>
    void scores(double lo,Vector &c,Vector &d,const Jumps &ev) {
        size_t n=0;
        for (int g=0;g<3;g++) {
            int label=g==0?j:g==1?k:i;
            if (Rows==3) label=label==k?2:int(label>std::min(i,j));
            const double end=g==0?x[j]:g==1?x[i]:INF;
            while (lo<end) {
                charge(7);
                const double right=std::min(end,n<ev.size()?ev[n].x:INF);
                if (right>lo) result[g]+=winning<Rows>(c,d,lo,right,label);
                if (right==INF) break;
                charge(Rows+1);
                for (int r=0;r<Rows;r++) c[r]+=(right-lo)*d[r];
                if (n<ev.size() && ev[n].x==right) {
                    charge(Rows);
                    for (int r=0;r<Rows;r++) d[r]+=ev[n].d[r];
                    ++n;
                }
                lo=right;
            }
        }
    }

    void frozen(double lo,Vector &c,Vector &d) {
        charge(3);
        const double u=.5*(x[i]+x[j])-lo;
        for (int t=k;t<=9;t++) {
            charge(32);
            for (int r=0;r<16;r++) if (c[r]+u*d[r]<=0) c[r]=d[r]=0;
            Vector start=c, slope=d;
            if (t<9) {
                project<16>(c,R,start);
                project<16>(d,R,slope);
                charge(16);
                for (int r=0;r<16;r++) c[r]+=a[r]*x[t+1];
            } else {
                project<10>(c,O,start);
                project<10>(d,O,slope);
            }
        }
    }

    void chord(double lo,Vector &c,Vector &d,Jumps &ev) {
        const double B=x[j], A=x[i];
        charge(15);
        const double s=std::min(.08,.25*(A-B));
        const double last=A+.8;
        const double seven[]={lo,B-std::min(.08,.5*(B-lo)),B+s,.5*(B+A),A-s,A+.08,last};
        const double five[]={lo,B,.5*(B+A),A,last};
        const int count=mode==SHORT?5:7;
        const double *pts=count==5?five:seven;
        Vector prev{},old{},base=c;
        for (int l=0;l<count;l++) {
            Vector z{},h{};
            charge(17);
            for (int r=0;r<16;r++) z[r]=base[r]+(pts[l]-lo)*a[r];
            for (int t=k;t<=9;t++) {
                for (int r=0;r<16;r++) h[r]=std::max(0.,z[r]);
                if (t<9) {
                    project<16>(z,R,h);
                    charge(16);
                    for (int r=0;r<16;r++) z[r]+=a[r]*x[t+1];
                } else project<10>(z,O,h);
            }
            if (!l) c=z;
            else {
                charge(31);
                Vector slope{};
                Jump jump{pts[l-1],{}};
                for (int r=0;r<10;r++) {
                    slope[r]=(z[r]-prev[r])/(pts[l]-pts[l-1]);
                    jump.d[r]=slope[r]-old[r];
                }
                if (l==1) d=slope;
                else ev.push_back(jump);
                old=slope;
            }
            prev=z;
        }
    }

    void integrate(double hi,Jumps &ev,Jumps &next) {
        const double lo=x[k];
        Vector c{},d{},h{};
        for (int t=0;t<k;t++) {
            charge(16);
            for (int r=0;r<16;r++) h[r]=std::max(0.,c[r]+x[t]*a[r]);
            project<16>(c,R,h);
        }
        charge(16);
        for (int r=0;r<16;r++) {c[r]+=a[r]*lo;d[r]=a[r];}
        ev.clear();
        if (mode==FROZEN) frozen(lo,c,d);
        else if (mode==CHORD || mode==SHORT || (mode==TERMINAL && k<9)) chord(lo,c,d,ev);
        else {
            for (int t=k;t<9;t++) propagate<16>(t,lo,hi,c,d,ev,next,R);
            if (mode==THREE) {
                double mat[48];
                for (int g=0;g<16;g++) {
                    mat[3*g]=O[10*g+std::min(i,j)];
                    mat[3*g+1]=O[10*g+std::max(i,j)];
                    mat[3*g+2]=O[10*g+k];
                }
                propagate<3>(9,lo,hi,c,d,ev,next,mat);
            } else propagate<10>(9,lo,hi,c,d,ev,next,O);
        }
        if (mode==THREE) scores<3>(lo,c,d,ev);
        else scores<10>(lo,c,d,ev);
        charge(15);
        const double prob=survival(x[k]);
        for (auto &v:result) v/=prob;
    }
};
}

extern "C" void integrate(int count,int mode,int sparse,double high,const double *a,const double *R,const double *O,
                          const double *x,const int *ijk,double *out,long budget) {
    Jumps ev,next;
    ev.reserve(64);
    next.reserve(64);
    for (int b=0;b<count;b++) {
        Line s{a,R,O,x+10*b,ijk[3*b],ijk[3*b+1],ijk[3*b+2],mode,bool(sparse),budget};
        try { s.integrate(high,ev,next); }
        catch (int) { out[7*b+3]=-1; return; }
        budget-=s.ops;
        std::copy(s.result,s.result+3,out+7*b);
        out[7*b+3]=s.ops;
        out[7*b+4]=s.dense;
        out[7*b+5]=s.roots;
        out[7*b+6]=s.pieces;
    }
}

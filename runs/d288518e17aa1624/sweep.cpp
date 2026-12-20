// Integrate Gaussian mass of winner segments and signed order at a fixed prefix.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;

static double mass(double lo, double hi) {
    if (hi <= lo) return 0;
    constexpr double k = 0.7071067811865475244;
    return 0.5 * (lo > 0 ? erfc(k*lo)-erfc(k*hi) : erfc(-k*hi)-erfc(-k*lo));
}

struct Run { int winner; double p; };
struct Band {
    vector<Run> runs;
    void add(int j, double p) {
        if (p <= 0) return;
        if (!runs.empty() && runs.back().winner == j) runs.back().p += p;
        else runs.push_back({j,p});
    }
    void summarize(int n, double* stats, double* edges) {
        double tot = 0, m[10] = {};
        int i = -1, j = -1;
        for (int a=0; a<int(runs.size()); ++a) {
            auto r = runs[a];
            tot += r.p;
            m[r.winner] += r.p;
            if (i < 0 || runs[i].p < r.p) i = a;
        }
        if (i < 0) return;
        // Keep the heaviest run and heaviest run with a different winner.
        for (int a=0; a<int(runs.size()); ++a)
            if (runs[a].winner != runs[i].winner && (j < 0 || runs[j].p < runs[a].p)) j = a;
        double extra = 0;
        if (j >= 0) {
            const auto &a = runs[min(i,j)], &b = runs[max(i,j)];
            edges[a.winner*n+b.winner] += min(a.p,b.p);
            extra = max(0.,tot-a.p-b.p);
        }
        double early = tot - m[n-1];
        sort(m, m+n-1);
        double veto = early - m[n-2], two = veto - m[n-3];
        sort(m,m+n);
        double redraw = tot;
        for (int t=0;t<n;++t) redraw -= m[t]*m[t]/tot;
        double summary[] = {tot, tot-m[n-1], veto, tot-m[n-1]-m[n-2], two, extra, redraw};
        for (int k=0; k<7; ++k) stats[k] = summary[k];
    }
};

static double drive(double r, double a, double x) {
    // Exact knot zeros avoid extrapolating a rounding artifact across a dark cell.
    return x == -r/a ? 0. : r+x*a;
}

static void logits(int n, int d, const double* a, const double* r, const double* o,
                   double x, double* z) {
    double u[16];
    for (int i=0; i<d; ++i) u[i] = max(0.,drive(r[i],a[i],x));
    for (int j=0; j<n; ++j) {
        double v = 0;
        for (int i=0; i<d; ++i) v += o[j*d+i]*u[i];
        z[j] = v;
    }
}

static double order(int d, const double* a, const double* p, const double* q,
                    const double* weight, double x) {
    double y = 0;
    for (int i=0;i<d;++i) {
        double h=drive(p[i],a[i],x), k=drive(q[i],a[i],x);
        double diff = h > 0 && k > 0 ? p[i]-q[i] : max(0.,h)-max(0.,k);
        y += weight[i]*diff;
    }
    return y;
}

extern "C" void integrate(int rows, int n, int d, const double* a, const double* p,
                          const double* q, const double* o, const double* conditions,
                          double* stats, double* edges, double* signs) {
    struct Win { int j; double x, p; };
    for (int s=0; s<rows; ++s, p+=d, q+=d, conditions+=5, stats+=49, signs+=2) {
        double M=conditions[0], S=conditions[1], T=conditions[2], w[16];
        int first=int(conditions[3]), second=int(conditions[4]);
        double knots[38] = {-12,12,M,S};
        int m=4;
        for (int i=0;i<d;++i) {
            double x = -p[i]/a[i];
            if (abs(x)<12) knots[m++] = x;
            w[i] = o[first*d+i] - o[second*d+i];
        }
        sort(knots,knots+m);
        Band bands[7];
        double left[10], right[10];
        logits(n,d,a,p,o,knots[0],left);
        for (int k=1;k<m;++k) {
            double l=knots[k-1], h=knots[k];
            if (l == h) continue;
            logits(n,d,a,p,o,h,right);
            int b = (l+h)/2 > M ? 0 : ((l+h)/2 > S ? 1 : 2);
            int pulse = (l+h)/2 > T ? 4 : 5;
            auto add = [&](int j,double z) {
                bands[b].add(j,z);
                if (b) bands[3].add(j,z);
                bands[pulse].add(j,z);
                bands[6].add(j,z);
            };
            int j0 = max_element(left,left+n)-left;
            if (j0 == max_element(right,right+n)-right) {
                add(j0,mass(l,h));
            } else {
                Win runs[10];
                int cnt=0;
                for (int i=0;i<n;++i) {
                    double lo=0, hi=1;
                    for (int j=0;j<n && hi>lo;++j) if (i != j) {
                        double x=left[i]-left[j], y=right[i]-right[j];
                        if (x<=0 && y<=0 && (x<0 || y<0 || i>j)) hi=lo;
                        else if (x<0) lo=max(lo,x/(x-y));
                        else if (y<0) hi=min(hi,x/(x-y));
                    }
                    if (hi>lo) {
                        double z=mass(l+(h-l)*lo,l+(h-l)*hi);
                        runs[cnt++] = {i,lo,z};
                    }
                }
                sort(runs,runs+cnt,[](const Win& u,const Win& v){return u.x<v.x;});
                for (int t=0;t<cnt;++t) add(runs[t].j,runs[t].p);
            }
            copy_n(right,n,left);
        }
        for (int b=0;b<7;++b) bands[b].summarize(n,stats+b*7,edges+b*n*n);

        for (int i=0;i<d;++i) {
            double x=-q[i]/a[i];
            if (abs(x)<12) knots[m++]=x;
        }
        sort(knots,knots+m);
        double low=0, high=0;
        double prev=order(d,a,p,q,w,knots[0]);
        for (int k=1;k<m;++k) {
            double l=knots[k-1], h=knots[k];
            double next=order(d,a,p,q,w,h);
            if (l>=M || h<=S) {
                int side = l>=M ? 1 : -1;
                double x=side*prev, y=side*next;
                if (max(x,y)>0) {
                    if (x<=0) l += (h-l)*x/(x-y);
                    else if (y<=0) h = l+(h-l)*x/(x-y);
                    (side > 0 ? high : low) += mass(l,h);
                }
            }
            prev=next;
        }
        signs[0]=high; signs[1]=low;
    }
}

// Gaussian integrals for the three-token, four-unit biasless ReLU network.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using Vec = std::array<double, 3>;
using Polygon = std::vector<Vec>;
using Layer = std::array<Vec, 4>;
constexpr double pi = 3.14159265358979323846;

Vec operator+(Vec a, Vec b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec operator-(Vec a, Vec b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec operator*(double k, Vec a) { return {k*a[0], k*a[1], k*a[2]}; }
double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
double norm(Vec a) { return std::sqrt(dot(a,a)); }
Vec cross(Vec a, Vec b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

// A plane through the origin is a straight cut on a cube face.
std::pair<Polygon, Polygon> split(const Polygon &p, Vec normal) {
    Polygon plus, minus;
    Vec a = p.back();
    double u = dot(a, normal);
    bool active = false, negative = false;
    for (Vec b : p) {
        double v = dot(b, normal);
        if ((u < 0 && v > 0) || (v < 0 && u > 0)) {
            Vec hit = (1/(u-v))*(u*b-v*a);
            plus.push_back(hit);
            minus.push_back(hit);
        }
        if (v >= 0) plus.push_back(b);
        if (v <= 0) minus.push_back(b);
        active |= v > 0;
        negative |= v < 0;
        a = b;
        u = v;
    }
    if (!active) plus.clear();
    if (active && !negative) minus.clear();
    if (plus.size() < 3) plus.clear();
    if (minus.size() < 3) minus.clear();
    return {std::move(plus), std::move(minus)};
}

// Solid angle by triangulation. First moment by integrating normals along great-circle edges.
double measure(Polygon p, Vec *first = nullptr) {
    for (auto &a : p) a = (1/norm(a))*a;
    double area = 0;
    for (size_t i=2; i<p.size(); ++i) {
        Vec a=p[0], b=p[i-1], c=p[i];
        area += std::atan2(dot(a,cross(b-a,c-a)), 1+dot(a,b+c)+dot(b,c));
    }
    if (first && !p.empty()) {
        Vec a = p.back(), v{};
        for (Vec b : p) {
            Vec n = cross(a,b);
            double s = norm(n);
            if (s) v = v + (std::atan2(s,dot(a,b))/s)*n;
            a = b;
        }
        *first = (std::sqrt(2/pi)/(4*pi))*v;
    }
    return area/(2*pi);
}

struct Integral {
    const double *w;
    double *out;
    Layer h[4]{};
    bool live[3][4]{};
    int y, z, c;

    void cell(const Polygon &p) {
        Vec first, logits[3]{};
        double mass = measure(p, &first);
        out[0] += mass;
        out[1] += 1;
        for (int i=0; i<3; ++i)
            for (int j=0; j<4; ++j) logits[i] = logits[i] + w[20+4*i+j]*h[3][j];
        Vec q = logits[y]-logits[z];
        if (q != Vec{}) {
            Vec positive{};
            out[2] += 2*measure(split(p,q).first, &positive)-mass;
            out[39] += dot(q, 2*positive-first);
        }
        int label[3] = {y,z,c};
        for (int k=0; k<3; ++k) {
            Polygon win = p;
            int i = label[k];
            for (int j=0; j<3 && !win.empty(); ++j) if (i != j) {
                Vec v = logits[i]-logits[j];
                if (v != Vec{}) win = split(win,v).first;
                else if (j < i) win.clear();
            }
            out[3+k] += measure(win);
        }
        out[6] += dot(q, first);
        double back[4], *g = out+7;
        for (int i=0; i<4; ++i) {
            double a = dot(h[3][i],first);
            g[20+4*y+i] += a;
            g[20+4*z+i] -= a;
            back[i] = w[20+4*y+i]-w[20+4*z+i];
        }
        for (int t=2; t>=0; --t) {
            double prev[4]{};
            for (int i=0; i<4; ++i) if (live[t][i]) {
                g[i] += back[i]*first[t];
                for (int j=0; j<4; ++j) {
                    int k = 4+4*i+j;
                    g[k] += back[i]*dot(h[t][j], first);
                    prev[j] += w[k]*back[i];
                }
            }
            std::copy(prev, prev+4, back);
        }
    }

    void visit(const Polygon &p, int step) {
        if (step == 12) return cell(p);
        int t=step/4, i=step%4;
        Vec v{};
        for (int j=0; j<4; ++j) v = v + w[4+4*i+j]*h[t][j];
        v[t] += w[i];
        auto [yes, no] = split(p,v);
        if (!yes.empty()) {
            h[t+1][i] = v;
            live[t][i] = true;
            visit(yes,step+1);
        }
        if (!no.empty()) {
            h[t+1][i] = {};
            live[t][i] = false;
            visit(no,step+1);
        }
    }

    void run() {
        for (c=0; c<3; ++c) for (int j=1; j<=2; ++j) for (int s : {-1,1}) {
            y = (c+j)%3;
            z = 3-y-c;
            Polygon p(3);
            for (int i=0; i<3; ++i) {
                p[i][c] = s;
                p[i][y] = i>0 ? s : -s;
                p[i][z] = i>1 ? s : -s;
            }
            if ((j==2) != (s<0)) std::swap(p[0],p[2]);
            visit(p,0);
        }
    }
};
}

extern "C" void median(int count, const double *weights, double *out) {
    for (int i=0; i<count; ++i) Integral{weights+32*i, out+40*i}.run();
}

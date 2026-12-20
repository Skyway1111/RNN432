// Subdivide preactivation chords at every sign change. Keep only winning intervals.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
struct Interval { double row, band, left, right; };
using Runs = std::vector<Interval>;
enum Rule { Full, Leaders, Chord, Hinge, Zero, Rules };

template<int D, int N> struct Solver {
    using Vec = std::array<double, D>;
    using Logits = std::array<double, N>;
    const double *a, *R, *O;
    const double *x, *widths;
    const int *idx;
    int row, k, band, target;
    bool controls;
    double bottom, top, cdf0, span, begin, end;
    std::array<Runs, Rules> runs;
    Vec anchor[N], scale[N], drive;

    static Vec relu(Vec z) {
        for (auto &v : z) v = std::max(v, 0.);
        return z;
    }

    Vec step(const Vec &h, double value) const {
        Vec z;
        for (int i = 0; i < D; ++i) {
            double s = a[i]*value;
            for (int j = 0; j < D; ++j) s += R[i*D+j]*h[j];
            z[i] = s;
        }
        return z;
    }

    Logits read(const Vec &h) const {
        Logits z{};
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < D; ++j) z[i] += O[i*D+j]*h[j];
        return z;
    }

    static double cdf(double v) { return .5*std::erfc(-v*0.7071067811865475244); }
    double quantile(double v) const {
        if (v <= bottom) return begin;
        if (v >= top) return end;
        return std::clamp(begin+(cdf(v)-cdf0)*span, begin, end);
    }

    void clip(Rule type, double l, double r, const Logits &p, const Logits &q) {
        double u = l, v = r;
        for (int i = 0; i < N; ++i) {
            if (i == target || (type == Leaders && i != idx[0] && i != idx[1] && i != k)) continue;
            double b = p[target]-p[i], c = q[target]-q[i];
            if (b == 0 && c == 0) {
                if (i < target) return;
                continue;
            }
            if (b <= 0 && c <= 0) return;
            if (b < 0) u = std::max(u, l+(r-l)*b/(b-c));
            if (c < 0) v = std::min(v, r-(r-l)*c/(c-b));
            if (u >= v) return;
        }
        u = quantile(u);
        v = quantile(v);
        if (u >= v) return;
        auto &set = runs[type];
        if (!set.empty() && set.back().row == row && set.back().band == band && set.back().right == u)
            set.back().right = v;
        else set.push_back({double(row), double(band), u, v});
    }

    // Collapsing the suffix to a chord after the actual first ReLU keeps arrival hinges.
    Logits transport(Vec h) const {
        for (int t = k+1; t < N; ++t) {
            for (int i = 0; i < D; ++i) h[i] -= anchor[t-1][i];
            h = step(h, 0);
            for (int i = 0; i < D; ++i) h[i] = anchor[t][i] + scale[t][i]*h[i];
        }
        return read(h);
    }

    void chords(Vec z, Vec y) {
        Vec l = anchor[k] = relu(z), r = relu(y);
        for (int t = k+1; t < N; ++t) {
            z = step(l, x[t]);
            y = step(r, x[t]);
            l = anchor[t] = relu(z);
            r = relu(y);
            for (int i = 0; i < D; ++i)
                scale[t][i] = y[i] == z[i] ? (z[i] > 0) : (r[i]-l[i])/(y[i]-z[i]);
        }
        clip(Chord, bottom, top, read(l), read(r));
        // Exactly zero recurrence: earlier arrivals cannot affect final logits.
        if (k == N-1) {
            Vec zero{};
            double mid = std::clamp(0., bottom, top);
            auto output = [&](double v) { return read(relu(step(zero,v))); };
            if (bottom < mid) clip(Zero, bottom, mid, output(bottom), output(mid));
            if (mid < top) clip(Zero, mid, top, output(mid), output(top));
        }
    }

    void solve(int t, double l, double r, const Vec &p, const Vec &q) {
        double cuts[D+1], root[D]{};
        int n = 0;
        for (int i = 0; i < D; ++i) {
            if ((p[i] < 0 && q[i] > 0) || (p[i] > 0 && q[i] < 0))
                cuts[n++] = root[i] = t == k ? std::clamp(-drive[i]/a[i],l,r) : l+(r-l)*p[i]/(p[i]-q[i]);
        }
        std::sort(cuts, cuts+n);
        cuts[n++] = r;
        Vec left = relu(p);
        double u = l;
        for (int j = 0; j < n; ++j) {
            double v = cuts[j];
            if (v <= u) continue;
            Vec right;
            if (v == r) right = relu(q);
            else for (int i = 0; i < D; ++i)
                // The endpoint at a known root must be zero on both adjacent segments.
                right[i] = (root[i] == v && p[i]*q[i] < 0) ? 0. : std::max(0.,
                    t == k ? drive[i]+v*a[i] : p[i]+(v-l)/(r-l)*(q[i]-p[i]));
            if (t == k && controls) clip(Hinge, u, v, transport(left), transport(right));
            if (t == N-1) {
                auto a = read(left), b = read(right);
                clip(Full, u, v, a, b);
                if (controls) clip(Leaders, u, v, a, b);
            } else solve(t+1, u, v, step(left, x[t+1]), step(right, x[t+1]));
            left = right;
            u = v;
        }
    }

    void line(double high) {
        k = idx[2];
        Vec h{};
        for (int t = 0; t < k; ++t) h = relu(step(h, x[t]));
        drive = step(h, 0.);
        double ends[] = {x[k], x[idx[1]], x[idx[0]], high};
        double edges[] = {0, widths[0], 1-widths[2], 1};
        for (band = 0; band < 3; ++band) {
            target = idx[(band+1)%3];
            begin = edges[band];
            end = edges[band+1];
            bottom = ends[band];
            top = ends[band+1];
            cdf0 = cdf(bottom);
            span = (end-begin)/(cdf(top)-cdf0);
            Vec p, q;
            for (int i = 0; i < D; ++i) {
                p[i] = drive[i]+bottom*a[i];
                q[i] = drive[i]+top*a[i];
            }
            if (controls) chords(p,q);
            solve(k, bottom, top, p, q);
        }
    }

    int batch(int rows, double high, int capacity, int *offset, double *out) {
        for (row=0; row < rows; ++row, x+=N, idx+=3, widths+=3) line(high);
        offset[0] = 0;
        for (int j = 0; j < Rules; ++j) {
            offset[j+1] = offset[j]+runs[j].size();
            if (offset[j+1] > capacity) return 0;
            for (const auto &v : runs[j]) {
                *out++ = v.row; *out++ = v.band; *out++ = v.left; *out++ = v.right;
            }
        }
        return 1;
    }
};

template<int D, int N>
int batch(int rows, const double *w, const double *x, const int *idx, const double *widths,
          double high, int controls, int capacity, int *offset, double *out) {
    Solver<D,N> a{};
    a.a = w;
    a.R = w+D;
    a.O = w+D+D*D;
    a.x = x;
    a.idx = idx;
    a.widths = widths;
    a.controls = controls;
    return a.batch(rows,high,capacity,offset,out);
}
}

extern "C" int winners(int n, int rows, const double *w, const double *x, const int *idx,
                       const double *widths, double high, int controls, int capacity,
                       int *offset, double *out) {
    auto f = n == 1610 ? batch<16,10> : n == 1604 ? batch<16,4> : n == 1603 ? batch<16,3> :
             n == 410 ? batch<4,10> : n == 404 ? batch<4,4> : batch<4,3>;
    return f(rows,w,x,idx,widths,high,controls,capacity,offset,out);
}

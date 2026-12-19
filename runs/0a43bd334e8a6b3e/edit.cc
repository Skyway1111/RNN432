#define WIDE
#define DIRECT
#include ".tmp/tri/sheet.cc"

namespace {
struct Policy {
    int unit, rec, read;
    double wr, wo;
    V route(const Weights &net, int k, bool decoy) const {
        const V *M = k < 9 ? net.r : net.o;
        if (!decoy)
            return M[unit];
        return k < 9 ? wr * M[rec] : wo * M[read];
    }
};

// M ReLU(z) + v (chord_j - ReLU(z_j)), v chosen by the treatment.
template <int ROWS> Jet incoming(Solver &s, Jet f, V v, int unit, Chain &in, Chain &out) {
    V col[16];
    std::copy_n(ROWS == 16 ? s.w.r : s.w.o, 16, col);
    col[unit] -= v;
    T left = std::max(0., f.z[unit]);
    T right = std::max(0., f.z[unit] + (s.h - s.u) * f.s[unit]);
    auto y = s.layer<ROWS, false>(col, f, in, out);
    y.z += left * v;
    y.s += (right - left) / (s.h - s.u) * v;
    return y;
}

void edited(Solver &s, Chain &in, Chain &out, Jet f, const Policy &p, int kind) {
    in.clear();
    int k = s.k;
    V v = kind == 0 ? V{} : p.route(s.w, k, kind == 2);
    for (int t = k; t < 9; t++) {
        if (t == k)
            f = incoming<16>(s, f, v, p.unit, in, out);
        else
            f = s.layer<16, false>(s.w.r, f, in, out);
        f.z += T(s.c.x[t + 1]) * s.w.a;
        in.swap(out);
    }
    if (k == 9)
        f = incoming<10>(s, f, v, p.unit, in, out);
    else
        f = s.layer<10, false>(s.w.o, f, in, out);
    s.slice<false>(f, out, 0, 1);
}
inline V project_forward(const V *m, V z) {
    V y{};
    for (int i = 0; i < 16; i++)
        y += std::max(0., z[i]) * m[i];
    return y;
}
inline V downstream(const Weights &net, V h, int k, const double *x, V diff) {
    if (k == 9)
        return project_forward(net.o, h) + diff;
    h = project_forward(net.r, h) + diff + x[k + 1] * net.a;
    for (int j = k + 2; j < 10; j++)
        h = project_forward(net.r, h) + x[j] * net.a;
    return project_forward(net.o, h);
}
} // namespace

extern "C" void integrate_edit(const double *w, const Cell *t, int m, const int *ids,
                               const double *scales, double *y) {
    Weights net(w);
    Policy p{ids[0], ids[1], ids[2], scales[0], scales[1]};
    Chain in, out;
    in.reserve(64);
    out.reserve(64);
    for (int j = 0; j < m; j++) {
        const auto &a = t[j];
        Solver start{net, a, {}, 1 << 24};
        auto f = start.prefix<false>();
        T root = start.u - f.z[p.unit] / f.s[p.unit];
        bool cross = (root > start.u && root < start.h);
        for (int kind = 0; kind < 3; kind++) {
            if (!cross && kind) {
                y[kind] = y[0];
                continue;
            }
            Solver s{net, a, {}, 1 << 24};
            edited(s, in, out, f, p, kind);
            y[kind] = (s.mass[0] + s.mass[1] + s.mass[2]) / a.norm;
        }
        y[3] = root;
        y += 4;
    }
}

extern "C" void direct_edit(const double *w, const double *x, int n, const int *ids,
                            const double *scales, int *out, int *detail) {
    Weights net(w);
    Policy p{ids[0], ids[1], ids[2], scales[0], scales[1]};
    for (int l = 0; l < n; l++, x += 10) {
        int pos[4] = {0, 0, 0, 0};
        for (int i = 1; i < 10; i++) {
            int j = std::min(4, i);
            while (j > 0 && x[i] > x[pos[j - 1]]) {
                if (j < 4)
                    pos[j] = pos[j - 1];
                j--;
            }
            if (j < 4)
                pos[j] = i;
        }
        int k = std::max(pos[0], std::max(pos[1], pos[2]));
        int a = pos[0] == k ? pos[1] : pos[0], b = pos[2] == k ? pos[1] : pos[2];
        V z = x[0] * net.a;
        for (int j = 1; j <= k; j++)
            z = project_forward(net.r, z) + x[j] * net.a;
        const double u = x[pos[3]], h = 4.5;
        double t = x[k] - z[p.unit] / net.a[p.unit];
        bool cross = x[pos[0]] <= h && t > u && t < h;
        double delta = 0.;
        if (cross) {
            delta = (x[k] - u) * (h - t) * net.a[p.unit] / (h - u) - std::max(0., z[p.unit]);
            out[8]++;
            out[9] += std::abs(t - x[a]) < std::abs(t - x[b]);
        }
        int code = behind(downstream(net, z, k, x, V{}), pos[1]) == 0;
        if (!cross)
            code *= 7;
        else
            for (int kind = 1; kind < 3; kind++) {
                V change = delta * p.route(net, k, kind == 2);
                code |= (behind(downstream(net, z, k, x, change), pos[1]) == 0) << kind;
            }
        out[code]++;
        if (detail)
            detail[l] = code;
    }
}

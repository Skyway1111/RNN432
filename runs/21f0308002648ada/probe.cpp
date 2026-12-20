#include <algorithm>
#include <cmath>
#include <iterator>

// SIMD across histories. Double precision, slot-major input, row-major output.
extern "C" void forward(int m, int n, const double* w, const double* x, double* z) {
    constexpr int B = 32;
    for (int model = 0; model < m; ++model, w += 432, z += n*10) {
        for (int r = 0; r < n; r += B) {
            alignas(64) double h[2][16][B]{};
            for (int t = 0; t < 10; ++t) {
                auto u = h[t&1], v = h[1-(t&1)];
                for (int j = 0; j < 16; ++j) {
                    for (int i = 0; i < B; ++i) u[j][i] = x[t*n+r+i] * w[j];
                    if (t) for (int l = 0; l < 16; ++l) {
                        #pragma omp simd
                        for (int i = 0; i < B; ++i) u[j][i] += w[16+16*j+l] * v[l][i];
                    }
                    for (int i = 0; i < B; ++i) u[j][i] = std::max(0.,u[j][i]);
                }
            }
            for (int j = 0; j < 10; ++j) {
                alignas(64) double a[B]{};
                for (int l = 0; l < 16; ++l) {
                    #pragma omp simd
                    for (int i = 0; i < B; ++i) a[i] += w[272+16*j+l]*h[1][l][i];
                }
                for (int i = 0; i < B; ++i) z[10*(r+i)+j] = a[i];
            }
        }
    }
}

namespace {
// Evaluate correctness after deleting any set of competitors, including ties.
struct Decision {
    int defeats = 0, top = 0;
    Decision(const double* z, int y) {
        for (int j = 0; j < 10; ++j) {
            if (z[j] > z[top]) top = j;
            if (z[j] > z[y] || (z[j] == z[y] && j < y)) defeats |= 1<<j;
        }
    }
    int hit(int veto = 0) const {return !(defeats & ~veto);}
};
}

// Values below are in the field order defined in probe.py. Save twice the
// Shapley value to represent both orders exactly in integer arithmetic.
extern "C" int outcomes(int size, int n, const int* rank, const int* count,
                         const double* a, const double* b, const double* tie,
                         const double* ordered, const double* isolated, const double* sixth,
                         int* result) {
    for (int i = 0; i < n; ++i, rank += 10, a += 10, b += 10, tie += 10,
         ordered += 10, isolated += 10, sixth += 10) {
        int y = rank[1], f = rank[4], e = 0;
        for (int j = 0; j < count[i]; ++j) e |= 1 << rank[j+4];
        Decision u(a,y), v(b,y), t(tie,y), o(ordered,y), p(isolated,y), q(sixth,y);
        int d = v.hit()-u.hit();
        int time = -1, score = -1, best = -1;
        for (int j = 0; j < 10; ++j) if (j != y && j != f) {
            if (time < 0 || std::abs(j-f) < std::abs(time-f)) time = j;
            if (score < 0 || std::abs(b[j]-b[f]) < std::abs(b[score]-b[f])) score = j;
            if (best < 0 || b[j] > b[best]) best = j;
        }
        auto veto = [&](int mask){return d-v.hit(mask)+u.hit(mask);};
        auto shap = [&](int mask) {
            // Hybrid logits copy margins relative to y, so common score shifts cancel.
            auto hybrid = [&](Decision own, Decision other) {
                return !(own.defeats & mask) && other.hit(mask);
            };
            return d + hybrid(v,u) - hybrid(u,v);
        };
        int j5 = 1<<f, j6 = 1<<rank[5], j4 = 1<<rank[3];
        int wrong = d == 1 ? u.top : v.top;
        int own = shap(j5), all = shap(e);
        int row[] = {
            u.hit(), v.hit(), d, d>0, d<0, !u.hit()&&!v.hit()&&u.top!=v.top,
            d*(wrong==f), d*bool(e & (1<<wrong)), veto(j5), veto(j6), veto(j4),
            veto(1<<time), veto(1<<score), veto(1<<best), veto(e),
            own, std::abs(own)*std::abs(d), shap(j4), shap(j6), all, std::abs(all)*std::abs(d),
            t.hit()-v.hit(), t.top!=v.top, o.hit()-u.hit(), o.hit()-u.hit()-o.hit(j5)+u.hit(j5),
            p.hit()-u.hit(), p.hit()-u.hit()-p.hit(j5)+u.hit(j5),
            q.hit()-u.hit(), q.hit()-u.hit()-q.hit(j6)+u.hit(j6),
            std::abs(veto(j5)), std::abs(d)*(wrong==f), std::abs(veto(e)),
            (u.hit(j5)-u.hit()), (v.hit(j5)-v.hit()),
            u.hit() != v.hit() && u.hit(j5) != v.hit(j5),
            u.hit() == v.hit() && u.hit(j5) != v.hit(j5),
            (u.defeats & j5)!=0, (v.defeats & j5)!=0,
            (u.hit()!=p.hit()), (u.hit()!=q.hit()),
            shap(1<<time), shap(1<<score), shap(1<<best),
            d > 0 && wrong == f, d < 0 && wrong == f,
            d > 0 && bool(e & (1<<wrong)), d < 0 && bool(e & (1<<wrong)),
            std::abs(own)*(d==0), veto((1<<rank[0])|(1<<rank[2]))
        };
        if (size != sizeof(row)/sizeof(*row)) return 1;
        std::copy(std::begin(row),std::end(row),result);
        result += sizeof(row)/sizeof(*row);
    }
    return 0;
}

extern "C" void totals(int n, int columns, int groups, const int* codes,
                       const int* metrics, long long* out) {
    for (int i = 0; i < n; ++i, metrics += columns, codes += groups) {
        for (int j = 0; j < groups; ++j) {
            auto dest = out + codes[j] * (columns+1);
            ++dest[0];
            #pragma omp simd
            for (int l = 0; l < columns; ++l) dest[1+l] += metrics[l];
        }
    }
}

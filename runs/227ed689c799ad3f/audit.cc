#define WIDE
#define DIRECT
#include "sheet.cc"

// Expose central x pieces for independent differentiation and vertical integration.
extern "C" int pieces(const double *w, const Cell *row, double *z, int n) {
    Weights net(w);
    Solver s{net, *row, {}, 100000000};
    Chain a, b;
    Jet f = s.trace<true>(a, b);
    auto &ev = (9 - s.k) % 2 == 0 ? b : a;
    if (int(ev.size()) >= n)
        return -int(ev.size() + 1);
    T x = s.u;
    for (size_t h = 0; h <= ev.size(); h++) {
        T end = h == ev.size() ? s.h : ev[h].x;
        z[0] = x;
        z[1] = end;
        for (int j = 0; j < 10; j++) {
            z[2 + j] = f.z[j];
            z[12 + j] = f.s[j];
            z[22 + j] = f.v[j];
        }
        if (h == ev.size())
            break;
        f.z += (end - x) * f.s;
        f.s += ev[h].g;
        f.v += ev[h].t * ev[h].g;
        z += 32;
        x = end;
    }
    return ev.size() + 1;
}

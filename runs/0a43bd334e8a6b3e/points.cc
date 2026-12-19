#include ".tmp/tri/sheet.cc"

// Equal-mass strata per true-label band, sharing every prefix.
extern "C" uint64_t stagger(const double *w, int n, const Cell *rows, int m, const double *pts,
                            double *out, double *detail) {
    auto start = Clock::now();
    for (int b = 0; b < n; b++) {
        Weights net(w + 432 * b);
        int paid = SETUP + m * GEOM, active = paid;
        double estimate = 0., den = 0.;
        for (int j = 0; j < m; j++) {
            const Cell &c = rows[j];
            Solver s{net, c, {}, 1 << 26};
            int labels[3] = {s.j, s.k, s.i};
            const double *q = pts + 19 * j;
            int count = int(q[0]);
            V base = s.prefix<false>().z;
            for (int a = 0; a < 3; a++) {
                int hits = 0;
                for (int i = 0; i < count; i++) {
                    V z = base + T(q[4 + 5 * a + i] - s.u) * net.a;
                    s.cost.fan += 27;
                    for (int t = s.k + 1; t < 10; t++) {
                        z = s.project<16, false, false>(net.r, Jet{z}, bits<_CMP_GT_OQ>(z), s.cost.fan)
                                .z;
                        z += T(c.x[t]) * net.a;
                        s.cost.fan += 16;
                    }
                    z = s.project<10, false, false>(net.o, Jet{z}, bits<_CMP_GT_OQ>(z), s.cost.fan).z;
                    s.cost.fan += 10;
                    hits += behind(z, labels[a]) == 0;
                }
                double v = q[1 + a] * hits / count;
                estimate += c.w[a] * v;
                if (detail)
                    detail[(m * b + j) * 3 + a] = v;
            }
            den += c.weight;
            active += s.cost.total();
            paid += s.cost.total() + s.cost.pad;
        }
        out[3 * b] = estimate / den;
        out[3 * b + 1] = paid;
        out[3 * b + 2] = active;
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

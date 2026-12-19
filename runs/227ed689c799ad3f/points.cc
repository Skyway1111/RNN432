#include "sheet.cc"

// Counterfactual with the same lower ranks, prefixes and incoming true-label bands.
extern "C" void points(const double *w, int n, const Cell *c, int m, const double *x, int cap,
                       double *result, double *detail) {
    for (int b = 0; b < n; b++) {
        Weights net(w + 432 * b);
        int work = SETUP + m * (GEOM + 150), count = 0;
        double ans = 0., den = 0.;
        for (int g = 0; g < m; g++) {
            const Cell &row = c[g];
            Solver u{net, row, {}, cap - work};
            int q[3] = {u.j, u.k, u.i};
            const double *design = x + 18 * g;
            int nodes = u.k >= 8 ? 5 : 2;
            try {
                Jet first = u.prefix<false>();
                for (int a = 0; a < 3; a++) {
                    for (int r = 0; r < nodes; r++) {
                        u.reserve(230 + (9 - u.k) * 288);
                        Jet z;
                        z.z = first.z + T(design[3 + 5 * a + r] - u.u) * net.a;
                        u.cost.fan += 18;
                        for (int t = u.k + 1; t < 10; t++) {
                            z = u.project<16, false, false>(net.r, z, bits<_CMP_GT_OQ>(z.z),
                                                            u.cost.fan);
                            z.z += T(row.x[t]) * net.a;
                            u.cost.fan += 16;
                        }
                        V y =
                            u.project<10, false, false>(net.o, z, bits<_CMP_GT_OQ>(z.z), u.cost.fan)
                                .z;
                        u.mass[a] += (behind(y, q[a]) == 0);
                        u.cost.clip += 20;
                    }
                    u.mass[a] *= design[a] / nodes;
                }
            } catch (Limit) {
                work += u.cost.total();
                break;
            }
            work += u.cost.total();
            for (int a = 0; a < 3; a++) {
                ans += row.w[a] * u.mass[a];
                if (detail)
                    detail[3 * (b * m + g) + a] = u.mass[a];
            }
            den += row.weight;
            count++;
        }
        if (work > cap)
            __builtin_trap();
        result[3 * b] = den > 0 ? std::clamp(ans / den, 0., 1.) : .1;
        result[3 * b + 1] = work;
        result[3 * b + 2] = count;
    }
}

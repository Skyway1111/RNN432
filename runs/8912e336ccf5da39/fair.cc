// Give iid the same sparse recurrent path as the estimator and a sparse readout.
#include "gap.cc"

extern "C" int samples(const double *flat, const double *x, int n, int cap, int *out) {
    Model w(flat);
    int spent = 2048, hits = 0, rows = 0;
    while (rows < n && spent + 2512 <= cap) {
        Hidden z = w.sign[x[0] > 0].scale(std::abs(x[0])).madd(x[1], w.a);
        int skip = 0;
        for (int t = 2; t < 10; t++)
            z = w.sparse(z, x[t], skip);
        Logits scores{};
        int active = 0;
        for (int i = 0; i < 16; i++)
            if (z[i] > 0) {
                ++active;
                for (int k = 0; k < 10; k++)
                    scores.v[k] += z[i] * w.o[k][i];
            }
        int p = 0, q = 1;
        if (x[q] > x[p])
            std::swap(p, q);
        for (int t = 2; t < 10; t++) {
            if (x[t] > x[p])
                q = p, p = t;
            else if (x[t] > x[q])
                q = t;
        }
        spent += 48 + 8 * 288 - 16 * skip + 10 * active;
        hits += scores.wins(q);
        out[2 * rows] = spent;
        out[2 * rows + 1] = hits;
        ++rows;
        x += 10;
    }
    return rows;
}

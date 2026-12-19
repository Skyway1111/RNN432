// Expose all knot margins for the error attribution. No pricing or early exits.
#include "flow.cc"

extern "C" void endpoints(const double *w, const Face *f, int n, float *output) {
    Model model(w);
    Anchor base;
    for (int h = 0; h < n; ++h) {
        const auto &g = f[h];
        base.reset(model, g);
        for (int b = 0; b < 2; ++b) {
            int q = b ? g.b : g.a, p = g.up ? (b ? g.a : g.b) : g.c;
            int i = min(p, q), j = max(p, q);
            V y = base.y;
            for (int k = 0; k < 4; ++k) {
                if (k) {
                    float u = g.xp[k - 1], v = g.xq[k - 1];
                    y = base.move(model, g, i, j, i == p ? u : v, i == p ? v : u);
                }
                V d = y - at(y, q);
                V z = k ? d : y;
                *output++ = !ahead(d, q);
                *output++ = -maximum(d, READ ^ (1u << q));
                *output++ = maximum(z, READ) - minimum(z, READ);
            }
        }
    }
}

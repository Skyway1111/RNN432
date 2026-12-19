// The original solid-angle integrator, on faces subdivided by sign and magnitude order.
#include "../../az/median.cpp"

extern "C" void signs(int n, int k, const double *weights, double *out) {
    for (int r = 0; r < n; ++r) {
        Integral g{weights + 32*r, out + 39*r};
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) if (a != b) {
            int c = 3-a-b;
            for (int u : {-1,1}) for (int v : {-1,1}) for (int w : {-1,1}) {
                Polygon p(3);
                for (int i = 0; i < 3; ++i) {
                    p[i][a] = u;
                    p[i][b] = i > 0 ? v : 0;
                    p[i][c] = i > 1 ? w : 0;
                }
                if (dot(p[0], cross(p[1], p[2])) < 0) std::swap(p[0], p[2]);
                int s = k == 1 ? u : k == 2 ? u*v : u*v*w;
                g.c = a;
                g.y = s > 0 ? b : c;
                g.z = s > 0 ? c : b;
                g.visit(p, 0);
            }
        }
    }
}

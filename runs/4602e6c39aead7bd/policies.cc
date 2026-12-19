// Secondary control. Instantiate each policy at compile time like the primary solver.
#include "flow.cc"

extern "C" void specialized(const double *w, int batch, const Face *f, const Profile *r, int n, int cap,
                            int mode, int *c, double *out, float *ray) {
    constexpr int primary = STREAM | LAST | NEXT;
    auto fn = stream<primary>;
    switch (mode) {
    case primary:
        break;
    case primary | EXP:
        fn = stream<primary | EXP>;
        break;
    case primary | FIXED:
        fn = stream<primary | FIXED>;
        break;
    case STREAM | NEXT:
        fn = stream<STREAM | NEXT>;
        break;
    case STREAM | LAST:
        fn = stream<STREAM | LAST>;
        break;
    case STREAM:
        fn = stream<STREAM>;
        break;
    case STREAM | SKIP_WATCH:
        fn = stream<STREAM | SKIP_WATCH>;
        break;
    default:
        __builtin_trap();
    }
    for (int j = 0; j < batch; ++j)
        out[j] = fn(w + 432 * j, f, r, n, cap, mode, c + j * 10, ray ? ray + j * 2 * n : nullptr);
}

// Two networks share every Gaussian input. Same sampler and recurrence as gap-time.
#include "tmp/gap/iid.cc"
#include <chrono>

template <class T>
static int paired(const double *w, int n, uint64_t seed) {
    Random rng(seed);
    Net<T> a(w), b(w + 432);
    int d = 0;
    for (int k = 0; k < n; k += Net<T>::width) {
        typename Net<T>::V x[10];
        for (int i = 0; i < 10; i += 2)
            rng.normals(x[i], x[i + 1]);
        d += b.template evaluate<false>(x, nullptr) - a.template evaluate<false>(x, nullptr);
    }
    return d;
}

extern "C" uint64_t couple(const double *w, int n, uint64_t seed, int bits, int *diff) {
    using namespace std::chrono;
    auto start = steady_clock::now();
    *diff = bits == 64 ? paired<double>(w, n, seed) : paired<float>(w, n, seed);
    return duration_cast<nanoseconds>(steady_clock::now() - start).count();
}

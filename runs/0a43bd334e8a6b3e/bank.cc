// Same FP32 classifier with both inputs and runner-up labels precomputed.
#include ".tmp/direct.cpp"
#include <chrono>

namespace {
using Clock = std::chrono::steady_clock;
template <int K> int count(const Net<float> &net, const float *x, int n) {
    using V = Vec<float>;
    V hits{};
    for (int b = 0; b < n; b += 16) {
        auto input = [&](int t) { return load(x + t * n + b); };
        V z[2][16];
        net.first(input(0), input(1), z[1]);
        for (int t = 2; t < 10; t++)
            net.step<K>(z[(t - 1) & 1], input(t), z[t & 1]);
        hits += net.predict(z[1]) == input(10) ? V{} + 1.f : V{};
    }
    return int(_mm512_reduce_add_ps(hits));
}
} // namespace
extern "C" uint64_t known(const double *w, const float *x, int n, int k, int *hit) {
    auto start = Clock::now();
    alignas(64) float weights[432];
    for (int i = 0; i < 432; i++)
        weights[i] = w[i];
    Net<float> net(weights);
    *hit = k == 4 ? count<4>(net, x, n) : k == 8 ? count<8>(net, x, n) : count<16>(net, x, n);
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

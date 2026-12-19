// Reuse the archived iid arithmetic on a bundle of incoming-value strata.
#include ".tmp/direct.cpp"
#include <chrono>

namespace {
using Clock = std::chrono::steady_clock;
using V = Vec<float>;
__attribute__((noipa)) void step(const Net<float> &w, V *h, V x, V *next) {
    w.step<8>(h, x, next);
}
__attribute__((noipa)) void prefix(const Net<float> &w, V *h, V *pre) {
    for (int j = 0; j < 16; j += 8) {
        V z[8]{};
#pragma GCC unroll 16
        for (int g = 0; g < 16; g++) {
#pragma GCC unroll 8
            for (int i = 0; i < 8; i++)
                z[i] += w.r[(i + j) * 16 + g] * h[g];
        }
#pragma GCC unroll 8
        for (int i = 0; i < 8; i++)
            pre[i + j] = z[i];
    }
}
template <bool Record>
double one(const double *weights, const float *layout, int blocks, unsigned short *masks,
           int *inactive) {
    alignas(64) float w[432];
    for (int j = 0; j < 432; j++)
        w[j] = weights[j];
    Net<float> net(w);
    int skipped = 0;
    auto price = [&](V *h, int size) {
        if constexpr (Record)
            for (int j = 0; j < 16; j++)
                skipped += size * (16 - __builtin_popcount(_mm512_cmp_ps_mask(h[j], V{}, _CMP_GT_OQ)));
    };
    V sum{};
    const float *x = layout;
    auto read = [&]() {
        auto r = load(x);
        x += 16;
        return r;
    };
    for (int b = 0; b < blocks; b++) {
        int p = int(*x++), samples = int(*x++);
        V h[2][16], a = read(), y = read(), pre[16];
        net.first(a, y, h[1]);
        for (int t = 2; t < p; t++) {
            price(h[(t - 1) & 1], 16);
            step(net, h[(t - 1) & 1], read(), h[t & 1]);
        }
        price(h[(p - 1) & 1], 16);
        prefix(net, h[(p - 1) & 1], pre);
        for (int j = 0; j < samples; j++) {
            V v = read();
#pragma GCC unroll 16
            for (int i = 0; i < 16; i++)
                h[p & 1][i] = _mm512_max_ps(pre[i] + v * w[i], V{});
            for (int t = p + 1; t < 10; t++) {
                price(h[(t - 1) & 1], 16);
                step(net, h[(t - 1) & 1], read(), h[t & 1]);
            }
            price(h[1], 10);
            V q = net.predict(h[1]), label = read(), weight = read();
            auto yes = _mm512_cmp_ps_mask(q, label, _CMP_EQ_OQ);
            if constexpr (Record)
                *masks++ = yes;
            sum = _mm512_mask_add_ps(sum, yes, sum, weight);
        }
    }
    double total = 0;
    for (int j = 0; j < 16; j++)
        total += sum[j];
    if constexpr (Record)
        *inactive = skipped;
    return std::min(total, 1.);
}
} // namespace

extern "C" uint64_t switching(const double *weights, int count, const float *t, int blocks, double *out,
                              unsigned short *masks, int stride, int *inactive) {
    auto begin = Clock::now();
    for (int j = 0; j < count; j++)
        out[j] = masks ? one<true>(weights + j * 432, t, blocks, masks + stride * j, inactive + j)
                       : one<false>(weights + j * 432, t, blocks, nullptr, nullptr);
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
}

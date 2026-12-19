// The 16 lanes share a time index. Each lane follows its own sequence.
#include <algorithm>
#include <cstring>

namespace {
using V = float __attribute__((vector_size(64)));
inline V relu(V x) { return x > 0 ? x : V{}; }

struct Network {
    alignas(64) float a[16], r[16][16], o[10][16], initial[2][16]{};
    explicit Network(const double *w) {
        for (int j = 0; j < 16; j++)
            a[j] = w[j];
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) {
                r[i][j] = w[16 + 16 * i + j];
                initial[a[j] > 0][i] += a[j] * r[i][j];
                if (i < 10)
                    o[i][j] = w[272 + 16 * i + j];
            }
    }
    void first(V x, V y, V *h) const {
        for (int i = 0; i < 16; i++)
            h[i] = relu(x * (x > 0 ? V{} + initial[1][i] : V{} + initial[0][i]) + y * a[i]);
    }
    // Compute Rh just once at the fork. Other positions include the input and ReLU.
    template <bool fork = false> __attribute__((noipa)) void step(const V *h, V x, V *out) const {
        for (int j = 0; j < 16; j += 8) {
            V z[8]{};
            if constexpr (!fork)
                for (int i = 0; i < 8; i++)
                    z[i] = a[j + i] * x;
#pragma GCC unroll 16
            for (int k = 0; k < 16; k++) {
#pragma GCC unroll 8
                for (int i = 0; i < 8; i++)
                    z[i] += r[j + i][k] * h[k];
            }
#pragma GCC unroll 8
            for (int i = 0; i < 8; i++)
                out[j + i] = fork ? z[i] : relu(z[i]);
        }
    }
    V predict(const V *h) const {
        V z[10]{};
#pragma GCC unroll 16
        for (int k = 0; k < 16; k++) {
#pragma GCC unroll 10
            for (int i = 0; i < 10; i++)
                z[i] += o[i][k] * h[k];
        }
        V best = z[0], label{};
        for (int j = 1; j < 10; j++) {
            label = z[j] > best ? V{} + float(j) : label;
            best = z[j] > best ? z[j] : best;
        }
        return label;
    }
};
} // namespace

extern "C" double strata(const double *weights, const float *grid, int blocks) {
    Network net(weights);
    auto read = [&]() {
        V v;
        std::memcpy(&v, grid, sizeof(v));
        grid += 16;
        return v;
    };
    V sum{};
    for (int b = 0; b < blocks; b++) {
        int p = int(*grid++), points = int(*grid++);
        V h[2][16], x = read(), y = read(), pre[16];
        net.first(x, y, h[1]);
        for (int t = 2; t < p; t++)
            net.step(h[(t - 1) & 1], read(), h[t & 1]);
        net.step<true>(h[(p - 1) & 1], V{}, pre);
        for (int j = 0; j < points; j++) {
            V v = read();
            for (int i = 0; i < 16; i++)
                h[p & 1][i] = relu(pre[i] + v * net.a[i]);
            for (int t = p + 1; t < 10; t++)
                net.step(h[(t - 1) & 1], read(), h[t & 1]);
            V q = net.predict(h[1]), label = read(), weight = read();
            sum += q == label ? weight : V{};
        }
    }
    double total = 0;
    for (int i = 0; i < 16; i++)
        total += sum[i];
    return std::min(total, 1.);
}

#include <algorithm>
#include <cmath>

namespace {
constexpr int B = 64, D = 16, T = 10;
using V = float[B];

float dot(const V a, const V b) {
    float v = 0;
    #pragma omp simd reduction(+:v)
    for (int i = 0; i < B; ++i) v += a[i] * b[i];
    return v;
}

void add(V y, float a, const V x) {
    #pragma omp simd
    for (int i = 0; i < B; ++i) y[i] += a * x[i];
}

// x[t][i] is the ith sequence at time t. Ties go to the earlier slot.
void gradient(const float* w, const V* x, float* g) {
    alignas(64) V h[T][D], z[T]{}, high{}, norm{}, back[2][D]{};
    int first[B]{}, second[B]{};
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < D; ++j) {
            auto y = h[t][j];
            for (int i = 0; i < B; ++i) y[i] = w[j] * x[t][i];
            if (t) for (int l = 0; l < D; ++l) add(y, w[16+16*j+l], h[t-1][l]);
            for (int i = 0; i < B; ++i) y[i] = std::max(0.f, y[i]);
        }
        if (t) for (int i = 0; i < B; ++i) {
            if (x[t][i] > x[first[i]][i]) {
                second[i] = first[i];
                first[i] = t;
            } else if (t == 1 || x[t][i] > x[second[i]][i]) second[i] = t;
        }
    }
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 16; ++j) add(z[t], w[272+16*t+j], h[T-1][j]);
    }
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < B; ++i) high[i] = t ? std::max(high[i], z[t][i]) : z[t][i];
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < B; ++i) {
            z[t][i] = std::exp(z[t][i] - high[i]);
            norm[i] += z[t][i];
        }
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < B; ++i) z[t][i] = (z[t][i]/norm[i] - (second[i] == t)) / B;
        for (int j = 0; j < D; ++j) {
            g[272+16*t+j] = dot(z[t], h[T-1][j]);
            add(back[1][j], w[272+16*t+j], z[t]);
        }
    }
    std::fill_n(g, 272, 0.f);
    for (int t = T-1; t >= 0; --t) {
        auto prev = back[1-(t&1)];
        for (int j = 0; j < D; ++j) std::fill_n(prev[j], B, 0.f);
        for (int j = 0; j < D; ++j) {
            auto dy = back[t&1][j];
            for (int i = 0; i < B; ++i) if (h[t][j][i] == 0) dy[i] = 0;
            g[j] += dot(dy, x[t]);
            if (t) for (int l = 0; l < D; ++l) {
                g[16+16*j+l] += dot(dy, h[t-1][l]);
                add(prev[l], w[16+16*j+l], dy);
            }
        }
    }
}
}

extern "C" void train(int steps, const V* x, const float* rates, float* state, float* g) {
    auto w = state, m = state+432, v = state+864;
    for (int t = 0; t < steps; ++t, x += T, rates += 3) {
        gradient(w, x, g);
        #pragma omp simd
        for (int j = 0; j < 432; ++j) {
            m[j] = 0.9f*m[j] + 0.1f*g[j];
            v[j] = 0.999f*v[j] + 0.001f*g[j]*g[j];
            w[j] = rates[0]*w[j] - rates[1]*m[j] / (std::sqrt(v[j])*rates[2] + 1.e-8f);
        }
    }
}

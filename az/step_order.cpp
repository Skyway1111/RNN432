#include "centers.cpp"
// Same minibatch in each arm, warm-started from at least update 8192.
extern "C" void step(int age, int m, int n, const double *x,
                     const double *rates, State *states, State *path, int *bad,
                     double *peak) {
  for (int t = 0; t < m; t++, x += 2048) {
    const double c = 1. / std::sqrt(1. - std::pow(.999, age + t + 1));
    for (int j = 0; j < n; j++, rates++) {
      State &s = states[j];
      double g[10];
      gradient(s.w, x, g, true, true);
      double d[10];
      for (int l = 0; l < 10; l++) {
        s.m[l] = .9 * s.m[l] + .1 * g[l];
        s.v[l] = .999 * s.v[l] + .001 * g[l] * g[l];
        d[l] = 1. / (c * std::sqrt(s.v[l]) + 1.e-8);
        s.w[l] = (1. - .001 * (*rates)) * s.w[l] -
                 (*rates) * s.m[l] / (c * std::sqrt(s.v[l]) + 1.e-8);
      }
      *path++ = s;
      const double p = s.w[8] - s.w[6], q = s.w[9] - s.w[7];
      const double a = s.w[0], b = s.w[1], S = -a * p - b * q;
      if (a * b >= 0 || a * p >= 0 || b * q >= 0) {
        bad[j]++;
        continue;
      }
      // d at the updated state with current update rate. Maximum along each
      // path.
      double J[2][10];
      for (int k = 0; k < 2; k++) {
        const double r = s.w[2 + k], h = s.w[4 + k], u = std::abs(s.w[k]);
        double f = (p * r + q * h) * u / S;
        auto K = J[k];
        K[0] = p * f / S;
        K[1] = q * f / S;
        K[k] += f / s.w[k];
        std::fill_n(K + 2, 4, 0.);
        K[2 + k] = u * p / S;
        K[4 + k] = u * q / S;
        K[8] = (r * u + a * f) / S;
        K[9] = (h * u + b * f) / S;
        K[6] = -K[8];
        K[7] = -K[9];
      }
      double u = 0, v = 0, z = 0;
      for (int l = 0; l < 10; l++) {
        u += J[0][l] * d[l] * J[0][l];
        v += J[1][l] * d[l] * J[1][l];
        z += J[0][l] * d[l] * J[1][l];
      }
      peak[j] = std::max(
          peak[j], *rates * S / (16. * std::sqrt(M_PI)) *
                       (u + v + std::sqrt((u - v) * (u - v) + 4. * z * z)));
    }
  }
}

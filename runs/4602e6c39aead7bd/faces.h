#pragma once
struct Face {
    float x[10], a, b, c, up, dummy, xp[3], xq[3], bend[3];
};
struct Profile {
    float d[4], sf[4], watch;
};
static_assert(sizeof(Face) == 24 * sizeof(float) && sizeof(Profile) == 9 * sizeof(float));

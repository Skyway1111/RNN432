#pragma once
struct Face {
    float x[10], a, b, c, up, dummy, xp[3], xq[3], bend[3];
};
struct Profile {
    float d[4], sf[4], watch;
};
static_assert(sizeof(Face) == 24 * sizeof(float) && sizeof(Profile) == 9 * sizeof(float));

struct Line {
    Face f;
    float z, inv, scale, weight;
};
struct Plan {
    float knots[2][6], n, tied, follow, falling, splits, skip, gain, decay, rule;
};
static_assert(sizeof(Line) == 28 * sizeof(float) && sizeof(Plan) == 21 * sizeof(float));

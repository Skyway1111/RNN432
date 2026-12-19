#pragma once
#include "faces.h"
struct Line {
    Face f;
    float z, inv, scale, weight;
};
struct Plan {
    float knots[2][6], n, tied, follow, falling, splits, skip, gain, decay, rule;
};
static_assert(sizeof(Line)==28*sizeof(float) && sizeof(Plan)==21*sizeof(float));

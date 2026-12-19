// Last step only. Input offsets are Wh*h9. owner determines gates, x determines scores.
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

using std::min;
using std::max;
constexpr double inf = std::numeric_limits<double>::infinity();

extern "C" int envelope(int n, int cap, const double *wi, const double *out,
                        const double *owner, const double *x, double *end, int *label) {
    int longest = 0;
    for (int row = 0; row < n; ++row, owner += 16, x += 16, end += cap, label += cap) {
        std::pair<double,int> knots[17];
        constexpr int nk = 16;
        int count = 0;
        unsigned on = 0;
        for (int h = 0; h < 16; ++h) {
            knots[h] = {wi[h] ? -owner[h] / wi[h] : inf, h};
            if (wi[h] < 0 || (!wi[h] && owner[h] > 0)) on |= 1u << h;
        }
        std::sort(knots, knots + nk);
        knots[nk] = {inf, 0};
        double lo = -inf;
        for (int k = 0; k <= nk; ++k) {
            double hi = knots[k].first;
            if (lo < hi) {
                double a[10] = {}, s[10] = {};
                for (unsigned m = on; m; m &= m - 1) {
                    int h = std::countr_zero(m);
                    for (int c = 0; c < 10; ++c) {
                        a[c] += x[h] * out[10*h+c];
                        s[c] += wi[h] * out[10*h+c];
                    }
                }
                int i = 0;
                for (int j = 1; j < 10; ++j) {
                    if (lo == -inf ? (s[j] < s[i] || (s[j] == s[i] && a[j] > a[i]))
                                   : a[j] + lo*s[j] > a[i] + lo*s[i]) i = j;
                }
                // On the upper envelope the next winner has strictly larger slope.
                while (lo < hi) {
                    double stop = hi;
                    int next = i;
                    for (int j = 0; j < 10; ++j) if (s[j] > s[i]) {
                        double z = (a[i] - a[j]) / (s[j] - s[i]);
                        if (z < stop) { stop = z; next = j; }
                    }
                    if (stop > lo) {
                        if (!count || label[count-1] != i) {
                            if (count == cap) return -1;
                            label[count++] = i;
                        }
                        end[count-1] = stop;
                        lo = stop;
                    }
                    i = next;
                }
            }
            on ^= 1u << knots[k].second;
        }
        longest = max(longest, count);
        std::fill(end+count, end+cap, inf);
        std::fill(label+count, label+cap, label[count-1]);
    }
    return longest;
}

// CDF lengths, including all class changes even when neither answer is correct.
double disagreement(const double *a, const int *ca, const double *b, const int *cb) {
    double p = 0, d = 0;
    int i = 0, j = 0;
    while (p < 1) {
        double q = min(a[i], b[j]);
        if (ca[i] != cb[j]) d += q - p;
        i += a[i] == q;
        j += b[j] == q;
        p = q;
    }
    return d;
}

extern "C" void distance(int n, int na, int nb, const double *a, const int *ca,
                        const double *b, const int *cb, double *out) {
    for (int r = 0; r < n; ++r, a += na, ca += na, b += nb, cb += nb)
        out[r] = disagreement(a,ca,b,cb);
}

constexpr int all = 255;  // 8 conditional samples, one bit each

int plurality(int mask, const int *labels) {
    int votes[10] = {};
    for (int m = mask; m; m &= m - 1) ++votes[labels[std::countr_zero((unsigned)m)]];
    int c = std::max_element(votes, votes+10) - votes;
    return c;
}

template<class F>
void intervals(int k, const double *p, const int *y, int query, F f) {
    int pos[9] = {}, labels[9];
    for (int i = 0; i < 8; ++i) pos[i] = k*i;
    pos[8] = query*k;
    int n = query ? 9 : 8;
    double start = 0;
    while (start < 1) {
        double stop = 1;
        for (int i = 0; i < n; ++i) {
            stop = min(stop, p[pos[i]]);
            labels[i] = y[pos[i]];
        }
        if (stop > start) f(stop-start, labels);
        for (int i = 0; i < n; ++i) pos[i] += p[pos[i]] == stop;
        start = stop;
    }
}

int split(int mask, const double *cost) {
    int best = mask;
    for (int a = (mask-1)&mask; a > (mask^a); a = (a-1)&mask)
        if (cost[a]+cost[mask^a] < cost[best]+cost[mask^best]) best = a;
    return best;
}

// Train on 8 residuals, test on a separate 8. An encoder chooses a cell before z.
extern "C" void partitions(int n, int k, int msize, const double *p, const int *y, double *out) {
    for (int row = 0; row < n; ++row, p += k*msize, y += k*msize, out += 6) {
        double cost[256] = {}, two[256] = {};
        int first[256] = {};
        intervals(k, p, y, 0, [&](double mass, const int *labels){
            unsigned same[10] = {};
            for (int i = 0; i < 8; ++i) same[labels[i]] |= 1u << i;
            for (unsigned m = 1; m <= all; ++m) {
                int count = 0;
                for (unsigned votes : same) count = max(count,std::popcount(m&votes));
                cost[m] += mass*(std::popcount(m)-count)/8;
            }
        });
        if (msize == 8) {
            int a = split(all,cost);
            out[0] = cost[all];
            out[1] = cost[a]+cost[all^a];
            continue;
        }
        for (int m = 1; m <= all; ++m) {
            first[m] = split(m, cost);
            two[m] = cost[first[m]] + cost[m^first[m]];
        }
        int a = split(all, two), b = all^a;
        out[0] = cost[all];
        out[1] = two[all];
        out[2] = two[a]+two[b];
        int cells[] = {all, first[all], all^first[all], first[a], a^first[a], first[b], b^first[b]};
        // Empty cells are free. They may transmit another choice (fixed class zero).
        out[3] = out[4] = out[5] = 0;
        for (int q = 8; q < 16; ++q) {
            double err[7] = {};
            intervals(k, p, y, q, [&](double mass, const int *labels){
                for (int i = 0; i < 7; ++i)
                    if (plurality(cells[i], labels) != labels[8]) err[i] += mass;
            });
            out[3] += err[0]/8;
            out[4] += min(err[1], err[2])/8;
            out[5] += *std::min_element(err+3, err+7)/8;
        }
    }
}

// Relax to K possible labels after seeing z. Fit greedy medoids before seeing z.
extern "C" void coverage(int n, int k, const double *p, const int *y, double *out) {
    constexpr int m = 64;
    struct Event { double p; int old, next; };
    std::vector<Event> events;
    for (int r = 0; r < n; ++r, p += 2*m*k, y += 2*m*k, out += 8) {
        std::fill_n(out, 8, 0.);
        events.clear();
        int votes[10] = {};
        for (int i = 0; i < 2*m*k; i += k) {
            ++votes[y[i]];
            for (int j = i; p[j] < 1; ++j) events.push_back({p[j],y[j],y[j+1]});
        }
        events.push_back({1.,0,0});
        std::sort(events.begin(),events.end(),[](Event a, Event b){return a.p<b.p;});
        double prev = 0;
        for (auto e : events) {
            if (e.p > prev) {
                int counts[10], total = 0;
                std::copy_n(votes, 10, counts);
                std::sort(counts,counts+10);
                for (int t = 0, l = 0; t < 4; ++t) {
                    while (l < (1<<t)) total += counts[9-(l++)];
                    out[t] += (e.p-prev)*(2*m-total)/(2*m);
                }
                prev = e.p;
            }
            --votes[e.old];
            ++votes[e.next];
        }
        double loss[m][m], cur[2*m];
        std::fill_n(cur, 2*m, 1.);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j <= i; ++j)
                loss[i][j] = loss[j][i] = disagreement(p+k*i,y+k*i,p+k*j,y+k*j);
        int t = 0;
        for (int size = 1; size <= 8; ++size) {
            double best = inf;
            int cls = 0;
            for (int i = 0; i < m; ++i) {
                double e = 0;
                for (int j = 0; j < m; ++j) e += min(cur[j],loss[i][j]);
                if (e < best) { best = e; cls = i; }
            }
            for (int j = 0; j < m; ++j) cur[j] = min(cur[j],loss[cls][j]);
            for (int j = m; j < 2*m; ++j)
                cur[j] = min(cur[j],disagreement(p+k*j,y+k*j,p+k*cls,y+k*cls));
            if (size == (1<<t)) {
                for (int j = m; j < 2*m; ++j) out[4+t] += cur[j]/m;
                ++t;
            }
        }
    }
}

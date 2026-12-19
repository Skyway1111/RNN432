// Pack disjoint eight-row conflicts. A switch on one or two coordinates
// turns a pairwise contrast into an additive function of the remaining bits.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

struct Axis {
    int mask;
    std::vector<int> from;
};

extern "C" void pack(int n, const uint8_t* labels, uint8_t* counts, uint8_t* out) {
    int code[256] = {};
    for (int i=1; i<256; ++i) code[i] = i%2+3*code[i/2];
    std::vector<Axis> axes;
    for (int d : {1,2}) for (int mask=255; mask>0; --mask) {
        if (__builtin_popcount(mask)!=d) continue;
        // One orientation per complement pair of bit settings.
        for (int side : {0, mask^(mask&-mask)}) {
            if (side==0 && d==1 && !axes.empty() && axes.back().mask==mask) continue;
            Axis axis{mask,{}};
            for (int j=0;j<256;++j) if ((j&mask)==side) axis.from.push_back(j);
            axes.push_back(axis);
        }
    }
    int seen[6561] = {}, value[6561], stamp=0;
    for (int cube=0; cube<n; ++cube, labels+=256, out+=256) {
        bool used[256] = {};
        int total = 0;
        for (const auto& axis:axes) {
            const int m=axis.mask;
            int len[100] = {}, which[100], groups=0;
            uint8_t sites[100][128];
            for (int j:axis.from) {
                if (used[j] || used[j^m] || labels[j]==labels[j^m]) continue;
                int key=10*labels[j]+labels[j^m];
                if (len[key]==0) which[groups++]=key;
                sites[key][len[key]++]=j;
            }
            for (int g=0;g<groups;++g) {
                int a=which[g], b=10*(a%10)+a/10;
                if (a>b || len[a]<2 || len[b]<2) continue;
                if (len[a]>len[b]) std::swap(a,b);
                ++stamp;
                for (int i=0;i<len[a];++i) for (int j=0;j<i;++j) {
                    int u=sites[a][i], v=sites[a][j], sum=code[u]+code[v];
                    seen[sum]=stamp;
                    value[sum]=256*u+v;
                }
                for (int i=1;i<len[b];++i) {
                    int r=sites[b][i];
                    if (used[r]) continue;
                    for (int j=0;j<i;++j) {
                        int s=sites[b][j], sum=code[r]+code[s];
                        if (used[s] || seen[sum]!=stamp) continue;
                        int u=value[sum]/256, v=value[sum]%256;
                        if (used[u] || used[v]) continue;
                        // u+v=r+s componentwise. Each quartet has one winner.
                        for (int z:{u,v,r^m,s^m,r,s,u^m,v^m}) {
                            out[total++]=z;
                            used[z]=true;
                        }
                        break;
                    }
                }
            }
        }
        counts[cube]=total/8;
    }
}

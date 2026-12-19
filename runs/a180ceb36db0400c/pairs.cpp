// Evaluate all one- and two-coordinate substitutions. Eight independent anchors per block.
using Vec = double __attribute__((vector_size(64)));
struct State { Vec h[16]; };
struct Model { double wi[16], wh[16][16]; };

static inline State recurrent(const Model &m, const State &s) {
    State z{};
    for (int j=0; j<16; ++j)
        for (int i=0; i<16; ++i)
            z.h[i] += m.wh[i][j]*s.h[j];
    return z;
}

static inline State step(const Model &m, const State &z, Vec x) {
    State h;
    for (int i=0; i<16; ++i) {
        Vec a = z.h[i] + m.wi[i]*x;
        h.h[i] = a>0. ? a : Vec{};
    }
    return h;
}

// table: accumulate hidden states on a shared knot grid. Otherwise return individual rows.
template<bool table>
static void save(double *dst, const State &s) {
    for (int i=0; i<16; ++i) {
        Vec v = s.h[i];
        if (table) {
            auto a = ((v[0]+v[4])+(v[1]+v[5])) + ((v[2]+v[6])+(v[3]+v[7]));
            dst[i] += a;
        } else {
            for (int j=0; j<8; ++j) dst[8*i+j] = v[j];
        }
    }
}

template<bool table>
static void run(const Model &m, int blocks, const Vec *base, const Vec *target,
                int k, const double *grid, double *dst) {
    constexpr int stride = table ? 16 : 128;
    for (int b=0; b<blocks; ++b, base+=10) {
        State prefix{};
        int pair = 0;
        for (int i=0; i<10; ++i) {
            auto z = recurrent(m, prefix);
            for (int u=0; u<k; ++u) {
                auto h = step(m, z, table ? Vec{}+grid[u] : target[10*b+i]);
                for (int j=i+1; j<10; ++j) {
                    auto y = recurrent(m, h);
                    for (int v=0; v<k; ++v) {
                        auto g = step(m, y, table ? Vec{}+grid[v] : target[10*b+j]);
                        for (int t=j+1; t<10; ++t) g = step(m, recurrent(m,g),base[t]);
                        int id = ((pair+j-i-1)*k+u)*k+v;
                        save<table>(dst + stride*(1+10*k+id),g);
                    }
                    h = step(m, y, base[j]);
                }
                save<table>(dst + stride*(1+i*k+u),h);
            }
            prefix = step(m, z, base[i]);
            pair += 9-i;
        }
        save<table>(dst,prefix);
        if (!table) dst += stride*56;
    }
}

extern "C" void evaluate(const Model *m, int blocks, const Vec *base, const Vec *target,
                         int k, const double *grid, double *dst) {
    if (k==0) run<false>(*m,blocks,base,target,1,nullptr,dst);
    else run<true>(*m,blocks,base,nullptr,k,grid,dst);
}

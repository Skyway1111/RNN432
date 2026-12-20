// Batch the fast branch of NumPy 2.5.5's float32 normal sampler.
// Rare branches and the table definitions come from the installed libnpyrandom.
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <numpy/random/bitgen.h>

extern "C" float random_standard_normal_f(bitgen_t*);

struct Probe {
    int used;
    uint32_t word;
    static uint32_t next(void *p) {
        Probe &s=*(Probe*)p;
        return s.used++ ? 0x80000000u : s.word;
    }
};

struct Tables {
    int threshold[256];
    float width[256];
    Tables() {
        Probe probe;
        bitgen_t g={&probe,nullptr,Probe::next,nullptr,nullptr};
        for(int i=0;i<256;++i) {
            probe={0,uint32_t(i+512)};
            width[i]=random_standard_normal_f(&g);
            // The first non-interior integer is the first that consumes a second word.
            int lo=0,hi=1<<23;
            while(lo<hi) {
                int m=(lo+hi)/2;
                probe={0,uint32_t(i)|(uint32_t(m)<<9)};
                random_standard_normal_f(&g);
                if(probe.used==1) lo=m+1; else hi=m;
            }
            threshold[i]=lo;
        }
    }
};

struct Stream {
    int pos;
    uint32_t words[8192];
    static uint32_t next(void *p) {
        auto &s=*(Stream*)p;
        if(s.pos>=8192) { s.pos=8193; return 0x80000000u; }
        return s.words[s.pos++];
    }
};

extern "C" int normals(bitgen_t *source,Stream *s,int count,float *out) {
    static const Tables table;
    bitgen_t g={s,nullptr,Stream::next,nullptr,nullptr};
    for(int j=0;j<count;) {
        if(s->pos>8192-64) {
            int n=s->pos&~1;
            std::copy(s->words+n,s->words+8192,s->words);
            for(int k=8192-n;k<8192;k+=2) {
                uint64_t bits=source->next_uint64(source->state);
                s->words[k]=uint32_t(bits);
                s->words[k+1]=uint32_t(bits>>32);
            }
            s->pos-=n;
        }
        if(count-j>=16) {
            auto raw=_mm512_loadu_si512(s->words+s->pos);
            auto idx=_mm512_and_si512(raw,_mm512_set1_epi32(255));
            auto mag=_mm512_srli_epi32(raw,9);
            auto k=_mm512_i32gather_epi32(idx,table.threshold,4);
            auto width=_mm512_i32gather_ps(idx,table.width,4);
            unsigned reject=_mm512_cmpge_epi32_mask(mag,k);
            auto values=_mm512_mul_ps(_mm512_cvtepi32_ps(mag),width);
            auto signs=_mm512_and_si512(_mm512_slli_epi32(raw,23),_mm512_set1_epi32(INT32_MIN));
            _mm512_storeu_si512(out+j,_mm512_xor_si512(_mm512_castps_si512(values),signs));
            int n=reject ? __builtin_ctz(reject) : 16;
            j+=n;
            s->pos+=n;
            if(!reject) continue;
        }
        out[j++]=random_standard_normal_f(&g);
        if(s->pos>8192) return -1;
    }
    return 0;
}

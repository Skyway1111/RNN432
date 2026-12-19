#include "line.h"
#include <chrono>
#include <cstdint>
#include <vector>
using LineFn = void(const double*,int,const Line*,int,const Plan*,int,int,int*,double*,float*);
using FlowFn = void(const double*,int,const Face*,const Profile*,int,int,int,int*,double*,float*);
using Lines = void(int,unsigned,int,Line*);
using Faces = void(int,unsigned,const Profile*,Face*,int,double*,int*);
using Sample = int(const void*,const void*,int,uint64_t*,int,int);
struct Job {
    LineFn *line;
    FlowFn *flow;
    Lines *make;
    Faces *place;
    Sample *sample;
    const double *w;
    const float *w32;
    const Line *grid;
    const Face *faces;
    const Plan *plan;
    const Profile *profile;
    uint64_t *state;
    const double *bank;
    const float *bank32;
    int cap,m,old_m,conditional,seed,old_seed,mode;
};
extern "C" int64_t timed(const Job *j,int arm,int n,double *value) {
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    int c[12]={};
    if(arm<4){
        if(arm%2==0){
            std::vector<Line> cold;
            if(arm==2){
                cold.resize(45*j->m);
                j->make(j->m,j->seed,j->conditional,cold.data());
            }
            j->line(j->w,1,arm==2?cold.data():j->grid,45*j->m,j->plan,j->cap,0,c,value,nullptr);
        }else{
            std::vector<Face> cold;
            if(arm==3){
                cold.resize(45*j->old_m);
                j->place(j->old_m,j->old_seed,j->profile,cold.data(),1,nullptr,nullptr);
            }
            j->flow(j->w,1,arm==3?cold.data():j->faces,j->profile,45*j->old_m,j->cap,j->mode,c,value,nullptr);
        }
    } else {
        int f=arm%2;
        const void *w=f?(const void*)j->w32:(const void*)j->w;
        const void *x=f?(const void*)j->bank32:(const void*)j->bank;
        j->sample(w,arm<6?nullptr:x,n,j->state,f,8);
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

#include <chrono>
#include <cstdint>
#include <vector>
using Solve=double(const double*,const float*,int,int,int*,float*,int);
using Layout=void(int,uint64_t,int,double,double,float*,double*);
using Parent=void(const double*,int,const float*,int,const float*,int,int,int*,double*,float*);
using Legacy=void(int,unsigned,int,float*);
using Sampling=int(const void*,const void*,int,uint64_t*,int,int);
using Finite=double(const float*,const float*,const int*,int,float*);
using Lattice=double(const float*,const float*,int);
struct Job {
    Solve *solve;
    Layout *layout;
    Parent *line;
    Legacy *parent_grid;
    Sampling *sample;
    Finite *point;
    Lattice *lat;
    const double *w;
    const float *w32,*grid,*faces,*plan,*bank;
    const int *shape;
    const float *lattice;
    uint64_t *state;
    uint64_t seed;
    int k,cap,mode,m,old_seed,groups,lattice_n;
};
extern "C" int64_t elapsed(const Job *j,int arm,int n,double *value){
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    int cost[12]={};
    if(arm==0||arm==2){
        int rows=110<<j->k;
        std::vector<float> cold;
        if(arm==2){
            cold.resize(21*rows);
            j->layout(1<<j->k,j->seed,j->mode,4.5,.9999966023268753,cold.data(),nullptr);
        }
        *value=j->solve(j->w,arm==0?j->grid:cold.data(),rows,j->cap,cost,nullptr,-1);
    }else if(arm==1||arm==3){
        std::vector<float> cold;
        if(arm==3){
            cold.resize(45*j->m*28);
            j->parent_grid(j->m,j->old_seed,j->k>=4,cold.data());
        }
        j->line(j->w,1,arm==1?j->faces:cold.data(),45*j->m,j->plan,j->cap,0,cost,value,nullptr);
    }else if(arm==6){
        *value=j->point(j->w32,j->bank,j->shape,j->groups,nullptr);
    }else if(arm==7){
        *value=j->lat(j->w32,j->lattice,j->lattice_n);
    }else{
        bool f=arm!=4;
        const void *w=f?static_cast<const void*>(j->w32):j->w;
        *value=j->sample(w,nullptr,n,j->state,f,arm==8?16:(arm==9?4:8));
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

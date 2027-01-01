#include <algorithm>
#include <chrono>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>
#include <numeric>
using namespace std;
using U=uint32_t;using B=uint8_t;using Clock=chrono::steady_clock;
using Query=void(*)(const U*,const U*,int,U*);
using Lookup=void(*)(void*,const U*,int,U*);
using Merged=void(*)(void*,const B*,const U*,int,U*);
using Prefix=void(*)(const B*,const U*,int,float*,int*,double*);
extern "C" void benchmark(int n,int batch,int repeats,int m,const U*q,const U*d,
 const void**ctx,const double**ref,Query hub,Lookup rk,Merged ch,Prefix read,double*times){
 // methods: HHL, RoutingKit CH, merged CH, then packed learned tables.
 vector<int> keys(m),pos(m);iota(keys.begin(),keys.end(),0);
 vector<U> exact(batch);vector<double> pred(batch);
 mt19937 rng(809750);int groups=n/batch;
 auto run=[&](int k,int first){
    const U*p=q+2*first;
    auto start=Clock::now();
    switch(k){
       case 0:hub((const U*)ctx[0],p,batch,exact.data());break;
       case 1:rk((void*)ctx[1],p,batch,exact.data());break;
       case 2:ch((void*)ctx[m],(const B*)ctx[2],p,batch,exact.data());break;
       default:read((const B*)ctx[k],p,batch,nullptr,nullptr,pred.data());
    }
    double ns=chrono::duration<double,nano>(Clock::now()-start).count();
    for(int j=0;j<batch;j++)if(k<3)assert(exact[j]==d[first+j]);else assert(pred[j]==ref[k][first+j]);
    return ns/batch;
 };
 for(int k:keys)for(int i=0;i<min(groups,16);i++)run(k,i*batch);
 for(int r=0;r<repeats;r++){
    shuffle(keys.begin(),keys.end(),rng);
    for(int i=0;i<m;i++)pos[keys[i]]=i*groups/m;
    for(int j=0;j<groups;j++){
       shuffle(keys.begin(),keys.end(),rng);
       for(int k:keys)times[(k*repeats+r)*groups+j]=run(k,((j+pos[k])%groups)*batch);
    }
 }
}

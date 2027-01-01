#pragma once
#include "../byte_fit/price.cpp"
struct Node {uint16_t feature,child;float value;};
static_assert(sizeof(Node)==8);
struct Evidence {int l,u,width,col;};
inline Evidence proof(const OD&v,const int*id,int j){
 auto q=bounds(v,id);
 return {q.l,q.u,v.x[0].hi+v.x[1].hi-v.x[0].lo-v.x[1].lo,j};
}
struct Summary:State{
 int winner=INT32_MAX,width=0;
 inline void add(Evidence e){
    if(e.u<u || (e.u==u&&e.col<winner)){winner=e.col;width=e.width;}
    State::add({e.l,e.u});
 }
 // Equal to the runner-up can matter only when it also ties first and wins by order.
 inline bool matters(int c,int a,int b)const{
    return a>ll || b<uu || (b==u && c<winner);
 }
};
inline double risk(const Summary&s,int d,const Node*p){
 int lo=max(1,s.l);float l=lo,u=s.u,g=max(1,s.u-lo);
 float x[9]={l,u,u-l,l/u,float(s.l-s.ll),float(s.uu-s.u),(s.l-s.ll)/g,(s.uu-s.u)/g,s.width/g};
 int idx=0;
 while(p[idx].child){auto z=p[idx];idx=z.child+(x[z.feature]>z.value);}
 return abs(lo+double(min(s.u-lo,lo))*p[idx].value-d)/d;
}

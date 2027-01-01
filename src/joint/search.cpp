#include "sweep.h"
// Remove at most one member, then optimize a new candidate relative to survivors.
// A temporarily oversized survivor table is permitted, but never committed.
extern "C" void adapt(int n,int m,int h,const OD*x,const int*d,const Node*p,
 int*g,int*b,int begin,int k,const Keys*keys,int nodes,int cap,int limit,int*cursor,int*tr,double*gains){
 sweep(n,m,h,x,d,p,g,b,begin,k,keys,nodes,cap,limit,cursor,tr,gains,risk);
}

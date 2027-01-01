#include "../joint/sweep.h"
// Validation compares a common 24-feature decoder after group selection.
struct Target{
 int mode;
 inline double operator()(const Summary& s,int d,const Node*)const{
    if(mode==0)return double(s.u-d)/d;
    int gap=max(0,s.u-d-s.width);
    int twice=max(2*gap+s.width,2*(d-2*max(1,s.l)));
    return double(min(2*d,twice))/(2*d);
 }
};
extern "C" void optimize(int n,int m,int mode,const OD*x,const int*d,const Node*p,
 int*g,int*b,int begin,int k,const Keys*keys,int nodes,int cap,int limit,int*cursor,int*tr,double*gains){
 assert(mode==0||mode==1);
 sweep(n,m,1,x,d,p,g,b,begin,k,keys,nodes,cap,limit,cursor,tr,gains,Target{mode});
}

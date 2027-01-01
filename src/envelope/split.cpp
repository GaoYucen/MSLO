#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cassert>
using namespace std;
// Two Fenwick trees indexed by ordinal position in the sorted target list.
struct Acc{
 double w=0,s=0;
 void add(Acc o){w+=o.w;s+=o.s;}
};
struct Med{
 vector<Acc> t;Acc total;
 Med(int n):t(n+1){}
 void add(int i,Acc x){
   total.add(x);
   for(i++;i<int(t.size());i+=i&-i)t[i].add(x);
 }
 double risk(const double*target){
   if(total.w<=1e-12)return 0;
   Acc a;int idx=0;
   for(unsigned jump=1u<<(31-__builtin_clz((unsigned)t.size()));jump;jump>>=1){
       auto next=idx+jump;
       if(next<t.size()&&a.w+t[next].w<.5*total.w){idx=next;a.add(t[idx]);}
   }
   return total.s-2*a.s+target[min(idx,int(t.size())-2)]*(2*a.w-total.w);
 }
};
extern "C" double split(const uint8_t*data,int n,int dim,const double*y,const double*w,int least,int*out){
 double best=1e300;out[0]=out[1]=-1;
 vector<int> next(n);int head[64],sz[64];
 for(int j=0;j<dim;j++){
    fill(head,head+64,-1);fill(sz,sz+64,0);
    for(int i=0;i<n;i++){
       int b=data[j*n+i];assert(b<64);next[i]=head[b];head[b]=i;sz[b]++;
    }
    if(count(sz,sz+64,0)>=63)continue;
    double loss[64]={};
    for(int dir:{1,-1}){
       Med side(n);
       for(int b=dir==1?0:63;b>=0&&b<64;b+=dir){
          for(int i=head[b];i!=-1;i=next[i])side.add(i,{w[i],w[i]*y[i]});
          if(dir==1)loss[b]=side.risk(y);
          else if(b)loss[b-1]+=side.risk(y);
       }
    }
    int len=0;
    for(int b=0;b<63;b++){
       len+=sz[b];
       if(!sz[b]||len<least||n-len<least)continue;
       if(loss[b]<best-1e-12){best=loss[b];out[0]=j;out[1]=b;}
    }
 }
 return best;
}

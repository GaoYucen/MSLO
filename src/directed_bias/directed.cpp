#include <algorithm>
#include <vector>
#include <cstdint>
#include <cassert>
#include <cmath>
#include <cstring>
using namespace std;
using U=uint32_t;using W=uint16_t;
#ifndef COLS
#define COLS 32
#endif
constexpr int K=COLS,D=8192,F=1<<27;
struct Pair{int l,u;};
struct State{
 int l=0,ll=0,u=F,uu=F;
 void add(Pair a){
    ll=max(ll,min(l,a.l));l=max(l,a.l);
    uu=min(uu,max(u,a.u));u=min(u,a.u);
 }
};
static inline int bw(int z){return 31-__builtin_clz(z|1);}
static inline double pred(State a,int h,const float*lut){
  int l=max(1,(a.l-1)*h+1),u=(a.u+2)*h-2;
  int w=bw((u-l)/h),lev=bw(u/h);
  auto bin=[&](int z){return clamp((bw(z)-w+4)/2,0,3);};
  int key=16*(lev*16+clamp(lev-w,0,15))+4*bin(a.l-a.ll)+bin(a.uu-a.u);
  return l+double(min(u-l,l))*lut[key];
}
#include "../fast_pairs/stream.cpp"
// Four codes in each column, in order R(s), F(t), R(t), F(s).
inline Pair ev(int a,int b,int c,int d,int bits=13,bool mix=false){
 int mask=(1<<bits)-1;
 int l=(mix||(a^c)<=mask)?(a&mask)-(c&mask):0;
 int r=(mix||(b^d)<=mask)?(b&mask)-(d&mask):0;
 return {max(0,max(l,r)),(a^b)<=mask?(a&mask)+(b&mask):F};
}
extern "C" void batch(const U*file,const U*q,int n,double*y){
 auto tab=(const W*)(file+4+4608);auto p=(const float*)(file+4);
 int h=file[1],bits=file[2];bool mix=file[3];
 for(int i=0;i<n;i++){
    auto a=tab+q[2*i]*(2*K),b=tab+q[2*i+1]*(2*K);State s;
    for(int k=0;k<K;k++)s.add(ev(a[k],b[k+K],b[k],a[k+K],bits,mix));
    y[i]=pred(s,h,p);
 }
}
struct Row{State rest;int a,b,c,d,va,vb,vc,vd,t;bool hot;double old;};
extern "C" double step(int n,int m,int h,int j,int r,int mode,const int*x,const int*d,const float*lut,const int*bank,int*score,W*tag,int*out){
 vector<Row> row(n);double baseline=0;int base=j*4*n;
 auto loss=[&](State a,int t){return mode==2?double((a.u+2)*h-2-t)/t:abs(pred(a,h,lut)-t)/t;};
 auto current=[&](int i){return ev(tag[i],tag[i+n],tag[i+2*n],tag[i+3*n]);};
 for(int i=0;i<n;i++){
    State b;
    for(int k=0;k<K;k++)if(k!=j)b.add(current(4*k*n+i));
    int off=base+i;State full=b;auto val=current(off);full.add(val);
    double old=loss(full,d[i]);baseline+=old;
    row[i]={b,score[off],score[off+n],score[off+2*n],score[off+3*n],tag[off],tag[off+n],tag[off+2*n],tag[off+3*n],d[i],val.u<b.uu||(mode!=2&&val.l>b.ll),old};
 }
 double best=0;int chosen=-1,bias=0;
 constexpr int lim=D;
 vector<double> events(2*lim+2);double *at=events.data()+lim;
 for(int c=8;c<m;c++){
    if(find(bank,bank+r,c)!=bank+r)continue;
    const int*u=x+4*c*n;
    double running=0;
    if(mode!=0)fill(events.begin(),events.end(),0.);
    for(int i=0;i<n;i++){
       const auto &z=row[i];int A=u[i],B=u[n+i],C=u[2*n+i],E=u[3*n+i];
       // Each relevant bound can be old, absent or entirely new.
       if(!z.hot&&A+B>=z.rest.uu&&(mode==2||max(A-C,B-E)<=z.rest.ll))continue;
       int a=z.a-A,b=z.b-B,e=z.c-C,f=z.d-E;
       auto scoreAt=[&](int t){
          State v=z.rest;
          v.add(ev(a>t?A+r*D:z.va,b>t?B+r*D:z.vb,e>t?C+r*D:z.vc,f>t?E+r*D:z.vd));
          return loss(v,z.t);
       };
       if(mode==0){running+=scoreAt(0)-z.old;continue;}
       int pts[4]={a,b,e,f};double before=z.old;
       int count=mode==2?2:4;
       for(int j=1;j<count;j++){
          int k=j,v=pts[j];while(k&&pts[k-1]<v){pts[k]=pts[k-1];k--;}pts[k]=v;
       }
       for(int j=0;j<count;j++){
          int t=pts[j];if(t<=-lim)break;
          if(j&&pts[j-1]==t)continue;
          double now=scoreAt(t-1);
          assert(t<=lim);at[t]+=now-before;before=now;
       }
    }
    if(mode==0){
       if(running<best-1e-11){best=running;chosen=c;bias=0;}
    }else{
       for(int B=lim-1;B>=-lim;B--){
          running+=at[B+1];
          if(running<best-1e-11){best=running;chosen=c;bias=B;}
       }
    }
 }
 if(chosen>=0)for(int i=0;i<4*n;i++){
    int a=x[4*chosen*n+i];
    if(a+bias<score[base+i]){tag[base+i]=W(r*D+a);score[base+i]=a+bias;}
 }
 out[0]=chosen;out[1]=bias;double after=0;
 for(int i=0;i<n;i++){
    auto t=row[i].rest;t.add(current(base+i));after+=loss(t,d[i]);
 }
 assert(abs(after-baseline-best)<1e-7);
 return -best/n;
}
extern "C" void stats(const W*tab,const U*q,int n,int h,int bits,int mix,int*out){
 for(int i=0;i<n;i++){
    auto a=tab+q[2*i]*(2*K),b=tab+q[2*i+1]*(2*K);State s;
    for(int k=0;k<K;k++)s.add(ev(a[k],b[k+K],b[k],a[k+K],bits,mix));
    out[4*i]=max(1,(s.l-1)*h+1);out[4*i+1]=(s.u+2)*h-2;out[4*i+2]=s.l-s.ll;out[4*i+3]=s.uu-s.u;
 }
}

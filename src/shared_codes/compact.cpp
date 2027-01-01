#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#include <utility>
#include <functional>
using namespace std;
using U=uint32_t;
using B=uint8_t;
constexpr U G=64,INF=0x7fffffff;
static inline U r24(const B*p){return p[0]+(U(p[1])<<8)+(U(p[2])<<16);}
static inline U r32(const B*p){U v;memcpy(&v,p,4);return v;}
static inline void w32(B*p,U v){memcpy(p,&v,4);}
static inline void w24(B*p,U v){assert(v<1u<<24);memcpy(p,&v,3);}
struct Arcs{
 const B*pos,*end;
 inline bool next(U &v,U &d){
    if(pos==end)return false;
    v=r24(pos);pos+=3;
    d=0;int s=0;
    for(;;){U b=*pos++;d|=(b&127)<<s;if(b<128)break;s+=7;}
    return true;
 }
};
struct Tiny{
 const B*base;
 U n;
 Tiny(const B*p):base(p),n(r32(p)){}
 U rank(U v)const{return r24(base+12+3*v);}
 inline U start(const B*side,U v)const{
    auto p=side+(v/G)*(4+2*G);
    auto q=p+4+2*(v%G);
    return r32(p)+q[0]+(U(q[1])<<8);
 }
 inline Arcs arcs(int k,U v)const{
    auto side=base+r32(base+4+4*k);
    return {base+start(side,v),base+start(side,v+1)};
 }
};
extern "C" U encode(const U*in,B*out,U cap){
 const U n=in[0];assert(n<(1u<<24));w32(out,n);
 U bytes=12;
 for(U i=0;i<n;i++){w24(out+bytes,in[3+i]);bytes+=3;}
 auto orig=in+3+n;
 for(int k=0;k<2;k++){
    auto side=out+bytes;w32(out+4+4*k,bytes);
    bytes+=(n/G+1)*(4+G*2);
    auto head=orig+n+1,weight=head+in[1+k];U offset=0;
    for(U i=0;i<=n;i++){
       auto p=side+(i/G)*(4+G*2);
       if(i%G==0){offset=bytes;w32(p,bytes);}
       U delta=bytes-offset;assert(delta<65536);memcpy(p+4+2*(i%G),&delta,2);
       if(i<n)for(U j=orig[i];j<orig[i+1];j++){
          assert(head[j]>i&&head[j]<n&&weight[j]<INF);
          assert(bytes+8<=cap);w24(out+bytes,head[j]);bytes+=3;
          U d=weight[j];while(d>=128){out[bytes++]=(d&127)|128;d>>=7;}
          out[bytes++]=d;
       }
    }
    orig=weight+in[1+k];
 }
 Tiny t(out);orig=in+3+n;
 for(U i=0;i<n;i++)assert(t.rank(i)==in[i+3]);
 for(int k=0;k<2;k++){
    auto head=orig+n+1,weight=head+in[1+k];
    for(U i=0;i<n;i++){
       auto a=t.arcs(k,i);U v,d;
       for(U j=orig[i];j<orig[i+1];j++){
          bool found=a.next(v,d);assert(found&&v==head[j]&&d==weight[j]);
       }
       assert(a.pos==a.end);
    }
    orig=weight+in[1+k];
 }
 return bytes;
}
struct Scratch{
 using Entry=pair<U,U>;
 vector<Entry> q[2];vector<U> dist[2],touch[2];
 explicit Scratch(U n){for(auto &d:dist)d.resize(n,INF);}
 inline void put(int k,U v,U d){
    if(dist[k][v]==INF)touch[k].push_back(v);
    dist[k][v]=d;
    auto &p=q[k];p.emplace_back(d,v);push_heap(p.begin(),p.end(),greater<Entry>());
 }
 U query(Tiny t,U s,U u){
    U best=INF;
    put(0,t.rank(s),0);put(1,t.rank(u),0);
    for(;;){
       U d0=q[0].empty()?INF:q[0][0].first,d1=q[1].empty()?INF:q[1][0].first;
       if(min(d0,d1)>=best)break;
       int k=d1<d0;
       auto &p=q[k];pop_heap(p.begin(),p.end(),greater<Entry>());
       auto [d,v]=p.back();p.pop_back();
       if(dist[k][v]!=d)continue;
       best=min(best,d+dist[k^1][v]);
       U w,cost;bool stall=false;
       auto back=t.arcs(k^1,v);
       while(back.next(w,cost))if(dist[k][w]+cost<d){stall=true;break;}
       if(stall)continue;
       auto a=t.arcs(k,v);
       while(a.next(w,cost)){
          U alt=d+cost;
          if(alt<best&&alt<dist[k][w])put(k,w,alt);
       }
    }
    for(int k=0;k<2;k++){for(auto v:touch[k])dist[k][v]=INF;touch[k].clear();q[k].clear();}
    return best;
 }
};
extern "C" Scratch* allocate(U n){return new Scratch(n);}
extern "C" void finish(Scratch*x){delete x;}
extern "C" void query(Scratch*x,const B*f,const U*p,int count,U*out){
 Tiny t(f);
 for(int j=0;j<count;j++)out[j]=x->query(t,p[2*j],p[2*j+1]);
}

// Reuse the original bidirectional Dijkstra and stall-on-demand, changing only
// the representation of arcs. A joint adjacency stores two direction flags.
#define Tiny SeparateTiny
#define Arcs SeparateArcs
#define Scratch SeparateScratch
#define encode separate_encode
#define allocate separate_allocate
#define finish separate_finish
#define query separate_query
#include "../shared_codes/compact.cpp"
#undef Tiny
#undef Arcs
#undef Scratch
#undef encode
#undef allocate
#undef finish
#undef query
#include <tuple>
constexpr U LIMIT=1u<<24;
struct Arcs{
 const B*pos,*end;
 U mask;
 inline bool next(U &v,U &d){
    while(pos!=end){
       U z=r32(pos);pos+=4;
       U s=0;d=0;
       for(;;){U b=*pos++;d|=(b&127)<<s;if(b<128)break;s+=7;}
       if(z&mask){v=z&(LIMIT-1);return true;}
    }
    return false;
 }
};
struct Tiny{
 const B*base;
 U n;
 Tiny(const B*p):base(p),n(r32(p)){}
 U rank(U v)const{return r24(base+4+3*v);}
 inline U start(U v)const{
    auto p=base+4+3*n+(v/G)*(4+2*G);
    auto q=p+4+2*(v%G);
    return r32(p)+q[0]+(U(q[1])<<8);
 }
 inline Arcs arcs(int k,U v)const{return {base+start(v),base+start(v+1),LIMIT<<k};}
};
extern "C" U encode(const U*in,B*out,U cap){
 U n=in[0];assert(n<LIMIT);
 w32(out,n);
 for(U i=0;i<n;i++)w24(out+4+3*i,in[3+i]);
 const U *adj[2],*head[2],*weight[2];
 auto orig=in+3+n;
 for(U k=0;k<2;k++){
    adj[k]=orig;head[k]=orig+n+1;weight[k]=head[k]+in[k+1];orig=weight[k]+in[k+1];
 }
 auto side=out+4+3*n;
 U bytes=4+3*n+(n/G+1)*(4+G*2),offset=0;
 assert(bytes<=cap);
 vector<tuple<U,U,U>> a;
 for(U i=0;i<=n;i++){
    auto p=side+(i/G)*(4+G*2);
    if(i%G==0){offset=bytes;w32(p,bytes);}
    U delta=bytes-offset;assert(delta<65536);memcpy(p+4+2*(i%G),&delta,2);
    if(i==n)break;
    a.clear();
    for(U k=0;k<2;k++)for(U j=adj[k][i];j<adj[k][i+1];j++){
       assert(head[k][j]>i&&head[k][j]<n&&weight[k][j]<INF);
       a.emplace_back(head[k][j],weight[k][j],LIMIT<<k);
    }
    sort(a.begin(),a.end());
    for(size_t j=0;j<a.size();j++){
       auto [v,d,bits]=a[j];
       if(j+1<a.size()&&get<0>(a[j+1])==v&&get<1>(a[j+1])==d&&get<2>(a[j+1])!=bits)
          bits|=get<2>(a[++j]);
       assert(bytes+8<=cap);w32(out+bytes,v|bits);bytes+=4;
       while(d>=128){out[bytes++]=(d&127)|128;d>>=7;}
       out[bytes++]=d;
    }
 }
 Tiny t(out);vector<pair<U,U>> expected,got;
 for(U i=0;i<n;i++){
    assert(t.rank(i)==in[3+i]);
    for(U k=0;k<2;k++){
       auto view=t.arcs(k,i);U v,d;
       expected.clear();got.clear();
       for(U j=adj[k][i];j<adj[k][i+1];j++)expected.emplace_back(head[k][j],weight[k][j]);
       sort(expected.begin(),expected.end());
       while(view.next(v,d))got.emplace_back(v,d);
       assert(view.pos==view.end&&got==expected);
    }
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

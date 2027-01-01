#include <routingkit/contraction_hierarchy.h>
#include <algorithm>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cassert>
#include <cstring>
using namespace std;
using U=uint32_t;
struct Item{U h,d;bool operator==(const Item&)const=default;};
static_assert(sizeof(Item)==8);
constexpr U tag=0x4c424832;
#ifndef BUILD
extern "C" void intersect(const U*file,const U*p,int count,U*out){
 U n=file[1],sides=file[2];
 auto a=file+4,b=a+(sides-1)*(n+1);
 const Item*list=reinterpret_cast<const Item*>(a+sides*(n+1));
 for(int j=0;j<count;j++){
    U s=p[2*j],t=p[2*j+1],x=a[s],y=b[t],last=a[s+1],end=b[t+1],ans=~0u;
    while(x<last&&y<end){
       Item u=list[x],v=list[y];
       if(u.h==v.h)ans=min(ans,u.d+v.d);
       x+=(u.h>=v.h);y+=(v.h>=u.h);
    }
    out[j]=ans;
 }
}
#else
int main(int argc,char**argv){
 assert(argc==3);
 auto start=chrono::steady_clock::now();
 auto ch=RoutingKit::ContractionHierarchy::load_file(argv[1]);
 U n=ch.rank.size(),inf=~0u;
 vector<vector<Item>> labels[2];
 for(auto &p:labels)p.resize(n);
 vector<U>d(n,inf),touched;vector<Item> buf;
 uint64_t sizes[2]={0,0};U longest=0;
 bool same=true;
 for(U v=n;v-->0;){
    for(int k=0;k<2;k++){
       auto &arcs=k?ch.backward:ch.forward;
       for(U j=arcs.first_out[v];j<arcs.first_out[v+1];j++){
          U u=arcs.head[j];assert(u>v);
          for(Item e:labels[k][u]){
             if(d[e.h]==inf)touched.push_back(e.h);
             assert(uint64_t(e.d)+arcs.weight[j]<inf/2);
             d[e.h]=min(d[e.h],e.d+arcs.weight[j]);
          }
       }
       sort(touched.rbegin(),touched.rend());
       buf.clear();
       for(U h:touched){
          for(Item w:labels[1-k][h]){
             if(w.h!=h && d[w.h]!=inf && d[w.h]+w.d<=d[h]){d[h]=inf;break;}
          }
          if(d[h]!=inf)buf.push_back({h,d[h]});
       }
       buf.push_back({v,0});
       labels[k][v].assign(buf.begin(),buf.end());
       for(U h:touched)d[h]=inf;
       touched.clear();sizes[k]+=buf.size();longest=max(longest,U(buf.size()));
    }
    if(same&&labels[0][v]!=labels[1][v])same=false;
 }
 U sides=same?1:2;
 uint64_t total=sizes[0]+(same?0:sizes[1]);assert(total<inf);
 U head[]={tag,n,sides,U(total)};vector<U>off;U count=0;
 for(U k=0;k<sides;k++){
    off.push_back(count);
    for(U v:ch.rank)off.push_back(count+=labels[k][v].size());
 }
 assert(total==count);
 FILE*f=fopen(argv[2],"wbx");assert(f);
 assert(fwrite(head,4,4,f)==4);assert(fwrite(off.data(),4,off.size(),f)==off.size());
 for(U k=0;k<sides;k++)for(U v:ch.rank){
    auto &p=labels[k][v];assert(fwrite(p.data(),8,p.size(),f)==p.size());
 }
 assert(fclose(f)==0);
 printf("vertices %u sides %u entries %u longest %u bytes %llu build_seconds %.5f\n",n,sides,count,longest,(unsigned long long)(16+4*off.size()+8*total),chrono::duration<double>(chrono::steady_clock::now()-start).count());
}
#endif

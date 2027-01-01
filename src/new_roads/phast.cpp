#include <routingkit/contraction_hierarchy.h>
#include <algorithm>
#include <vector>
#include <cassert>
#include <cstdio>
#include <cstdint>
using namespace std;
using namespace RoutingKit;
using U=uint32_t;
extern "C" ContractionHierarchy* init(const char* path){
 return new ContractionHierarchy(ContractionHierarchy::load_file(path));
}
extern "C" void release(ContractionHierarchy*c){delete c;}
extern "C" void distances(ContractionHierarchy*c,U s,U*out){
 U n=c->rank.size(),inf=1u<<30;
 for(int k=0;k<2;k++){
    auto &up=k?c->backward:c->forward;
    auto &down=k?c->forward:c->backward;
    vector<U> d(n,inf);d[c->rank[s]]=0;
    for(U v=c->rank[s];v<n;v++)if(d[v]!=inf)
       for(U e=up.first_out[v];e<up.first_out[v+1];e++){
           U &x=d[up.head[e]];x=min(x,d[v]+up.weight[e]);
       }
    for(U v=n;v-->0;){
       U x=d[v];
       for(U e=down.first_out[v];e<down.first_out[v+1];e++)x=min(x,d[down.head[e]]+down.weight[e]);
       d[v]=x;assert(x<inf);
    }
    for(U i=0;i<n;i++)*out++=d[c->rank[i]];
 }
}
extern "C" void cover(ContractionHierarchy*c,U*ids,U len,U*p){
 U n=c->rank.size();ContractionHierarchyQuery q(*c);
 vector<char> used(n);for(int i=0;i<32;i++)used[ids[i]]=1;
 vector<vector<U>> rev(n),paths;vector<int> count(n);
 for(U i=0;i<len;i++){
    auto nodes=q.reset().add_source(p[2*i]).add_target(p[2*i+1]).run().get_node_path();
    if(nodes.size()<3)continue;
    nodes.pop_back();nodes.erase(nodes.begin());
    if(any_of(nodes.begin(),nodes.end(),[&](U v){return used[v];}))continue;
    for(auto v:nodes){rev[v].push_back(paths.size());count[v]++;}
    paths.push_back(move(nodes));
 }
 vector<char> active(paths.size(),1);
 for(int j=32;j<224;j++){
    U v=max_element(count.begin(),count.end())-count.begin();if(!count[v]){
       fprintf(stderr,"restart coverage after %d extra landmarks\n",j-32);
       fill(active.begin(),active.end(),1);
       for(U x=0;x<n;x++)count[x]=used[x]?0:rev[x].size();
       v=max_element(count.begin(),count.end())-count.begin();
    }
    assert(count[v]>0);used[v]=1;
    ids[j]=v;
    for(auto i:rev[v]){
       if(!active[i])continue;
       for(auto x:paths[i])if(!used[x]||x==v)count[x]--;
       active[i]=0;
    }
 }
}
extern "C" ContractionHierarchyQuery* query_init(ContractionHierarchy*ch){return new ContractionHierarchyQuery(*ch);}
extern "C" void query_free(ContractionHierarchyQuery*q){delete q;}
extern "C" void pointquery(ContractionHierarchyQuery*q,const U*p,int n,U*d){
 for(int i=0;i<n;i++)d[i]=q->reset().add_source(p[i*2]).add_target(p[i*2+1]).run().get_distance();
}

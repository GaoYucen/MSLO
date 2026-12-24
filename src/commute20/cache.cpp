#include "../byte_fit/merged_ch.cpp"
// One truncated, upward, stalled CH search per distinct origin/destination.
// Store only non-stalled hubs. No offline labels are used.
struct Batch:Scratch{
 using Scratch::Scratch;
 struct Span{U start,end;};
 vector<Span> slots[2];
 vector<Entry> labels;
 void make(Tiny t,U k,U vertex,U T){
    auto &view=slots[k][vertex];
    if(view.end)return;
    auto &p=q[0];auto &d=dist[0];view.start=labels.size();
    put(0,t.rank(vertex),0);
    while(!p.empty()){
       pop_heap(p.begin(),p.end(),greater<Entry>());
       auto [x,v]=p.back();p.pop_back();
       if(d[v]!=x)continue;
       U w,cost;bool stall=false;
       auto back=t.arcs(k^1,v);
       while(back.next(w,cost))if(d[w]+cost<x){stall=true;break;}
       if(stall)continue;
       labels.emplace_back(v,x);
       auto a=t.arcs(k,v);
       while(a.next(w,cost)){
          U alt=x+cost;
          if(alt<T&&alt<d[w])put(0,w,alt);
       }
    }
    for(auto v:touch[0])d[v]=INF;
    touch[0].clear();view.end=labels.size();
    sort(labels.begin()+view.start,labels.end(),greater<Entry>());
 }
 bool ge(U a,U b,U T){
    auto x=slots[0][a],y=slots[1][b];
    while(x.start<x.end && y.start<y.end){
       auto u=labels[x.start],v=labels[y.start];
       if(u.first==v.first && u.second+v.second<T)return false;
       x.start+=u.first>=v.first;y.start+=v.first>=u.first;
    }
    return true;
 }
};
extern "C" uint64_t cached20(const B*file,const U*p,int count,U T,B*out,uint64_t*stats){
 Tiny t(file);Batch s(t.n);
 for(auto &v:s.slots)v.resize(t.n);
 for(int j=0;j<count;j++){
    s.make(t,0,p[2*j],T);s.make(t,1,p[2*j+1],T);
    out[j]=s.ge(p[2*j],p[2*j+1],T);
 }
 stats[0]=s.labels.size();stats[1]=s.labels.capacity();
 uint64_t bytes=s.labels.capacity()*sizeof(Batch::Entry);
 for(int k=0;k<2;k++)bytes+=s.slots[k].capacity()*sizeof(Batch::Span)+s.dist[k].capacity()*sizeof(U)+s.q[k].capacity()*sizeof(Batch::Entry)+s.touch[k].capacity()*sizeof(U);
 return bytes;
}
extern "C" uint64_t cached_dist20(const B*file,const U*p,int count,U*out,uint64_t*stats){
 Tiny t(file); Batch s(t.n);
 for(auto &v:s.slots)v.resize(t.n);
 for(int j=0;j<count;j++){
    U a=p[2*j],b=p[2*j+1],best=INF;
    s.make(t,0,a,INF);s.make(t,1,b,INF);
    auto x=s.slots[0][a],y=s.slots[1][b];
    while(x.start<x.end&&y.start<y.end){
       auto u=s.labels[x.start],v=s.labels[y.start];
       if(u.first==v.first)best=min(best,u.second+v.second);
       x.start+=u.first>=v.first;y.start+=v.first>=u.first;
    }
    out[j]=best;
 }
 stats[0]=s.labels.size();stats[1]=s.labels.capacity();
 uint64_t bytes=s.labels.capacity()*sizeof(Batch::Entry);
 for(int k=0;k<2;k++)bytes+=s.slots[k].capacity()*sizeof(Batch::Span)+s.dist[k].capacity()*sizeof(U)+s.q[k].capacity()*sizeof(Batch::Entry)+s.touch[k].capacity()*sizeof(U);
 return bytes;
}

#include "layout.inc"
#include <queue>
struct Fact{int id,hi,actual;};
extern "C" void info17(const B*f,const U*od,int count,Fact*table){
 int k=word(f+8),n=word(f);
 for(int q=0;q<count;q++){
    Prefix s(f,n,k,od[2*q]),t(f,n,k,od[2*q+1]);
    for(int j=0;j<k;j++){
       auto a=s.get(j),b=t.get(j+k);
       table[2*q*k+j]={8*j+a.id,a.hi,-1};
       table[(2*q+1)*k+j]={8*j+b.id,b.hi,-1};
    }
 }
}
struct Event {int q;double weight;};
using Candidate=pair<double,int>;
extern "C" int choose17(const Fact*table,int k,int count,const int*dist,const int*d,const int*limits,const double*y,int mode,int cap,int*out,double*trace){
 vector<vector<Event>> by(768*768);
 for(int q=0;q<count;q++){
    const Fact*a=table+2*k*q,*b=a+k;
    int u=limits[2*q+1];
    for(int i=0;i<k;i++){
       auto left=a[i];int start=768*left.id;
       for(int j=0;j<k;j++){
          auto right=b[j];if(left.id==right.id)continue;
          int e=start+right.id,cost=dist[e];
          int route=left.hi+cost+right.hi;
          if(mode<2&&route>=u)continue;
          double gain=0;
          if(mode==0)gain=(y[q]-route)/d[q];
          if(mode==1)gain=double(u-route)/d[q];
          if(mode>=2){
             int exact=left.actual+cost+right.actual;
             assert(cost>=0&&exact>=d[q]&&exact<=route);
             gain=exact==d[q]&&(mode==2||route<u);
          }
          if(gain>0)by[e].push_back({q,gain});
       }
    }
 }
 priority_queue<Candidate> queue;vector<double> best(count);
 for(int e=0;e<int(by.size());e++)if(!by[e].empty()){
    double sum=0;for(auto z:by[e])sum+=z.weight;
    queue.emplace(sum,-e);
 }
 int m=0;
 while(m<cap&&!queue.empty()){
    int e=-queue.top().second;queue.pop();double value=0;
    for(auto z:by[e])value+=max(0.,z.weight-best[z.q]);
    if(value<=0)continue;
    if(!queue.empty()&&Candidate(value,-e)<queue.top()){queue.emplace(value,-e);continue;}
    for(auto z:by[e])best[z.q]=max(best[z.q],z.weight);
    out[m]=e;trace[m++]=value;
 }
 return m;
}

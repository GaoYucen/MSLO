#include "../new_roads/phast.cpp"
#include <queue>
extern "C" void diverse(ContractionHierarchy*c,U*ids,int m,U len,U*p){
 U n=c->rank.size();ContractionHierarchyQuery q(*c);
 vector<unsigned char> used(n);for(int i=0;i<32;i++)used[ids[i]]=1;
 vector<vector<U>> rev(n),paths;vector<int> count(n);
 for(U i=0;i<len;i++){
    auto route=q.reset().add_source(p[2*i]).add_target(p[2*i+1]).run().get_node_path();
    if(route.size()<3)continue;
    route.pop_back();route.erase(route.begin());
    if(any_of(route.begin(),route.end(),[&](U v){return used[v];}))continue;
    for(auto v:route){rev[v].push_back(paths.size());count[v]++;}
    paths.push_back(std::move(route));
 }
 vector<char> live(paths.size(),1);int remaining=paths.size();
 priority_queue<pair<int,int>> heap;
 for(U i=0;i<n;i++)if(count[i])heap.push({count[i],-int(i)});
 for(int j=32;j<m;j++){
    while(heap.size()&&heap.top().first!=count[-heap.top().second]){
       int v=-heap.top().second;heap.pop();if(count[v])heap.push({count[v],-v});
    }
    if(heap.empty()){
       fprintf(stderr,"coverage restart after %d sources\n",j);
       fill(live.begin(),live.end(),1);remaining=paths.size();
       for(U x=0;x<n;x++)if(!used[x]&&rev[x].size()){count[x]=rev[x].size();heap.push({count[x],-int(x)});}
    }
    assert(heap.size());int v=-heap.top().second;heap.pop();
    ids[j]=v;used[v]=1;
    for(auto pid:rev[v])if(live[pid]){
       for(auto x:paths[pid])count[x]--;
       live[pid]=0;remaining--;
    }
    if((j+1)%64==0)fprintf(stderr,"%d sources, %d remaining\n",j+1,remaining);
 }
}
constexpr int S=128;
struct Code{int low,span,mean;unsigned char data[S];};
extern "C" void encode(const U*d,const U*order,int n,int h,Code*out){
 for(int r=0;r<2;r++)for(int i=0;i<n;i+=S,out++){
    int a[S],len=min(S,n-i);long long sum=0;
    for(int j=0;j<len;j++)sum+=(a[j]=d[(1-r)*n+order[i+j]]);
    int lo=*min_element(a,a+len),span=*max_element(a,a+len)-lo+1;
    out->low=lo;out->span=span;out->mean=sum/len/h;
    assert(out->mean<8192);
    for(int j=0;j<len;j++)out->data[j]=64LL*(a[j]-lo)/span;
 }
}

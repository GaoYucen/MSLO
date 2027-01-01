// Exact residual DP for multiple-choice allocation with nonconcave integral revenues.
// Price is the first unfilled segment of the blockwise upper hull.
struct Cert14{
 I64 price=0,den=1,dual=0,initial=0,final=0;
 int active=0,width=0,choices=0;
};
static vector<int> exact14(const vector<vector<I64>>&f,int B,Cert14&c){
 const int n=f.size();vector<Edge> edges;
 for(int i=0;i<n;i++){
    auto&v=f[i];assert(v[0]==0);
    vector<int> h{0};
    for(int t=1;t<int(v.size());t++){
       if(v[t]<=v[h.back()])continue;
       while(h.size()>1){
          int b=h.back(),a=h[h.size()-2];
          if((v[b]-v[a])*(t-b)>(v[t]-v[b])*(b-a))break;
          h.pop_back();
       }
       h.push_back(t);
    }
    for(int j=1;j<int(h.size());j++){
       int a=h[j-1],b=h[j];edges.push_back({i,a,b,v[b]-v[a]});
    }
 }
 vector<int> incumbent(n);int left=B;sort(edges.begin(),edges.end(),before);
 for(auto e:edges){
    int i=e.block,d=e.stop-e.start;assert(incumbent[i]==e.start);
    if(d>left){c.price=e.gain;c.den=d;incumbent[i]=best(f[i],left+e.start);break;}
    incumbent[i]=e.stop;left-=d;
 }
 vector<I64> value(n);
 c.dual=c.price*B;
 for(int i=0;i<n;i++){
    c.initial+=f[i][incumbent[i]];
    for(int t=0;t<int(f[i].size());t++)if(f[i][t]>=0)
       value[i]=max(value[i],c.den*f[i][t]-c.price*t);
    c.dual+=value[i];
 }
 I64 slack=c.dual-c.den*c.initial;assert(slack>=0);
 c.final=c.initial;
 if(slack<c.den)return incumbent;
 // Each foregone net gain and the price of unused budget are nonnegative.
 vector<int> chosen(n),active,base(n);
 vector<vector<pair<int,I64>>> options(n);
 int fixed=0;
 for(int i=0;i<n;i++){
    auto&o=options[i];
    for(int t=0;t<int(f[i].size());t++)if(f[i][t]>=0){
       I64 regret=value[i]-c.den*f[i][t]+c.price*t;assert(regret>=0);
       if(regret<=slack)o.emplace_back(t,regret);
    }
    assert(!o.empty());base[i]=chosen[i]=o.front().first;fixed+=base[i];
    if(o.size()>1){active.push_back(i);c.width+=o.back().first-base[i];c.choices+=int(o.size());}
 }
 c.active=active.size();assert(fixed<=B);
 const int limit=min(B-fixed,c.width);
 vector<I64> dp{0};vector<vector<short>> trace;
 for(int i:active){
    auto&o=options[i];int nmax=min(limit,int(dp.size())-1+o.back().first-base[i]);
    vector<I64> next(nmax+1,slack+1);vector<short> take(nmax+1,-1);
    for(int a=0;a<int(dp.size());a++)if(dp[a]<=slack)
       for(auto [t,r]:o){
          int x=a+t-base[i];if(x>nmax)break;
          if(dp[a]+r<next[x]){next[x]=dp[a]+r;take[x]=t;}
       }
    trace.push_back(std::move(take));dp.swap(next);
 }
 int idx=-1;I64 least=slack+1;
 for(int i=0;i<int(dp.size());i++){
    I64 loss=dp[i]+c.price*(B-fixed-i);
    if(loss<least){idx=i;least=loss;}
 }
 assert(idx>=0&&least<=slack);
 for(int k=int(active.size())-1;k>=0;k--){
    int i=active[k];chosen[i]=trace[k][idx];assert(chosen[i]>=base[i]);idx-=chosen[i]-base[i];
 }
 assert(!idx&&accumulate(chosen.begin(),chosen.end(),0)<=B);
 c.final=0;for(int i=0;i<n;i++)c.final+=f[i][chosen[i]];
 assert(c.den*c.final+least==c.dual&&c.final>=c.initial);
 return c.initial==c.final?incumbent:chosen;
}

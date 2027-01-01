#include "profile.cpp"
constexpr int H=8192;
static inline double step_loss(State s,int h,int d,const float*p,int mode){
 if(mode==3)return 95LL*s.u>105LL*max(1,s.l);
 return loss(s,h,d,p,mode);
}
// For column j store the dictionary support of the other columns only.
struct Rest{
 array<uint64_t,20> mask{};
 int width=0,len=0,old=0;
 Winner w;
 bool missing(int id)const{return !(mask[id/64]&(1ULL<<(id%64)));}
 void insert(int id){if(missing(id)){width++;mask[id/64]|=1ULL<<(id%64);}}
 int bytes(int a,int b)const{
    return payload(len,width+missing(a)+(b!=a&&missing(b)));
 }
 void charge(Keys y,int*at)const{
    int a=w.cost[0]-y.cost[0],b=w.cost[1]-y.cost[1];
    assert(a<H&&b<H);
    int both=bytes(y.id[0],y.id[1]);
    if(a==b){if(a>-H)at[a]+=both-old;return;}
    if(a>b){
       int mid=bytes(y.id[0],w.id[1]);
       if(a>-H)at[a]+=mid-old;
       if(b>-H)at[b]+=both-mid;
    }else{
       int mid=bytes(w.id[0],y.id[1]);
       if(b>-H)at[b]+=mid-old;
       if(a>-H)at[a]+=both-mid;
    }
 }
};
static int prepare_rest(vector<Rest>&v,const Keys*keys,int nodes,int k,int j,const int*g,const int*b){
 int G=(nodes+127)/128;
 int bytes=18448+3*nodes+4*(G+1)+G*(1+16*k);
 v.assign(G,Rest());
 for(int a=0;a<k;a++)for(int t=0;t<G;t++){
    auto w=choose(keys,G,t,g+8*a,b+8*a);
    if(j==a)v[t].w=w;
    else{v[t].insert(w.id[0]);v[t].insert(w.id[1]);}
 }
 for(int t=0;t<G;t++){
    auto &z=v[t];z.len=min(128,nodes-128*t);
    z.old=z.bytes(z.w.id[0],z.w.id[1]);bytes+=z.old;
 }
 return bytes;
}
extern "C" void byte_epoch(int n,int m,int h,int mode,const OD*x,const int*d,const float*p,int*g,int*b,double*gains,int begin,int end,const Keys*keys,int nodes,int cap,int*trace){
 int k=end,G=(nodes+127)/128;assert(k<=96&&m<=640&&mode>=1&&mode<=3);
 vector<Pair> base(n*k);
 auto setcol=[&](int j){
    for(int i=0;i<n;i++){
       Current v=pick(x,n,i,g+8*j,b+8*j);
       base[j*n+i]=bounds(v.o,v.id);
    }
 };
 for(int j=0;j<k;j++)setcol(j);
 vector<double> events(2*H+2);auto at=events.data()+H;
 vector<int> charges(2*H+2);auto price=charges.data()+H;
 struct Row{State rest;bool hot;double old;Current v;};
 vector<Row> row(n);vector<Rest> support;
 vector<int> lengths(k);sizes(keys,nodes,m,k,g,b,lengths.data());
 int bytes=lengths.back();assert(!cap||bytes<=cap);
 for(int j=begin;j<end;j++){
    int *bank=g+8*j,*bias=b+8*j;int r=find(bank,bank+8,-1)-bank;
    auto record=trace+6*j;record[0]=bytes;
    if(r==8){record[1]=bytes;continue;}
    for(int i=0;i<n;i++)row[i].rest=State();
    for(int z=0;z<k;z++)if(z!=j)for(int i=0;i<n;i++)row[i].rest.add(base[z*n+i]);
    for(int i=0;i<n;i++){
       auto &a=row[i];a.v=pick(x,n,i,bank,bias);
       auto w=base[j*n+i];State v=a.rest;v.add(w);
       a.old=step_loss(v,h,d[i],p,mode);
       a.hot=w.u<a.rest.uu||(mode!=2&&w.l>a.rest.ll);
    }
    if(cap){int actual=prepare_rest(support,keys,nodes,k,j,g,b);assert(actual==bytes);}
    double best=0;int source=-1,offset=0,change=0;
    for(int c=8;c<m;c++){
       if(find(bank,bank+r,c)!=bank+r)continue;
       const OD*z=x+c*n;
       fill(events.begin(),events.end(),0.);
       for(int i=0;i<n;i++){
          const auto &a=row[i];const auto&w=z[i].x;
          if(!a.hot&&w[0].hi+w[1].hi>=a.rest.uu&&(mode==2||max(w[0].lo-w[2].hi,w[1].lo-w[3].hi)<=a.rest.ll))continue;
          int pts[4],delta[4];
          for(int l=0;l<4;l++)pts[l]=delta[l]=a.v.o.x[l].score-w[l].score;
          auto value=[&](int t){
             State v=a.rest;OD temp;int id[4];
             for(int l=0;l<4;l++){
                bool win=delta[l]>t;
                id[l]=win?r:a.v.id[l];temp.x[l]=win?w[l]:a.v.o.x[l];
             }
             v.add(bounds(temp,id));return step_loss(v,h,d[i],p,mode);
          };
          int cnt=mode==2?2:4;
          for(int l=1;l<cnt;l++){
             int u=l,v=pts[l];while(u&&pts[u-1]<v){pts[u]=pts[u-1];u--;}pts[u]=v;
          }
          double prev=a.old;
          for(int l=0;l<cnt;l++){
             int t=pts[l];if(t<=-H)break;
             if(l&&t==pts[l-1])continue;
             assert(t<=H);
             double now=value(t-1);at[t]+=now-prev;prev=now;
          }
       }
       double running=0,opt=best;int optB=0;
       for(int t=H-1;t>=-H;t--){
          running+=at[t+1];if(running<opt-1e-11){opt=running;optB=t;}
       }
       if(opt>=best-1e-11)continue;
       if(!cap){best=opt;source=c;offset=optB;continue;}
       record[2]++;
       fill(charges.begin(),charges.end(),0);
       for(int t=0;t<G;t++)support[t].charge(keys[c*G+t],price);
       int diff=0;running=0;
       for(int t=H-1;t>=-H;t--){
          running+=at[t+1];diff+=price[t+1];
          if(t==optB&&bytes+diff>cap)record[3]++;
#ifdef FIRST_OVER
          if(bytes+diff>cap)break;
#endif
#ifdef BEST_ONLY
          if(t!=optB)continue;
#endif
          if(bytes+diff<=cap&&running<best-1e-11){best=running;source=c;offset=t;change=diff;}
       }
    }
    if(source>=0){bank[r]=source;bias[r]=offset;setcol(j);}
    double diff=0;
    for(int i=0;i<n;i++){
       auto v=row[i].rest;v.add(base[j*n+i]);diff+=step_loss(v,h,d[i],p,mode)-row[i].old;
    }
    assert(abs(diff-best)<1e-7);
    gains[j]=-diff/n;
    if(cap){bytes+=change;assert(bytes<=cap);}
    record[1]=cap?bytes:-1;record[4]=source;record[5]=offset;
 }
 if(cap){sizes(keys,nodes,m,k,g,b,lengths.data());assert(bytes==lengths.back());}
}

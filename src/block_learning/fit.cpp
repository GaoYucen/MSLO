#include "../new_roads/block.cpp"
struct Code{int low,span,mean;B data[S];};
struct Item4{int lo,hi,score;};
struct OD{Item4 x[4];};
#ifdef FIXED_BLOCK_COLUMNS
constexpr int M=FIXED_BLOCK_COLUMNS;
#else
constexpr int M=76;
#endif
inline Pair bounds(const OD&v,const int*id){
 auto a=v.x[0],b=v.x[1],c=v.x[2],d=v.x[3];
 return {max({0,id[0]==id[2]?a.lo-c.hi:0,id[1]==id[3]?b.lo-d.hi:0}),id[0]==id[1]?a.hi+b.hi:F};
}
inline double loss(State s,int h,int t,const float*p,int mode){
 if(mode==2)return double(s.u-t)/t;
 int l=max(1,s.l),u=s.u,w=bw((u-l)/h),level=bw(u/h);
 auto bin=[&](int z){return clamp((bw(z/h)-w+4)/2,0,3);};
 int key=16*(level*16+clamp(level-w,0,15))+4*bin(s.l-s.ll)+bin(s.uu-s.u);
 return abs(l+double(min(u-l,l))*p[key]-t)/t;
}
extern "C" void gather(const Code*pool,int groups,const int*ids,int m,const U*od,int n,OD*x){
 for(int j=0;j<m;j++){
    const Code*c=pool+ids[j]*2*groups;
    for(int i=0;i<n;i++,x++){
       for(int r=0;r<4;r++){
          int pos=od[2*i+(r==1||r==2)];
          auto &a=c[groups*(r%2)+pos/S];int q=a.data[pos%S];
          L lo=L(q)*a.span+63;
          x->x[r]={a.low+int(lo>>6),a.low+int((lo+a.span)>>6)-1,a.mean};
       }
    }
 }
}
extern "C" void table(U*f,const Code*pool,const int*ids,const int*g,const int*b){
 int n=f[0],k=cols(n,f[2]),groups=(n+S-1)/S;
 assert(k==M&&f[2]==6&&f[3]==3);
 B*body=(B*)(f+4612+n);
 for(int i=0;i<groups;i++,body+=stride(k,6)){
    int len=min(S,n-i*S);
    U*meta=(U*)body;B*data=body+16*k;
    for(int a=0;a<2*k;a++){
       int off=8*(a%k),win=-1,cost=F;
       const Code*choice=nullptr;
       for(int j=0;j<8&&g[off+j]>=0;j++){
          auto &z=pool[(2*ids[g[off+j]]+a/k)*groups+i];
          if(z.mean+b[off+j]<cost){cost=z.mean+b[off+j];win=j;choice=&z;}
       }
       assert(choice);meta[2*a]=choice->low;meta[2*a+1]=choice->span|(U(win+1)<<28);
       for(int u=0;u<len;u++){
          int pos=(u*2*k+a)*6,r=pos%8,z=choice->data[u];
          data[pos/8]|=z<<r;
          if(r>2)data[pos/8+1]|=z>>(8-r);
       }
    }
 }
}
struct Current{OD o;int id[4];};
inline Current pick(const OD*x,int n,int i,const int*g,const int*b){
 Current v={x[g[0]*n+i],{}};
 for(int j=1;j<8&&g[j]>=0;j++){
    auto &z=x[g[j]*n+i];
    for(int l=0;l<4;l++)if(z.x[l].score+b[j]<v.o.x[l].score){
       v.o.x[l]=z.x[l];v.o.x[l].score+=b[j];v.id[l]=j;
    }
 }
 return v;
}
extern "C" void restrict_epoch(int n,int m,int h,int mode,const OD*x,const int*d,const float*p,int*g,int*b,double*gains,int begin,int end,const int*allowed){
 vector<Pair> base(n*M);
 auto setcol=[&](int j){
    for(int i=0;i<n;i++){
       Current v=pick(x,n,i,g+8*j,b+8*j);
       base[j*n+i]=bounds(v.o,v.id);
    }
 };
 for(int j=0;j<M;j++)setcol(j);
 constexpr int H=8192;
 vector<double> events(2*H+2);auto at=events.data()+H;
 struct Row{State rest;bool hot;double old;Current v;};
 vector<Row> row(n);
 for(int j=begin;j<end;j++){
    int*bank=g+8*j,*bias=b+8*j;int r=find(bank,bank+8,-1)-bank;
    if(r==8)continue;
    for(int i=0;i<n;i++)row[i].rest=State();
    for(int z=0;z<M;z++)if(z!=j)for(int i=0;i<n;i++)row[i].rest.add(base[z*n+i]);
    for(int i=0;i<n;i++){
       auto &a=row[i];a.v=pick(x,n,i,bank,bias);
       auto w=base[j*n+i];State v=a.rest;v.add(w);
       a.old=loss(v,h,d[i],p,mode);
       a.hot=w.u<a.rest.uu||(mode!=2&&w.l>a.rest.ll);
    }
    double best=0;int source=-1,offset=0;
    for(int c=8;c<m;c++){
       if(allowed&&allowed[j]!=c)continue;
       if(find(bank,bank+r,c)!=bank+r)continue;
       const OD*z=x+c*n;
       double running=0;
       if(mode)fill(events.begin(),events.end(),0.);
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
             v.add(bounds(temp,id));return loss(v,h,d[i],p,mode);
          };
          if(!mode){running+=value(0)-a.old;continue;}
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
       if(!mode){
          if(running<best-1e-11){source=c;offset=0;best=running;}
       }else for(int t=H-1;t>=-H;t--){
          running+=at[t+1];
          if(running<best-1e-11){best=running;source=c;offset=t;}
       }
    }
    if(source>=0){bank[r]=source;bias[r]=offset;setcol(j);}
    double diff=0;
    for(int i=0;i<n;i++){
       auto v=row[i].rest;v.add(base[j*n+i]);diff+=loss(v,h,d[i],p,mode)-row[i].old;
    }
    assert(abs(diff-best)<1e-7);
    gains[j]=-diff/n;
 }
}
extern "C" void epoch(int n,int m,int h,int mode,const OD*x,const int*d,const float*p,int*g,int*b,double*gains,int begin,int end){
 restrict_epoch(n,m,h,mode,x,d,p,g,b,gains,begin,end,nullptr);
}

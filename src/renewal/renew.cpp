#include "../byte_fit/price.cpp"
// Remove at most one member, then optimize a new candidate relative to survivors.
// A temporarily oversized survivor table is permitted, but never committed.
extern "C" void renew(int n,int m,int h,const OD*x,const int*d,const float*p,
 int*g,int*b,int begin,int k,const Keys*keys,int nodes,int cap,int limit,int*cursor,int*tr,double*gains){
 assert(limit>=1&&limit<=8&&k<=96&&m<=640&&begin>=2);
 int G=(nodes+127)/128;
 vector<Pair> cols(n*k);
 auto refresh=[&](int j){
    for(int i=0;i<n;i++){auto a=pick(x,n,i,g+8*j,b+8*j);cols[j*n+i]=bounds(a.o,a.id);}
 };
 for(int j=0;j<k;j++)refresh(j);
 vector<State> other(n);
 vector<Rest> support;
 vector<Current> old(n);
 vector<int> hot(n),lengths(k),charge(2*H+2);
 vector<double> init(n),ev(2*H+2);
 auto changes=ev.data()+H;auto prices=charge.data()+H;
 sizes(keys,nodes,m,k,g,b,lengths.data());int size=lengths.back();assert(size<=cap);
 for(int j=begin;j<k;j++){
    auto group=g+8*j,offset=b+8*j,out=tr+10*j;
    int len=find(group,group+8,-1)-group;
    assert(len>=1&&len<=limit&&offset[0]==0);
    int drop=len==limit?cursor[j]%len:-1;
    int members[8],bias[8],r=0;
    fill(members,members+8,-1);fill(bias,bias+8,0);
    for(int u=0;u<len;u++)if(u!=drop){members[r]=group[u];bias[r++]=offset[u];}
    int shift=bias[0];for(int u=0;u<r;u++)bias[u]-=shift;
    int actual=prepare_rest(support,keys,nodes,k,j,g,b);
    assert(actual==size);
    int temp=size;
    if(r)for(int t=0;t<G;t++){
       auto &s=support[t];s.w=choose(keys,G,t,members,bias);
       int bytes=s.bytes(s.w.id[0],s.w.id[1]);temp+=bytes-s.old;s.old=bytes;
    }
    fill(other.begin(),other.end(),State{});
    for(int z=0;z<k;z++)if(z!=j)for(int i=0;i<n;i++)other[i].add(cols[z*n+i]);
    double incumbent=0,baseline=0;
    for(int i=0;i<n;i++){
       auto o=other[i],v=o;v.add(cols[j*n+i]);incumbent+=loss(v,h,d[i],p,1);
       hot[i]=0;
       if(r){
          old[i]=pick(x,n,i,members,bias);auto a=bounds(old[i].o,old[i].id);
          hot[i]=a.u<o.uu||a.l>o.ll;o.add(a);
       }
       init[i]=loss(o,h,d[i],p,1);baseline+=init[i];
    }
    double best=incumbent;int src=-1,off=0,chosen=size,priced=0,tried=0;
    constexpr double tol=1e-11;
    if(r&&temp<=cap&&baseline<best-tol){best=baseline;src=-2;chosen=temp;}
    for(int c=8;c<m;c++){
       if(find(members,members+r,c)!=members+r)continue;
       auto z=x+c*n;tried++;
       if(!r){
          double value=baseline;
          for(int i=0;i<n;i++){
             auto v=other[i];auto w=z[i].x;
             int u=w[0].hi+w[1].hi,l=max({0,w[0].lo-w[2].hi,w[1].lo-w[3].hi});
             if(u>=v.uu&&l<=v.ll)continue;
             v.add({l,u});value+=loss(v,h,d[i],p,1)-init[i];
          }
          if(value>=best-tol)continue;
          int bytes=size;priced++;
          for(int t=0;t<G;t++){auto &s=support[t];auto q=keys[c*G+t];bytes+=s.bytes(q.id[0],q.id[1])-s.old;}
          if(bytes<=cap){src=c;best=value;chosen=bytes;}
          continue;
       }
       fill(ev.begin(),ev.end(),0.);
       for(int i=0;i<n;i++){
          const auto &o=other[i];const auto w=z[i].x;
          if(!hot[i]&&w[0].hi+w[1].hi>=o.uu&&max(w[0].lo-w[2].hi,w[1].lo-w[3].hi)<=o.ll)continue;
          auto &a=old[i];int ts[4],delta[4];
          for(int q=0;q<4;q++)ts[q]=delta[q]=a.o.x[q].score-w[q].score;
          sort(ts,ts+4,greater<int>());
          double prev=init[i];
          for(int q=0;q<4;q++){
             int t=ts[q];assert(t<H);if(t<=-H)break;
             if(q&&ts[q-1]==t)continue;
             int id[4];OD now;
             for(int l=0;l<4;l++){
                bool win=delta[l]>=t;id[l]=win?r:a.id[l];now.x[l]=win?w[l]:a.o.x[l];
             }
             auto v=o;v.add(bounds(now,id));double val=loss(v,h,d[i],p,1);
             changes[t]+=val-prev;prev=val;
          }
       }
       double val=baseline,opt=baseline;
       for(int t=H;t>-H;t--){val+=changes[t];opt=min(opt,val);}
       if(opt>=best-tol)continue;
       priced++;fill(charge.begin(),charge.end(),0);
       for(int t=0;t<G;t++)support[t].charge(keys[c*G+t],prices);
       val=baseline;int bytes=temp;
       for(int t=H;t>-H;t--){
          val+=changes[t];bytes+=prices[t];
          if(val<best-tol&&bytes<=cap){src=c;best=val;off=t-1;chosen=bytes;}
       }
    }
    if(src!=-1){
       if(src>=0){members[r]=src;bias[r]=off;}
       copy(members,members+8,group);copy(bias,bias+8,offset);
       cursor[j]=0;refresh(j);
    }else if(drop>=0)cursor[j]=(drop+1)%len;
    double check=0;
    for(int i=0;i<n;i++){auto v=other[i];v.add(cols[j*n+i]);check+=loss(v,h,d[i],p,1);}
    assert(abs(check-best)<1e-7&&chosen<=cap);
    gains[j]=(incumbent-check)/n;
    out[0]=size;out[1]=chosen;out[2]=drop;out[3]=src;out[4]=off;out[5]=r;out[6]=temp;
    out[7]=priced;out[8]=tried;out[9]=cursor[j];
    size=chosen;
 }
 sizes(keys,nodes,m,k,g,b,lengths.data());assert(lengths.back()==size);
}

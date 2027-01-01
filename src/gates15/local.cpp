#include "../deploy13/trie.cpp"
struct Raw15 {int low,span,mean;B data[128];};
static_assert(sizeof(Raw15)==140);
using Ask=void(*)(const B*,const U*,int,float*,int*,double*);
struct Item15 {int j,slot,margin;};
struct Block15 {
 int k,G,z,len,bits,bytes;
 const Raw15*pool;const int*g;
 vector<int> slots;
 const Raw15& source(int j,int r)const{
    int c=g[(j%k)*8+r];assert(0<=c&&c<640);
    return pool[(2*c+j/k)*G+z];
 }
 I64 measure(const B*src)const{
    I64 loss=0;
    for(int j=0;j<2*k;j++){
       L a;memcpy(&a,src+2+6*j,8);
       assert(int((a>>32)&7)==slots[j]);
       loss+=I64(source(j,slots[j]).span)*(64>>((a>>36)&7));
    }
    return loss;
 }
 vector<Item15> proposals(const int*bias)const{
    vector<Item15> result;
    for(int j=0;j<2*k;j++)if(j%k>=8){
       int h=8*(j%k),w=slots[j],cost=source(j,w).mean+bias[h+w];
       Item15 a{j,-1,F};
       for(int r=0;r<8&&g[h+r]>=0;r++)if(r!=w){
          int gap=source(j,r).mean+bias[h+r]-cost;assert(gap>=0);
          if(gap<a.margin)a={j,r,gap};
       }
       if(a.slot>=0)result.push_back(a);
    }
    sort(result.begin(),result.end(),[](Item15 a,Item15 b){return a.margin!=b.margin?a.margin<b.margin:a.j<b.j;});
    if(result.size()>8)result.resize(8);
    return result;
 }
 I64 write(B*dest,int&used){
    vector<I64> weights;
    vector<profile> rows;vector<int> which(2*k),inv(2*k);
    map<profile,int> dict;
    for(int j=0;j<2*k;j++){
       auto&code=source(j,slots[j]);profile row{};
       int mask15=code.data[0]>=32?63:0;inv[j]=mask15?1:0;
       for(int i=0;i<len;i++)row[i]=code.data[i]^mask15;
       auto [it,created]=dict.emplace(row,int(rows.size()));
       if(created){rows.push_back(row);weights.push_back(0);}
       which[j]=it->second;weights[it->second]+=code.span;
    }
    Trie trie15(rows,weights,len,bits);
    auto&f=trie15.nodes[0].dp;
    used=best(f,bits);vector<int> ds,pos;trie15.trace(used,ds,pos);
    memset(dest,0,bytes);memcpy(dest,&bits,2);
    for(int j=0;j<2*k;j++){
       auto&v=source(j,slots[j]);int r=which[j];
       int span=v.span-1,e=max(0,bw(span)-10);assert(e<=15&&v.low>=0&&v.low<int(1u<<26));
       L h=(v.low>>7)|(L((span>>(max(1,e)+1))&511)<<19)|(L(e)<<28)|
         (L(slots[j])<<32)|(L(inv[j])<<35)|(L(ds[r])<<36)|(L(pos[r])<<39);
       memcpy(dest+2+6*j,&h,6);
    }
    auto data=dest+2+12*k;
    for(int i=0;i<len;i++){
       int at=i*bits;
       for(auto [v,d]:trie15.runs){
          int val=(rows[v][i]>>(6-d))<<(at%8);
          data[at/8]|=val;data[at/8+1]|=val>>8;at+=d;
       }
       assert(at==i*bits+used&&used<=bits);
    }
    I64 loss=64*accumulate(weights.begin(),weights.end(),I64(0))-f[used];
    assert(measure(dest)==loss);return loss;
 }
};
static double cost15(Ask call,const B*table,const vector<U>&pairs,const vector<int>&d){
 if(d.empty())return 0;
 vector<double> y(d.size());
 call(table,pairs.data(),int(d.size()),nullptr,nullptr,y.data());double sum=0;
 for(int i=0;i<int(d.size());i++)sum+=abs(y[i]/d[i]-1.);
 return sum;
}
// Both policy arms are constructed from identical one-edit candidates.
extern "C" void local15(const B*base,const Raw15*pool,const int*g,const int*bias,const U*od,const int*d,int nq,Ask call,B*proxy,B*risk,double*trace){
 int n=word(base),k=word(base+8),G=(n+127)/128;
 vector<vector<int>> incident(G);
 for(int i=0;i<nq;i++){
    int a=block(base,od[2*i]),b=block(base,od[2*i+1]);
    incident[a].push_back(i);if(a!=b)incident[b].push_back(i);
 }
 for(int z=0;z<G;z++){
    int at=off(base,n,z),bits=word(base+at)&65535,bytes=off(base,n,z+1)-at;
    assert(bytes==2+12*k+16*bits);
    Block15 a{k,G,z,min(128,n-z*128),bits,bytes,pool,g,vector<int>(2*k)};
    auto getslot=[&](int j){return base[at+2+6*j+4]&7;};
    for(int j=0;j<2*k;j++)a.slots[j]=getslot(j);
    vector<U> pairs;vector<int> truth;
    for(int i:incident[z]){pairs.push_back(od[2*i]);pairs.push_back(od[2*i+1]);truth.push_back(d[i]);}
    vector<B> keep(base+at,base+at+bytes);
    auto candidates=a.proposals(bias);
    double pre=cost15(call,risk,pairs,truth),bestErr=pre;
    I64 prior=a.measure(base+at),minProxy=prior,chosenProxy=prior;
    int pi=-1,ri=-1,pu=bits,ru=bits;
    for(int i=0;i<int(candidates.size());i++){
       auto alt=candidates[i];a.slots[alt.j]=alt.slot;
       int used=0;I64 value=a.write(risk+at,used);
       double err=cost15(call,risk,pairs,truth);
       if(value<minProxy){minProxy=value;pi=i;pu=used;memcpy(proxy+at,risk+at,bytes);}
       if(err<bestErr-1.e-12){bestErr=err;ri=i;ru=used;chosenProxy=value;memcpy(keep.data(),risk+at,bytes);}
       a.slots[alt.j]=getslot(alt.j);
    }
    memcpy(risk+at,keep.data(),bytes);
    auto out=trace+z*16;out[0]=pairs.size()/2;out[1]=candidates.size();out[2]=bits;
    out[3]=prior;out[4]=minProxy;out[5]=chosenProxy;out[6]=pre;out[7]=bestErr;
    out[8]=pu;out[9]=ru;
    for(int h=0;h<2;h++){
       int i=h?ri:pi;Item15 e=i<0?Item15{-1,-1,-1}:candidates[i];
       out[10+3*h]=e.j;out[11+3*h]=e.slot;out[12+3*h]=e.margin;
    }
 }
}

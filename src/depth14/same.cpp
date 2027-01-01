#include "../deploy13/trie.cpp"
#include "exact.h"
// Fixed-width reuse: each selected node pays full depth, including selected ancestors.
struct Equal {
 using Curve=vector<I64>;
 struct Merge {
    Curve f;
    vector<vector<short>> part;
    void add(const Curve&v,int limit){
       auto&u=f;
       int n=min(limit+1,int(u.size()+v.size()-1));
       Curve out(n,NA);vector<short> a(n,-1);
       for(int i=0;i<int(u.size());i++)if(u[i]>=0)
          for(int j=0;j<int(v.size())&&i+j<n;j++)if(v[j]>=0&&out[i+j]<u[i]+v[j]){
             out[i+j]=u[i]+v[j];a[i+j]=j;
          }
       part.push_back(std::move(a));u.swap(out);
    }
 };
 struct State {
    vector<Merge> sub;
    vector<Curve> dp;
    vector<vector<char>> buy;
 };
 Trie&t;
 vector<State> data;
 Equal(Trie&tr):t(tr),data(t.nodes.size()){
    for(int i=int(data.size())-1;i>=0;i--)solve(i);
 }
 const Curve& curve()const{return data[0].dp[0];}
 void solve(int i){
    auto&x=data[i];auto&v=t.nodes[i];int d=v.depth;
    x.sub.resize(d+1);x.dp.resize(max(1,d));x.buy.resize(max(1,d));
    for(int h=0;h<=d;h++){
       auto&m=x.sub[h];
       m.f={d==6?v.weight*(64-(64>>h)):0};
       for(int j:v.children)m.add(data[j].dp[h],t.limit);
    }
    if(!d){x.dp[0]=x.sub[0].f;return;}
    for(int h=0;h<d;h++){
       auto&f=x.dp[h];f=x.sub[h].f;auto&b=x.sub[d].f;
       f.resize(max(int(f.size()),min(t.limit+1,d+int(b.size()))),NA);x.buy[h].resize(f.size(),0);
       for(int j=d;j<int(f.size())&&j-d<int(b.size());j++)
          if(b[j-d]>f[j]){f[j]=b[j-d];x.buy[h][j]=1;}
       // Discard plans dominated by an equally good, cheaper plan, including unused purchases.
       I64 top=NA;int end=0;
       for(int j=0;j<int(f.size());j++)if(f[j]<=top)f[j]=NA;else{top=f[j];end=j;}
       f.resize(end+1);
    }
 }
 void back(int i,int h,int cost){
    auto&v=t.nodes[i];auto&x=data[i];int d=v.depth;
    assert(x.dp[h].at(cost)>=0);
    if(d&&x.buy[h][cost]){
       t.ptr[i]=t.used;t.used+=d;t.runs.emplace_back(v.owner,d);
       cost-=d;h=d;
    }
    for(int j=int(v.children.size())-1;j>=0;j--){
       int take=x.sub[h].part[j].at(cost);assert(take>=0);
       back(v.children[j],h,take);cost-=take;
    }
    assert(!cost);
 }
 void trace(int cost,vector<int>&ds,vector<int>&pos){
    t.ptr.assign(t.nodes.size(),-1);t.runs.clear();t.used=0;
    back(0,0,cost);assert(t.used==cost);
    vector<bool> read(t.used,false);
    ds.assign(t.w,0);pos.assign(t.w,0);
    for(int r=0;r<t.w;r++)for(int b=6;b>0;b--){
       int p=t.ptr[t.path[r][b]];if(p<0)continue;
       ds[r]=b;pos[r]=p;assert(p+b<=cost);read[p]=true;break;
    }
    int off=0;
    for(auto [r,b]:t.runs){assert(read[off]);off+=b;}
 }
};
// mode 0: retain baseline block caps. mode 1: optimize over all blocks.
extern "C" int same14(const B*file,const B*prior,int cap,int mode,B*out,double*stats,int verify){
 int n=word(file),k=word(file+8),G=(n+127)/128,M=2*k;
 int head=18448+3*n+4*(G+1),base=head+G*(2+6*M)+8,budget=(cap-base)/16;
 assert(cap>=base&&k<=96&&word(prior+12)==magic&&word(prior+8)==k&&word(prior)==n);
 vector<vector<I64>> curves(G);vector<int> local(G);vector<I64> wt;
 I64 total=0,old=0,localgain=0,stored=0,logical=0,gain=0,changed=0;
 for(int z=0;z<G;z++){
    const B*src=file+off(file,n,z);const B*prev=prior+off(prior,n,z);
    auto a=parse13(src,M,min(128,n-z*128),wt);
    Equal scheme(a);curves[z]=scheme.curve();
    int bits=word(prev)&65535;local[z]=best(curves[z],bits);
    I64 prevgain=0;
    for(int j=0;j<M;j++){
       L m,h;memcpy(&m,src+1+8*j,8);memcpy(&h,prev+2+6*j,8);
       total+=64LL*mspan(m);prevgain+=(64LL-(64LL>>((h>>36)&7)))*mspan(m);
    }
    assert(prevgain<=curves[z][local[z]]);
    old+=prevgain;localgain+=curves[z][local[z]];changed+=prevgain<curves[z][local[z]];
 }
 Cert14 c;auto alloc=exact14(curves,budget,c);
 long double upper=(long double)c.dual/c.den;
 assert(mode==1&&c.final>=localgain);
 memcpy(out,file,head);store(out+12,magic);int tail=head;
 for(int z=0;z<G;z++){
    store(out+18448+3*n+4*z,tail);int len=min(128,n-z*128),bits=alloc[z];
    const B*src=file+off(file,n,z);auto a=parse13(src,M,len,wt);
    Equal scheme(a);vector<int> ds,pos;scheme.trace(bits,ds,pos);stored+=bits;
    I64 sum=0;
    for(int v=0;v<a.w;v++){logical+=ds[v];sum+=wt[v]*(64LL-(64LL>>ds[v]));}
    assert(sum==curves[z][bits]);gain+=sum;
    B*dest=out+tail;memcpy(dest,&bits,2);
    for(int j=0;j<M;j++){
       L m,h;memcpy(&m,src+1+8*j,8);int v=(m>>55)&255;
       memcpy(&h,prior+off(prior,n,z)+2+j*6,8);
       L record=(h&((1LL<<36)-1))|(L(ds[v])<<36)|(L(pos[v])<<39);
       memcpy(dest+2+6*j,&record,6);
    }
    B*data=dest+2+6*M;
    for(int i=0;i<len;i++){
       int at=i*bits;
       for(auto [v,d]:a.runs){
          int val=(a.codes[v][i]>>(6-d))<<(at%8);
          data[at/8]|=val;data[at/8+1]|=val>>8;at+=d;
       }
       assert(at==(i+1)*bits);
    }
    tail+=2+6*M+16*bits;
 }
 store(out+18448+3*n+4*G,tail);tail+=8;
 assert(tail==base+16*stored&&stored<=budget&&gain>=localgain&&gain==c.final&&c.den*gain<=c.dual);
 double result[]={double(total),double(old),double(localgain),double(gain),double(upper),double(stored),double(logical),double(changed),double(G),double(c.price),double(c.den),double(c.dual),double(c.initial),double(c.active),double(c.width),double(c.choices)};
 memcpy(stats,result,sizeof(result));
 if(verify)for(int i=0;i<n;i++){
    RowReader r(file,n,k,i);Prefix a(out,n,k,i);
    for(int j=0;j<M;j++){
       auto v=r.get(j),u=a.get(j);assert(u.lo<=v.lo&&v.hi<=u.hi&&u.id==v.id);
       int d=(a.head[6*j+4]>>4)&7;
       L meta;memcpy(&meta,a.head+6*j,8);int p=a.start+((meta>>39)&511);
       int val=(word(a.data+p/8)>>(p%8))&((1<<d)-1);
       assert((val^(-int((meta>>35)&1)&((1<<d)-1)))==(r.code(r.meta(j))>>(6-d)));
    }
 }
 return tail;
}

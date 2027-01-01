// A stored depth-d profile serves every one of its ancestors by changing the bit offset.
#include "../prefix/codec.cpp"
#include <map>
using I64=long long;
constexpr I64 NA=-(1LL<<60);
using profile=array<B,128>;
struct Trie {
 struct Node {
    int depth=0,owner=0;I64 weight=0;
    vector<int> children;
    vector<I64> dp;
    vector<vector<short>> choices;
 };
 int w,len,limit;
 vector<Node> nodes;
 vector<profile> codes;
 vector<array<int,7>> path;
 vector<int> ptr;
 vector<pair<int,int>> runs;
 int used=0;
 Trie(const vector<profile>&v,const vector<I64>&wt,int l,int maxbits=511):w(v.size()),len(l),limit(maxbits),codes(v),path(w){
    assert(w>0&&w<=192&&len>=1&&len<=128);
    nodes.resize(1);
    for(int b=1;b<=6;b++){
       map<profile,int> by;
       for(int r=0;r<w;r++){
          profile key{};
          for(int i=0;i<len;i++)key[i]=codes[r][i]>>(6-b);
          auto [it,created]=by.emplace(key,int(nodes.size()));
          int j=it->second;path[r][b]=j;
          if(created){
             nodes.emplace_back();nodes[j].owner=r;nodes[j].depth=b;
             nodes[path[r][b-1]].children.push_back(j);
          }
          nodes[j].weight+=wt[r];
       }
    }
    for(int j=int(nodes.size())-1;j>=0;j--)solve(j);
 }
 void solve(int j){
    Node&a=nodes[j];int d=a.depth;
    auto&f=a.dp;f={0};
    for(int h:a.children){
       auto&g=nodes[h].dp;
       int end=min(limit,int(f.size()+g.size()-2));
       vector<I64> next(end+1,NA);vector<short> take(end+1,-1);
       for(int i=0;i<int(f.size());i++)if(f[i]>=0)
         for(int t=0;t<int(g.size())&&t+i<=end;t++)if(g[t]>=0&&f[i]+g[t]>next[i+t]){
            next[i+t]=f[i]+g[t];take[i+t]=t;
         }
       f.swap(next);a.choices.push_back(std::move(take));
    }
    if(d&&d<=limit){
       if(int(f.size())<=d)f.resize(d+1,NA);
       f[d]=0;
       for(int t=d;t<int(f.size());t++)if(f[t]>=0)f[t]+=a.weight*(1LL<<(6-d));
    }
 }
 int recover(int j,int t){
    if(!t)return -1;
    auto&a=nodes[j];int d=a.depth;
    assert(a.dp.at(t)>=0&&t>=d);
    if(t==d){
       ptr[j]=used;runs.emplace_back(a.owner,d);used+=d;return ptr[j];
    }
    for(int i=int(a.children.size())-1;i>=0;i--){
       int sub=a.choices[i].at(t);assert(sub>=0);
       if(sub){
          int from=recover(a.children[i],sub);
          if(ptr[j]<0)ptr[j]=from+1;
       }
       t-=sub;
    }
    assert(!t&&ptr[j]>=0);return ptr[j];
 }
 void trace(int cost,vector<int>&ds,vector<int>&pos){
    runs.clear();used=0;ptr.assign(nodes.size(),-1);recover(0,cost);assert(used==cost);
    ds.assign(w,0);pos.assign(w,0);
    for(int v=0;v<w;v++)for(int b=1;b<=6;b++){
       int p=ptr[path[v][b]];if(p<0)break;
       ds[v]=b;pos[v]=p;assert(p+b<=used);
    }
 }
};
struct Edge{int block,start,stop;I64 gain;};
static bool before(Edge a,Edge b){
 auto x=a.gain*(b.stop-b.start),y=b.gain*(a.stop-a.start);
 return x!=y?x>y:make_pair(a.block,a.start)<make_pair(b.block,b.start);
}
static int best(const vector<I64>&f,int cap){
 return max_element(f.begin(),f.begin()+min(int(f.size()),cap+1))-f.begin();
}
static vector<int> allocate13(const vector<vector<I64>>&curves,int cap,long double&upper){
 vector<Edge> edges;vector<int> costs(curves.size(),0);
 for(int z=0;z<int(curves.size());z++){
    const auto&f=curves[z];vector<int> hull{0};
    for(int i=1;i<int(f.size());i++){
       if(f[i]<=f[hull.back()])continue;
       while(hull.size()>=2){
          int b=hull.back(),a=hull[hull.size()-2];
          if((f[b]-f[a])*(i-b)>(f[i]-f[b])*(b-a))break;
          hull.pop_back();
       }
       hull.push_back(i);
    }
    for(int j=1;j<int(hull.size());j++){
       int a=hull[j-1],b=hull[j];edges.push_back({z,a,b,f[b]-f[a]});
    }
 }
 sort(edges.begin(),edges.end(),before);upper=0;
 for(auto e:edges){
    int z=e.block,step=e.stop-e.start;assert(costs[z]==e.start);
    if(cap<step){
       upper+=((long double)e.gain)*cap/step;
       costs[z]=best(curves[z],cap+e.start);
       break;
    }
    costs[z]=e.stop;upper+=e.gain;cap-=step;
 }
 return costs;
}
static Trie parse13(const B*src,int M,int len,vector<I64>&weights){
 int w=src[0];weights.assign(w,0);
 for(int j=0;j<M;j++){
    L m;memcpy(&m,src+1+8*j,8);weights[(m>>55)&255]+=mspan(m);
 }
 vector<profile> codes(w);
 for(int i=0;i<len;i++)for(int r=0;r<w;r++)codes[r][i]=six(src+1+8*M,6*(i*w+r));
 return Trie(codes,weights,len);
}
// mode 0: retain baseline block caps. mode 1: optimize over all blocks.
extern "C" int encode13(const B*file,const B*prior,int cap,int mode,B*out,double*stats,int verify){
 int n=word(file),k=word(file+8),G=(n+127)/128,M=2*k;
 int head=18448+3*n+4*(G+1),base=head+G*(2+6*M)+8,budget=(cap-base)/16;
 assert(cap>=base&&k<=96&&word(prior+12)==magic&&word(prior+8)==k&&word(prior)==n);
 vector<vector<I64>> curves(G);vector<int> local(G);vector<I64> wt;
 I64 total=0,old=0,localgain=0,stored=0,logical=0,gain=0,changed=0;
 for(int z=0;z<G;z++){
    const B*src=file+off(file,n,z);const B*prev=prior+off(prior,n,z);
    auto a=parse13(src,M,min(128,n-z*128),wt);
    curves[z]=std::move(a.nodes[0].dp);
    int bits=word(prev)&65535;local[z]=best(curves[z],bits);
    I64 prevgain=0;
    for(int j=0;j<M;j++){
       L m,h;memcpy(&m,src+1+8*j,8);memcpy(&h,prev+2+6*j,8);
       total+=64LL*mspan(m);prevgain+=(64LL-(64LL>>((h>>36)&7)))*mspan(m);
    }
    assert(prevgain<=curves[z][local[z]]);
    old+=prevgain;localgain+=curves[z][local[z]];changed+=prevgain<curves[z][local[z]];
 }
 long double upper;auto alloc=allocate13(curves,budget,upper);I64 relaxed=0;
 for(int z=0;z<G;z++)relaxed+=curves[z][alloc[z]];
 if(!mode||localgain>relaxed)alloc=local;
 memcpy(out,file,head);store(out+12,magic);int tail=head;
 for(int z=0;z<G;z++){
    store(out+18448+3*n+4*z,tail);int len=min(128,n-z*128),bits=alloc[z];
    const B*src=file+off(file,n,z);auto a=parse13(src,M,len,wt);
    vector<int> ds,pos;a.trace(bits,ds,pos);stored+=bits;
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
 assert(tail==base+16*stored&&stored<=budget&&gain>=localgain&&gain<=upper+1.e-4L);
 double result[]={double(total),double(old),double(localgain),double(gain),double(upper),double(stored),double(logical),double(changed),double(G)};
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

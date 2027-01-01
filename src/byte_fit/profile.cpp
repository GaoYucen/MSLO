#include "../block_learning/fit.cpp"
#include <array>
struct Keys{W id[2],cost[2];};
struct Winner{int id[2],cost[2],slot[2];};
static inline Winner choose(const Keys*x,int G,int t,const int*bank,const int*b){
 Winner a={{0,0},{F,F},{0,0}};
 for(int j=0;j<8&&bank[j]>=0;j++){
    auto z=x[bank[j]*G+t];
    for(int r=0;r<2;r++)if(z.cost[r]+b[j]<a.cost[r]){
       a.cost[r]=z.cost[r]+b[j];a.id[r]=z.id[r];a.slot[r]=j;
    }
 }
 return a;
}
extern "C" void classes(const Code*pool,int nodes,int m,Keys*out){
 int G=(nodes+127)/128;
 vector<array<B,S>> rows(2*m);
 vector<int> bucket(4096),next(2*m);
 for(int t=0;t<G;t++){
    fill(bucket.begin(),bucket.end(),-1);
    int len=min(S,nodes-t*S),count=0;
    for(int a=0;a<2*m;a++){
       auto &z=pool[a*G+t];int f=z.data[0]<32?0:63;
       auto &y=rows[count];
       for(int i=0;i<len;i++)y[i]=z.data[i]^f;
       U h=0;
       for(int i=0;i<len;i+=7)h=65599u*h+y[i];
       int &head=bucket[h%4096],idx=head;
       while(idx>=0&&memcmp(rows[idx].data(),y.data(),len)!=0)idx=next[idx];
       if(idx<0){idx=count++;next[idx]=head;head=idx;}
       auto &item=out[(a/2)*G+t];item.id[a%2]=idx;
       assert(z.mean>=0&&z.mean<8192);item.cost[a%2]=z.mean;
    }
 }
}
static inline int payload(int s,int count){return (6*s*count+7)/8;}
extern "C" void sizes(const Keys*x,int nodes,int m,int k,const int*g,const int*b,int*bytes){
 int G=(nodes+S-1)/S;
 vector<int> seen(2*m,-1);
 for(int j=0;j<k;j++)bytes[j]=18448+3*nodes+4*(G+1)+G*(1+16*(j+1));
 for(int t=0;t<G;t++){
    int len=min(S,nodes-t*S),width=0;
    for(int j=0;j<k;j++){
       auto a=choose(x,G,t,g+8*j,b+8*j);
       for(int r=0;r<2;r++)if(seen[a.id[r]]!=t){seen[a.id[r]]=t;width++;}
       bytes[j]+=payload(len,width);
    }
 }
}
extern "C" void emit(U*f,int k,const Code*pool,const Keys*x,const int*g,const int*b){
 int n=f[0],G=(n+S-1)/S;
 B*body=(B*)(f+4612+n);
 for(int t=0;t<G;t++,body+=stride(k,6)){
    int len=min(S,n-t*S);U*meta=(U*)body;B*data=body+16*k;
    for(int j=0;j<k;j++){
       auto a=choose(x,G,t,g+8*j,b+8*j);
       for(int r=0;r<2;r++){
          int c=j+r*k,slot=a.slot[r];
          auto &z=pool[(2*g[8*j+slot]+r)*G+t];
          meta[2*c]=z.low;meta[2*c+1]=z.span|(U(slot+1)<<28);
          for(int u=0;u<len;u++){
             int pos=(u*2*k+c)*6,l=pos%8;
             data[pos/8]|=z.data[u]<<l;
             if(l>2)data[pos/8+1]|=z.data[u]>>(8-l);
          }
       }
    }
 }
}
// Columnwise gather of intervals. The training scorer uses the same four endpoint roles.
extern "C" void prefixes(const Code*pool,const Keys*x,int nodes,const int*g,const int*b,int k,const U*od,int n,Pair*out){
 int G=(nodes+S-1)/S; vector<Code> col(2*G);
 for(int j=0;j<k;j++){
    for(int t=0;t<G;t++){
       auto a=choose(x,G,t,g+8*j,b+8*j);
       for(int r=0;r<2;r++){
          int slot=a.slot[r];auto &z=col[2*t+r];
          z=pool[(2*g[8*j+slot]+r)*G+t];z.mean=slot;
       }
    }
    for(int i=0;i<n;i++){
       OD v;int id[4];
       for(int r=0;r<4;r++){
          U u=od[2*i+(r==1||r==2)];
          auto &z=col[2*(u/S)+(r&1)];
          L a=L(z.data[u%S])*z.span+63;
          v.x[r]={z.low+int(a>>6),z.low+int((a+z.span)>>6)-1,0};id[r]=z.mean;
       }
       *out++=bounds(v,id);
    }
 }
}
extern "C" void extend(State*s,const Pair*p,int n,int h,int*out){
 for(int i=0;i<n;i++){
    auto &a=s[i];a.add(p[i]);*out++=max(1,a.l);*out++=a.u;
    *out++=(a.l-a.ll)/h;*out++=(a.uu-a.u)/h;
 }
}

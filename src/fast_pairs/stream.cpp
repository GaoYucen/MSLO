#include <queue>
#include <vector>
#include <algorithm>
using namespace std;
struct Item{
 double score;int a,b,stamp;
 bool operator<(const Item&o)const{return score!=o.score?score<o.score:(a!=o.a?a>o.a:b>o.b);}
};
extern "C" void select_cols(int n,int h,int k,int quota,const int* x,const int* d,const int* p,int* out){
 // x: [candidate,2,n]. Each gain is the drop in relative upper slack.
 vector<float> best(n,0);
 auto score=[&](int a,int b,bool update){
   const int *r=x+2*a*n,*g=r+n,*s=x+2*b*n,*t=s+n;
   double v=0;
   for(int i=0;i<n;i++){
     int u=((r[i]<=s[i])==(g[i]<=t[i]))?min(r[i],s[i])+min(g[i],t[i]):(1<<30);
     float z=double(max(p[i]-u,0))/d[i];
     v+=max(0.f,z-best[i]);
     if(update)best[i]=max(best[i],z);
   }
   return v;
 };
 priority_queue<Item> heap;
 for(int a=0;a<h;a++)for(int b=a;b<h;b++){
   if((quota==0&&a!=b)||(quota==k&&a==b))continue;
   heap.push({score(a,b,false),a,b,0});
 }
 int count=0;
 for(int i=0;i<k;){
   auto v=heap.top();heap.pop();
   bool pair=v.a!=v.b;
   if(quota>=0&&(pair?count>=quota:i-count>=k-quota))continue;
   if(v.stamp==i){
      score(v.a,v.b,true);out[2*i]=v.a;out[2*i+1]=v.b;count+=pair;++i;
   }else heap.push({score(v.a,v.b,false),v.a,v.b,i});
 }
}

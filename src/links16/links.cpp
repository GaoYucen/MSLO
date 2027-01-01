#include "../prefix/query.cpp"
#include <queue>
struct Obs16 {
 Col a[96],b[96],c[96],d[96];
 Obs16(const B*f,int n,int k,U s,U t){
    Prefix x(f,n,k,s),y(f,n,k,t);
    for(int j=0;j<k;j++){
       a[j]=x.get(j);b[j]=y.get(j+k);c[j]=y.get(j);d[j]=x.get(j+k);
       for(auto p:{a+j,b+j,c+j,d+j})p->id+=8*j;
    }
 }
};
constexpr int space16=768, pos16=16400;
inline int tighten(const Obs16& v,int i,int j,int r,int &lo,int &hi){
 int x=i>>3,y=j>>3;
 if(v.a[x].id==i&&v.b[y].id==j)hi=min(hi,v.a[x].hi+r+v.b[y].hi);
 if(v.c[x].id==i&&v.a[y].id==j)lo=max(lo,v.a[y].lo-v.c[x].hi-r);
 if(v.b[x].id==i&&v.d[y].id==j)lo=max(lo,v.b[x].lo-v.d[y].hi-r);
 if(v.d[x].id==i&&v.c[y].id==j)lo=max(lo,r-v.d[x].hi-v.c[y].hi);
 return 0;
}
extern "C" void apply16(const B*f,const U*od,int count,int*lim,double*pred){
 queryprefix(f,od,count,nullptr,lim,pred);
 int n=word(f),k=word(f+8),m=word(f+pos16);assert(m<=340&&k<=96);
 for(int q=0;q<count;q++){
    Obs16 v(f,n,k,od[2*q],od[2*q+1]);
    int &lo=lim[2*q],&hi=lim[2*q+1];
    for(int h=0;h<m;h++){
       L e;memcpy(&e,f+pos16+4+6*h,8);
       int i=e&1023,j=(e>>10)&1023,r=(e>>20)&mask;
       tighten(v,i,j,r,lo,hi);
    }
    pred[q]=clamp(pred[q],double(lo),double(hi));
 }
}
struct Entry16 {int q;double gain;};
using Edge16=pair<double,int>;
extern "C" int learn16(const B*f,const U*od,int count,const int*D,const int*truth,const int*lim,const double*pred,int cap,int*out,double*trace,int*all,int width){
 int n=word(f),k=word(f+8),M=space16;assert(k<=96);
 vector<vector<Entry16>> by(M*M);
 for(int q=0;q<count;q++){
    Obs16 v(f,n,k,od[2*q],od[2*q+1]);
    int l=lim[2*q],u=lim[2*q+1],bestL=l,bestU=u;double p=pred[q];
    auto event=[&](int e,int z,bool lower){
       if(lower)bestL=max(bestL,z);else bestU=min(bestU,z);
       double diff=lower?z-p:p-z;
       if(width){
          double w=lower?z-l:u-z;
          by[e].push_back({q*2+int(lower),w/truth[q]});
       }else if(diff>0)by[e].push_back({q,diff/truth[q]});
    };
    for(int x=0;x<k;x++){
       auto a=v.a[x],b=v.b[x],c=v.c[x],d=v.d[x];
       int A=M*a.id,C=M*c.id,B0=M*b.id,D0=M*d.id;
       for(int y=0;y<k;y++){
          int e=A+v.b[y].id;int z=a.hi+D[e]+v.b[y].hi;if(z<u)event(e,z,false);
          e=C+v.a[y].id;z=v.a[y].lo-c.hi-D[e];if(z>l)event(e,z,true);
          e=B0+v.d[y].id;z=b.lo-v.d[y].hi-D[e];if(z>l)event(e,z,true);
          e=D0+v.c[y].id;z=D[e]-d.hi-v.c[y].hi;if(z>l)event(e,z,true);
       }
    }
    all[2*q]=bestL;all[2*q+1]=bestU;
    assert(bestL<=truth[q]&&truth[q]<=bestU);
 }
 // A single arc may impose several bounds. Merge events before scoring.
 priority_queue<Edge16> queue;
 vector<double> covered(width?2*count:count);
 for(int e=0;e<M*M;e++)if(!by[e].empty()){
    auto&x=by[e];int r=0;
    if(width)sort(x.begin(),x.end(),[](auto a,auto b){return a.q<b.q;});
    for(auto item:x){
       if(r&&x[r-1].q==item.q)x[r-1].gain=max(x[r-1].gain,item.gain);
       else x[r++]=item;
    }
    x.resize(r);double gain=0;for(auto item:x)gain+=item.gain;
    queue.emplace(gain,-e);
 }
 int used=0;
 while(!queue.empty()&&used<cap){
    auto [old,id]=queue.top();queue.pop();int e=-id;double value=0;
    for(auto z:by[e])value+=max(0.,z.gain-covered[z.q]);
    if(value<=0)continue;
    if(!queue.empty()&&Edge16(value,id)<queue.top()){queue.emplace(value,id);continue;}
    for(auto z:by[e])covered[z.q]=max(covered[z.q],z.gain);
    out[used]=e;trace[used++]=value;
 }
 return used;
}
#include "fast.inc"

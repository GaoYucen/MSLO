#include "../shared_codes/codec.cpp"
#include <cmath>
constexpr int DIM=24;
struct Node {uint16_t feature,child;float value;};
static_assert(sizeof(Node)==8);
extern "C" void branches(const B*file,const U*q,int count,float*out,int*widths,double*y){
 int n=word(file),h=word(file+4),k=word(file+8);
 if(y)assert(word(file+12)==0x42444353);
 auto tree=[&](int idx){Node r;memcpy(&r,file+16+8*idx,8);return r;};
 for(int i=0;i<count;i++){
    RowReader s(file,n,k,q[2*i]),t(file,n,k,q[2*i+1]);State v;
    int lower=0,matches=0,best=-1,ties=0, left=0,right=0,err=0, internal=0,lowA=0,lowB=0;
    int lows=0,coincide=0;long long sum=0;
    for(int j=0;j<k;j++){
       auto a=s.get(j),b=t.get(j+k),c=t.get(j),d=s.get(j+k);
       int l=a.id==c.id?a.lo-c.hi:0,r=b.id==d.id?b.lo-d.hi:0;
       if(max(l,r)>v.l)lower=l>=r?a.hi-a.lo+c.hi-c.lo:b.hi-b.lo+d.hi-d.lo;
       lowA=max(lowA,l);lowB=max(lowB,r);
       lows+=(a.id==c.id)+(b.id==d.id);
       int u=F;
       if(a.id==b.id){
          u=a.hi+b.hi;matches++;sum+=u;
          if(u<v.u){
             best=j;left=a.hi;right=b.hi;err=a.hi-a.lo+b.hi-b.lo;
             internal=max({0,l,r});coincide=(a.id==c.id)+(b.id==d.id);ties=0;
          }
          ties+=(u<=v.u);
       }
       v.add({max({0,l,r}),u});
    }
    assert(matches>=8&&best>=0);
    int l=max(1,v.l),u=v.u;float gap=max(1,u-l),L=l,U=u;
    float x[DIM]={L,U,U-L,L/U,float(v.l-v.ll),float(v.uu-v.u),(v.l-v.ll)/gap,(v.uu-v.u)/gap,
      min(left,right)/U,left/U,float(min(left,right)),float(err),err/gap,err/U,float(matches),
      float(lows),float(ties),internal/L,(v.l-internal)/gap,float(coincide),min(lowA,lowB)/L,
      float(sum/(matches*double(U))),float(best<8),min(left,right)/gap};
    if(out){memcpy(out,x,sizeof(x));out+=DIM;}
    if(widths){
       widths[4*i]=l;widths[4*i+1]=u;widths[4*i+2]=err;widths[4*i+3]=lower;
    }
    if(y){
       auto z=tree(0);
       while(z.child)z=tree(z.child+(x[z.feature]>z.value));
       int T=min(u,l+l);
       double a=l,b=T;
       switch(z.feature){
          case 0:break;
          case 1:a=clamp(u-err,l,T);break;
          case 2:b=clamp(u-err*.5,double(l),double(T));break;
          case 3:b=min(T,l+lower);break;
          case 4:a=min(double(T),l+lower*.5);break;
          default:assert(false);
       }
       y[i]=a+(b-a)*z.value;
    }
 }
}

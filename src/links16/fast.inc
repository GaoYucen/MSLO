extern "C" void fast16(const B*file,const U*q,int count,float*out,int*bound,double*y){
 int n=word(file),h=word(file+4),k=word(file+8);
 if(y)assert(word(file+12)==magic);
 auto tree=[&](int idx){Node r;memcpy(&r,file+16+8*idx,8);return r;};
 for(int i=0;i<count;i++){
    Prefix s(file,n,k,q[2*i]),t(file,n,k,q[2*i+1]);State v;
    // Missing slots are +infinity for upper endpoints and -infinity for lower.
    struct Cell {int a,b,na,nb,c,d;};
    Cell key[768];memset(key,0x10,8*k*sizeof(Cell));
    int matches=0,best=-1,ties=0, left=0,right=0,err=0, internal=0,lowA=0,lowB=0;
    int lows=0,coincide=0;long long sum=0;
    for(int j=0;j<k;j++){
       auto a=s.get(j),b=t.get(j+k),c=t.get(j),d=s.get(j+k);
       auto&A=key[8*j+a.id];A.a=a.hi;A.na=-a.lo;
       auto&B1=key[8*j+b.id];B1.b=b.hi;B1.nb=-b.lo;
       key[8*j+c.id].c=c.hi;key[8*j+d.id].d=d.hi;
       int l=a.id==c.id?a.lo-c.hi:0,r=b.id==d.id?b.lo-d.hi:0;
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
    assert(matches>=2&&best>=0);
    int l=max(1,v.l),u=v.u;float gap=max(1,u-l),L=l,U=u;
    float x[DIM]={L,U,U-L,L/U,float(v.l-v.ll),float(v.uu-v.u),(v.l-v.ll)/gap,(v.uu-v.u)/gap,
      min(left,right)/U,left/U,float(min(left,right)),float(err),err/gap,err/U,float(matches),
      float(lows),float(ties),internal/L,(v.l-internal)/gap,float(coincide),min(lowA,lowB)/L,
      float(sum/(matches*double(U))),float(best<8),min(left,right)/gap};
    if(bound){bound[2*i]=l;bound[2*i+1]=u;}
    if(out){memcpy(out,x,sizeof(x));out+=DIM;}
    if(y){
       auto z=tree(0);
       while(z.child)z=tree(z.child+(x[z.feature]>z.value));
       double p=l+double(min(u-l,l))*z.value;
       int m=word(file+16400);
       for(int h=0;h<m;h++){
          uint64_t e;memcpy(&e,file+16404+6*h,8);
          auto&A=key[e&1023];auto&B1=key[(e>>10)&1023];int r=(e>>20)&mask;
          u=min(u,A.a+r+B1.b);
          l=max({l,-B1.na-A.c-r,-A.nb-B1.d-r,r-A.d-B1.c});
       }
       if(bound){bound[2*i]=l;bound[2*i+1]=u;}
       double step=clamp(p,double(l),double(u))-p;
       int code=(word(file+18444)>>(step<0?16:0))&65535;
       double add=step*(code/16384.);
       y[i]=clamp((p+step)+add,double(l),double(u));
    }
 }
}

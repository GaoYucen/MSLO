#include "../directed_bias/directed.cpp"
using B=unsigned char;
using L=uint64_t;
constexpr int S=128;
static int cols(int n,int w){
#ifdef FIXED_BLOCK_COLUMNS
 return FIXED_BLOCK_COLUMNS;
#else
 return 124LL*n/(2*((n*w+7)/8+8*((n+S-1)/S)));
#endif
}
static inline int stride(int k,int w){return 16*k+2*S*k*w/8;}
extern "C" void buildblock(U*f,const int*pool,const int*g,const int*b){
 int n=f[0],h=f[1],w=f[2],mode=f[3],k=cols(n,w);
 B* body=(B*)(f+4612+n);
 for(int i=0;i<n;i+=S,body+=stride(k,w)){
    int len=min(S,n-i);
    U* meta=(U*)body;B* data=body+16*k;
    for(int a=0;a<2*k;a++){
       int off=8*(a%k);
       int v[S],idx[S],cost[S];
       for(int m=0;m<8&&g[off+m]>=0;m++){
          auto c=pool+(2*g[off+m]+1-a/k)*n+i;
          for(int u=0;u<len;u++){
             int d=mode==3?c[u]/h+b[off+m]:c[u];
             if(!m||d<cost[u]){cost[u]=d;idx[u]=m;v[u]=c[u];}
          }
       }
       int lo=*min_element(v,v+len),span=*max_element(v,v+len)-lo+1;
       bool fixed=all_of(idx,idx+len,[&](int j){return j==idx[0];});
       int bits=w-(fixed?0:mode);
       assert(span<(1<<28));
       meta[2*a]=lo;meta[2*a+1]=span|(fixed?U(idx[0]+1)<<28:0);
       for(int u=0;u<len;u++){
          int q=(L(v[u]-lo)<<bits)/span;
          int z=q+(fixed?0:idx[u]<<bits);
          int pos=(u*2*k+a)*w,bit=pos%8;
          data[pos/8]|=z<<bit;
          if(bit+w>8)data[pos/8+1]|=z>>(8-bit);
       }
    }
 }
}
struct Bin{int lo,hi,id;};
struct Reader{
 const U*meta;const B*data;int start,w,mode;
 Reader(const U*f,int v,int k,int w,int mode):w(w),mode(mode){
    int i=f[4612+v];
    meta=(const U*)((const B*)(f+4612+f[0])+(i/S)*stride(k,w));
    data=(const B*)(meta+4*k);
    start=i%S*2*k*w;
 }
 Bin read(int j) const{
    int pos=start+j*w,r=pos%8;
    int z=data[pos/8];
    if(w+r>8)z|=data[pos/8+1]<<8;
    z=(z>>r)&((1<<w)-1);
    U m=meta[2*j+1];int fixed=m>>28,span=m&((1<<28)-1);
    int bits=w-(fixed?0:mode),mask=(1<<bits)-1;
    int id=fixed?fixed-1:z>>bits;
    L a=L(z&mask)*span+mask;
    int base=meta[2*j];
    return {base+int(a>>bits),base+int((a+span)>>bits)-1,id};
 }
};
extern "C" void blockquery(const U*f,const U*q,int n,int*out,double*y){
 int h=f[1],w=f[2],mode=f[3],k=cols(f[0],w);
 const float*lut=(const float*)(f+4);
 for(int i=0;i<n;i++){
    Reader s(f,q[2*i],k,w,mode),t(f,q[2*i+1],k,w,mode);
    State v;
    for(int j=0;j<k;j++){
       auto a=s.read(j),b=t.read(j+k),c=t.read(j),d=s.read(j+k);
       int l=mode<3||a.id==c.id?a.lo-c.hi:0,r=mode<3||b.id==d.id?b.lo-d.hi:0;
       v.add({max(0,max(l,r)),a.id==b.id?a.hi+b.hi:F});
    }
    int l=max(1,v.l),u=v.u,da=(v.l-v.ll)/h,db=(v.uu-v.u)/h;
    if(out){*out++=l;*out++=u;*out++=da;*out++=db;}
    if(y){
       int width=bw((u-l)/h),lev=bw(u/h);
       auto bin=[&](int z){return clamp((bw(z)-width+4)/2,0,3);};
       int key=16*(lev*16+clamp(lev-width,0,15))+4*bin(da)+bin(db);
       y[i]=l+double(min(u-l,l))*lut[key];
    }
 }
}

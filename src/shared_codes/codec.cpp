#include "../directed_bias/directed.cpp"
#include <array>
using B=uint8_t;
using L=uint64_t;
constexpr U mask=(1u<<26)-1;
constexpr int S=128;
static inline U word(const B*p){U x;memcpy(&x,p,4);return x;}
static inline void store(B*p,U x){memcpy(p,&x,4);}
static inline int six(const B*p,int bit){
 int r=bit&7;p+=bit/8;return ((p[0]>>r)|(r>2?(p[1]<<(8-r)):0))&63;
}
struct Col{int lo,hi,id;};
struct RowReader{
 const B*head,*data;
 U width,idx;
 RowReader(const B*file,int n,int k,int v){
    auto inv=file+18448;
    U t=word(inv+v*3)&0xffffff;
    auto offsets=inv+n*3;
    head=file+word(offsets+4*(t/S));
    width=head[0];head++;
    data=head+16*k;idx=(t%S)*width*6;
 }
 inline L meta(int j)const{L x;memcpy(&x,head+j*8,8);return x;}
 inline int code(L a)const{
    int pos=(a>>55)&255;
    return six(data,idx+6*pos)^(-int(a>>63)&63);
 }
 inline Col get(int j)const{
    L m=meta(j);
    int z=code(m),span=(m>>26)&mask,lo=m&mask;
    L left=L(z)*span+63;
    return {lo+int(left>>6),lo+int((left+span)>>6)-1,int((m>>52)&7)};
 }
};
extern "C" int encode_table(const B*src,int k,B*dest,U capacity,L*counters){
 int n=word(src),blocks=(n+S-1)/S;
 assert(n<(1<<24)&&word(src+8)==6&&word(src+12)==3&&2*k<256);
 memcpy(dest,src,18448);store(dest+8,k);store(dest+12,0x31444353);
 auto inv=dest+18448;
 const B*orig=src+18448;
 for(int i=0;i<n;i++){
    U val=word(orig+4*i);assert(val<U(n));memcpy(inv+3*i,&val,3);
 }
 auto offsets=inv+3*n;
 U tail=18448+3*n+4*(blocks+1);
 orig+=4*n;
 for(int b=0;b<blocks;b++){
    int len=min(S,n-b*S);auto data=orig+16*k;
    store(offsets+4*b,tail);
    assert(tail+1+16*k+(len*2*k*6+7)/8<=capacity);
    B*head=dest+tail+1;
    int width=0;
    array<array<B,S>,256> profiles;
    array<U,256> sums;
    bool seen[256][2]={};
    for(int j=0;j<2*k;j++){
       U lo=word(orig+j*8),s=word(orig+j*8+4),span=s&0xfffffff,tag=s>>28;
       assert(lo<=mask&&span>0&&span<=mask&&tag>=1&&tag<=8);
       auto &v=profiles[width];U hash=0;
       int flip=six(data,j*6)>=32;
       for(int i=0;i<len;i++){
          v[i]=six(data,(2*k*i+j)*6)^(flip?63:0);
          hash=(hash*65599u)^v[i];
       }
       int m=0;
       for(;m<width;m++)if(sums[m]==hash&&!memcmp(profiles[m].data(),v.data(),len))break;
       if(m==width)sums[width++]=hash;
       if(!seen[m][flip]){counters[1]++;seen[m][flip]=true;}
       L meta=lo|(L(span)<<26)|(L(tag-1)<<52)|(L(m)<<55)|(L(flip)<<63);
       memcpy(head+j*8,&meta,8);
    }
    dest[tail]=width;counters[0]+=width;counters[2]=max(counters[2],L(width));
    auto dst=head+16*k;
    int count=(len*width*6+7)/8;
    memset(dst,0,count);
    for(int i=0;i<len;i++)for(int j=0;j<width;j++){
       int bit=(i*width+j)*6;int r=bit%8,z=profiles[j][i];
       dst[bit/8]|=z<<r;if(r>2)dst[bit/8+1]|=z>>(8-r);
    }
    tail+=1+16*k+count;
    orig+=16*k+(len*2*k*6+7)/8;
 }
 store(offsets+4*blocks,tail);
 return tail;
}
extern "C" void verify_table(const B*src,const B*dest,int bytes){
 int n=word(dest),k=word(dest+8);
 assert(!memcmp(src,dest,8)&&!memcmp(src+16,dest+16,18432));
 auto inv=src+18448;
 auto body=inv+4*n;
 auto offsets=dest+18448+n*3;
 assert(word(offsets+4*((n+S-1)/S))==U(bytes));
 for(int i=0;i<n;i++){
    U t=word(inv+4*i);assert(t==(word(dest+18448+3*i)&0xffffff));
 }
 for(int t=0;t<n;t++){
    auto orig=body+(t/S)*(16*k+S*2*k*6/8);
    auto dst=dest+word(offsets+4*(t/S));
    for(int j=0;j<2*k;j++){
       L m;memcpy(&m,dst+1+8*j,8);
       assert((m&mask)==word(orig+8*j));
       assert(((m>>26)&mask)==(word(orig+8*j+4)&0xfffffff));
       assert(((m>>52)&7)+1==(word(orig+8*j+4)>>28));
       int slot=(m>>55)&255;assert(slot<dst[0]);
       int q=six(dst+1+16*k,(t%S*dst[0]+slot)*6);
       assert((q^(m>>63?63:0))==six(orig+16*k,(t%S*2*k+j)*6));
    }
 }
}
extern "C" void predict(const B*file,const U*q,int count,int*out,double*y){
 int n=word(file),h=word(file+4),k=word(file+8);
 assert(word(file+12)==0x31444353);
 auto p=(const float*)(file+16);
 for(int i=0;i<count;i++){
    RowReader s(file,n,k,q[2*i]),t(file,n,k,q[2*i+1]);State v;
    for(int j=0;j<k;j++){
       auto a=s.get(j),b=t.get(j+k),c=t.get(j),d=s.get(j+k);
       int l=a.id==c.id?a.lo-c.hi:0,r=b.id==d.id?b.lo-d.hi:0;
       v.add({max({0,l,r}),a.id==b.id?a.hi+b.hi:F});
    }
    int l=max(1,v.l),u=v.u,da=(v.l-v.ll)/h,db=(v.uu-v.u)/h;
    if(out){*out++=l;*out++=u;*out++=da;*out++=db;}
    if(y){
       int w=bw((u-l)/h),level=bw(u/h);
       auto bin=[&](int z){return clamp((bw(z)-w+4)/2,0,3);};
       int key=16*(level*16+clamp(level-w,0,15))+4*bin(da)+bin(db);
       y[i]=l+double(min(u-l,l))*p[key];
    }
 }
}

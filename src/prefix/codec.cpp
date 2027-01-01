#include "../shared_codes/codec.cpp"
#include <numeric>
// 6 bytes: base/128 (19), range (13), slot (3), complement (1),
// prefix depth (3), bit offset in the block row (9).
constexpr U magic=0x50524631;
static inline int block(const B*f,int v){return (word(f+18448+3*v)&0xffffff)/128;}
static inline int off(const B*f,int n,int z){return word(f+18448+3*n+4*z);}
static inline int mspan(L x){return (x>>26)&mask;}
struct Prefix{
 const B*head,*data;int start;
 Prefix(const B*file,int n,int k,int v){
    int i=word(file+18448+3*v)&0xffffff;
    head=file+off(file,n,i/128);
    start=(word(head)&65535)*(i%128);head+=2;data=head+12*k;
 }
 inline Col get(int j)const{
    L m;memcpy(&m,head+6*j,8);
    int pos=start+((m>>39)&511),bits=(m>>36)&7,scale=1<<bits;
    int q=((word(data+pos/8)>>(pos%8))& (scale-1)) ^ (-int((m>>35)&1)&(scale-1));
    int lo=(m&524287)*128,e=(m>>28)&15,a=(m>>19)&511;
    int unit=2<<max(1,e),s0=(a+512*(e>0))*unit+1,s1=s0+unit-1;
    return {lo+int((L(q)*s0+scale-1)>>bits),
            lo+126+int((L(q+1)*s1+scale-1)>>bits),int((m>>32)&7)};
 }
};
struct Gain{double value;int code;};
static bool better(Gain a,Gain b){return a.value!=b.value?a.value>b.value:a.code<b.code;}
extern "C" int shrink(const B*file,const U*pairs,const int*d,int count,int mode,int cap,B*out,L*hist,int verify){
 int n=word(file),k=word(file+8),G=(n+127)/128,M=2*k;
 int head=18448+3*n+4*(G+1),base=head+G*(2+6*M)+8;
 assert(cap>=base && k<=96 && mode>=0 && mode<=2);
 int budget=(cap-base)/16;
 vector<double> usage(G*M,0);double total=0;
 if(mode==2){
    for(int r=0;r<count;r++){
       int i=pairs[2*r],j=pairs[2*r+1],a=M*block(file,i),b=M*block(file,j);
       RowReader s(file,n,k,i),t(file,n,k,j);int x=-1,y=-1,l=0,u=F;
       for(int h=0;h<k;h++){
          auto v=s.get(h),w=t.get(h+k),e=t.get(h),f=s.get(h+k);
          if(v.id==w.id&&v.hi+w.hi<u){u=v.hi+w.hi;x=h;}
          if(v.id==e.id&&v.lo-e.hi>l){l=v.lo-e.hi;y=h;}
          if(w.id==f.id&&w.lo-f.hi>l){l=w.lo-f.hi;y=h+k;}
       }
       assert(x>=0&&l<=d[r]&&d[r]<=u);
       double wt=1./d[r];usage[a+x]+=wt;usage[b+x+k]+=wt;total+=2*wt;
       if(y>=0){usage[a+y]+=wt;usage[b+y]+=wt;total+=2*wt;}
    }
    for(auto &v:usage)v*=double(G*M)/total;
 }
 vector<Gain> all;vector<B> depth(G*M,0);
 for(int z=0;z<G;z++){
    const B*src=file+off(file,n,z);int w=src[0];double weights[192]={};
    for(int j=0;j<M;j++){
       L m;memcpy(&m,src+1+j*8,8);
       weights[(m>>55)&255]+=mspan(m)*(1+usage[z*M+j]);
    }
    vector<Gain> local;local.reserve(6*w);
    for(int v=0;v<w;v++)for(int b=0;b<6;b++)
       local.push_back({(mode?weights[v]:1)/(2<<b),(z*M+v)*6+b});
    if(local.size()>511){nth_element(local.begin(),local.begin()+511,local.end(),better);local.resize(511);}
    all.insert(all.end(),local.begin(),local.end());
 }
 if(int(all.size())>budget){nth_element(all.begin(),all.begin()+budget,all.end(),better);all.resize(budget);}
 for(auto &e:all)depth[e.code/6]++;
 for(auto &e:all)assert(depth[e.code/6]>e.code%6);
 memcpy(out,file,head);store(out+12,magic);
 int tail=head;
 for(int z=0;z<G;z++){
    store(out+18448+3*n+4*z,tail);
    const B*src=file+off(file,n,z);int w=src[0],bits=0,len=min(128,n-z*128);
    auto ds=depth.data()+z*M;int pos[192];
    for(int r=0;r<w;r++){pos[r]=bits;bits+=ds[r];hist[ds[r]]++;}
    assert(bits<=511);
    B*dest=out+tail;memcpy(dest,&bits,2);
    for(int j=0;j<M;j++){
       L m;memcpy(&m,src+1+8*j,8);int v=(m>>55)&255;
       int span=mspan(m)-1,e=max(0,bw(span)-10);assert(e<=15);
       L record=((m&mask)>>7)|(L((span>>(max(1,e)+1))&511)<<19)|(L(e)<<28)|
         (((m>>52)&7)<<32)|((m>>63)<<35)|(L(ds[v])<<36)|(L(pos[v])<<39);
       memcpy(dest+2+6*j,&record,6);
    }
    auto data=dest+2+6*M;
    for(int i=0;i<len;i++)for(int v=0;v<w;v++){
       int value=six(src+1+8*M,6*(i*w+v))>>(6-ds[v]);
       int start=i*bits+pos[v];int a=value<<(start%8);
       data[start/8]|=a;data[start/8+1]|=a>>8;
    }
    tail+=2+6*M+16*bits;
 }
 store(out+18448+3*n+4*G,tail);tail+=8;
 assert(tail==base+16*int(all.size())&&tail<=cap);
 if(verify)for(int v=0;v<n;v++){
    RowReader original(file,n,k,v);Prefix z(out,n,k,v);
    for(int j=0;j<M;j++){
       auto a=original.get(j),b=z.get(j);
       assert(a.id==b.id&&b.lo<=a.lo&&a.hi<=b.hi&&b.hi<F/2);
    }
 }
 return tail;
}

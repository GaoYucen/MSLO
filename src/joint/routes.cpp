#include "../shared_codes/codec.cpp"
extern "C" void winners(const B*file,const U*q,int count,int*out){
 int n=word(file),k=word(file+8);
 for(int i=0;i<count;i++,out+=6){
    RowReader s(file,n,k,q[2*i]),t(file,n,k,q[2*i+1]);
    out[2]=F;
    for(int j=0;j<k;j++){
       auto a=s.get(j),b=t.get(j+k);
       if(a.id!=b.id)continue;
       int u=a.hi+b.hi,w=u-a.lo-b.lo;
       if(u<out[2]){
          out[0]=j;out[1]=a.id;out[2]=u;out[3]=w;out[4]=1;out[5]=0;
       }else if(u==out[2]){
          ++out[4];out[5]+=(w!=out[3]);
       }
    }
    assert(out[2]<F);
 }
}

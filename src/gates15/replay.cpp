#include "local.cpp"
// Rebuild only accepted moves. Independently check every slot, direction and interval.
extern "C" void replay15(const B*base,const Raw15*pool,const int*g,const int*bias,const U*order,const double*trace,int mode,B*out,int verify){
 int n=word(base),k=word(base+8),G=(n+127)/128;
 for(int z=0;z<G;z++){
    int at=off(base,n,z),bits=word(base+at)&65535,bytes=off(base,n,z+1)-at;
    Block15 a{k,G,z,min(128,n-z*128),bits,bytes,pool,g,vector<int>(2*k)};
    auto r=trace+16*z;
    for(int j=0;j<2*k;j++){
       int h=j%k*8,x=0;
       for(int i=1;i<8&&g[h+i]>=0;i++)
          if(a.source(j,i).mean+bias[h+i]<a.source(j,x).mean+bias[h+x])x=i;
       assert(x==(base[at+2+6*j+4]&7));a.slots[j]=x;
    }
    assert(a.measure(base+at)==r[3]);
    int j=r[10+3*mode],slot=r[11+3*mode],used=bits;
    if(j>=0){
       assert(j%k>=8&&slot!=a.slots[j]);
       bool found=false;
       for(auto m:a.proposals(bias))if(m.j==j&&m.slot==slot&&m.margin==r[12+3*mode])found=true;
       assert(found);
       a.slots[j]=slot;a.write(out+at,used);
    }
    assert(used==r[8+mode]&&bits==r[2]&&a.measure(out+at)==r[4+mode]);
    if(verify)for(int row=0;row<a.len;row++){
       int v=order[128*z+row];Prefix decoded(out,n,k,v);
       assert(block(out,v)==z);
       for(int col=0;col<2*k;col++){
          auto item=decoded.get(col);int sid=a.slots[col];
          auto&original=a.source(col,sid);
          L y=L(original.data[row])*original.span;
          int lo=original.low+int((y+63)/64),hi=original.low+int((y+original.span+63)/64)-1;
          assert(item.id==sid&&item.lo<=lo&&item.hi>=hi);
       }
    }
 }
}

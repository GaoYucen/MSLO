from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import ctypes as ct,csv,sys,time,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
out=root/'results'
cities=['Berlin-Center','Birmingham-England','Philadelphia','Sydney','nyc']
I=ct.c_int;P=ct.c_void_p
lib=ct.CDLL(str(_native / 'lide-directed-bias.dylib'))
lib.select_cols.argtypes=[I]*4+[P]*4;lib.select_cols.restype=None
lib.step.argtypes=[I]*6+[P]*7;lib.step.restype=ct.c_double
lib.batch.argtypes=[P,P,I,P];lib.batch.restype=None
lib.stats.argtypes=[P,P,I,I,I,I,P];lib.stats.restype=None
def source(c):
 return [np.load(root/'inputs'/c/(n+'.npy'),mmap_mode='r') for n in ['train','valid','m']]
def args(*a):
 assert all(z.flags.c_contiguous for z in a)
 return [z.ctypes.data for z in a]
def bank(m,t):
 s,u,d=t[np.random.default_rng(202612).choice(len(t),16384,replace=False)].T
 x=np.stack([m[1,s],m[0,u]],axis=1)
 upper=np.ascontiguousarray(x[:,:,:8].sum(1).min(1),'i4')
 X=np.ascontiguousarray(x[:,:,8:].transpose(2,1,0),'i4')
 dist=np.ascontiguousarray(d,'i4')
 for quota in [0,4,8,16,24,-1]:
    e=np.zeros((24,2),'i4')
    lib.select_cols(len(d),len(X),len(e),quota,*args(X,dist,upper,e))
    e=np.vstack([np.repeat(np.arange(8,dtype='i4')[:,None],2,axis=1),8+e])
    mask=e[:,0]!=e[:,1];assert quota<0 or mask.sum()==quota
    g=np.full((32,8),-1,'i4');g[:,0]=e[:,0];g[mask,1]=e[mask,1]
    yield 'free' if quota<0 else f'q{quota}',g
def assign(z,g,b,bits=13):
 score=z[g[:,0]].astype('i4');tag=score.astype('u2')
 for i in range(1,8):
    ix=np.flatnonzero(g[:,i]>=0)
    if not len(ix):break
    v=z[g[ix,i]];s=v+b[ix,i,None,None]
    tag[ix]=np.where(s<score[ix],v+(i<<bits),tag[ix]);score[ix]=np.minimum(score[ix],s)
 return score,tag
def deploy(m,g,b,h,bits):
 z=m[::-1].transpose(2,0,1)//h
 assert z.max()<(1<<bits)
 return np.ascontiguousarray(assign(z,g,b,bits)[1].transpose(2,1,0))
def matrix(m,q,h):
 s,t=q[:,:2].T
 return np.ascontiguousarray(np.stack([m[1,s],m[0,t],m[1,t],m[0,s]],axis=1).transpose(2,1,0)//h,'i4')
def stats(tab,q,h,bits,mix):
 x=np.empty((len(q),4),'i4');od=np.ascontiguousarray(q[:,:2],'u4')
 lib.stats(*args(tab,od),len(q),h,bits,int(mix),x.ctypes.data)
 assert np.all((x[:,0]<=q[:,2])&(q[:,2]<=x[:,1]))
 return x.astype('i8')
def bw(q):return np.floor(np.log2(np.maximum(q,1))).astype(int)
def keys(x,step):
    l,u,a,b=x.T
    w=(u-l)//step;level=bw(u//step)
    # Relative width as log2 bucket, then 4x4 relative order gaps.
    coarse=level*16+np.clip(level-bw(w),0,15)
    fine=coarse*16+np.clip((bw(a)-bw(w)+4)//2,0,3)*4+np.clip((bw(b)-bw(w)+4)//2,0,3)
    return coarse,fine
def calibrate(idx,y,w,n,base):
    p=np.lexsort([y,idx]);i=idx[p];weight=w[p]
    prefix=weight.cumsum()
    start=np.flatnonzero(np.r_[True,i[1:]!=i[:-1]])
    end=np.r_[start[1:],len(i)]
    middle=np.searchsorted(prefix,(prefix[end-1]+np.r_[0.,prefix[end[:-1]-1]])*.5)
    median=y[p[np.minimum(middle,len(i)-1)]]
    ans=np.broadcast_to(base,n).copy()
    valid=(end-start)>=24
    ans[i[start[valid]]]=median[valid]
    return ans
def guard(x,d,h):
 l,u=x[:,:2].T
 w=np.minimum(u-l,l)
 i,j=keys(x,h);ok=w>0
 y=np.minimum((d[ok]-l[ok])/w[ok],1.);weight=w[ok]/d[ok]
 coarse=calibrate(i[ok],y,weight,18*16,0.5)
 return calibrate(j[ok],y,weight,18*256,np.repeat(coarse,16)).astype('f')
def predict63(x,lut,h):
 l,u=x[:,:2].T
 return l+np.minimum(u-l,l)*lut[keys(x,h)[1]]
def prepare(m,t,h,g):
 idx=np.random.default_rng(7541).choice(len(t),32768,replace=False)
 x=matrix(m,t[idx],h);d=np.ascontiguousarray(t[idx,2],'i4')
 a,tag=assign(x,g,np.zeros_like(g))
 return x,d,a,tag
def work(c):
 t,v,m=source(c);h=int(m.max())//8192+1
 print(c,'step',h,flush=True);start=time.perf_counter()
 with open(out/f'{c}_fit.csv','w') as f:
    w=csv.writer(f);w.writerow('city name epoch sources distinct changes bits h train_pct valid_pct upper_pct seconds'.split())
    def assess(name,g,b,epoch=0,mix=False,bits=13,changes=0):
       stride=int(m.max())//(1<<bits)+1
       tab=deploy(m,g,b,stride,bits)
       r=stats(tab,t,stride,bits,mix);u=stats(tab,v,stride,bits,mix)
       lut=guard(r,t[:,2],stride)
       loss=lambda x,q:100*np.mean(np.abs(predict63(x,lut,stride)-q[:,2])/q[:,2])
       row=[c,name,epoch,(g>=0).sum(),len(np.unique(g[g>=0])),changes,bits,stride,loss(r,t),loss(u,v),100*np.mean(u[:,1]/v[:,2]-1),time.perf_counter()-start]
       print(*row,flush=True);w.writerow(row);f.flush()
       np.savez(out/f'{c}_{name}_{epoch}.npz',g=g,b=b,h=stride,bits=bits,mix=mix,lut=lut)
       return lut
    for name,g in bank(m,t):
       b=np.zeros_like(g);p0=assess(name,g,b)
       if name=='q0':assess('point16',g,b,bits=16)
    assess('mixed',g,b,mix=True);assess('mixed15',g,b,mix=True,bits=15)
    g0=g.copy()
    for mode,name in enumerate(['zero','mre','upper']):
       g=g0.copy();b=np.zeros_like(g)
       x,d,a,tag=prepare(m,t,h,g);p=p0
       for epoch in range(1,7):
          cnt=0
          for j in range(8,32):
             r=int((g[j]>=0).sum());z=np.empty(2,'i4')
             gain=lib.step(len(d),len(x),h,j,r,mode,*args(x,d,p,g[j],a,tag,z))
             if z[0]>=0:
                assert gain>0
                g[j,r],b[j,r]=z;cnt+=1
          aa,tt=assign(x,g,b);np.testing.assert_array_equal(aa,a);np.testing.assert_array_equal(tt,tag)
          p=assess(name,g,b,epoch,changes=cnt)
          if not cnt:break
if __name__=='__main__':
 for c in sys.argv[1:] or cities:work(c)

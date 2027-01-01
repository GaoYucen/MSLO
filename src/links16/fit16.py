from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import sys
sys.path.insert(0,'gates15')
from test15 import *
here16=Path('links16')
lib=ct.CDLL(str(_native / 'lide-links16.dylib'))
learn16=lib.learn16;learn16.argtypes=[P,P,I]+[P]*4+[I]+[P]*3+[I];learn16.restype=I
apply16=lib.apply16;apply16.argtypes=[P,P,I,P,P];apply16.restype=None
def identifiers(s):
 p=Path('block_learning/ids.npy') if s.name=='CT' else s.home/'ids.npy'
 ids=np.load(p)[:640];assert len(set(ids))==640
 return ids
def matrix(s,g,ex,verify):
 ids=identifiers(s)
 ix=np.flatnonzero(g.ravel()>=0);v=ids[g.ravel()[ix]]
 vertices,idx=np.unique(v,return_inverse=True)
 od=np.ascontiguousarray(np.stack(np.meshgrid(vertices,vertices,indexing='ij'),-1).reshape(-1,2),'u4')
 q=labels(ex,od)
 if verify:ex.check(q,True)
 d=q[:,2].reshape(len(vertices),-1);assert not d.diagonal().any() and d.max()<2**26
 table=np.full((768,768),-1,'i4');table[np.ix_(ix,ix)]=d[np.ix_(idx,idx)]
 return table
def attach(v,D,e):
 b=v.copy();assert not b[16400:18448].any() and len(e)<=340
 b[16400:16404].view('u4')[0]=len(e)
 x,y=np.divmod(e.astype('u8'),768);z=D[x,y];assert z.min()>=0 and z.max()<2**26
 b[16404:16404+6*len(e)]=(x+(y<<10)+(z.astype('u8')<<20)).view('u1').reshape(-1,8)[:,:6].flatten()
 return b
def project(b,q,y,r):
 od=np.ascontiguousarray(q[:,:2],'u4')
 w=np.empty((len(q),2),'i4');p=np.empty(len(q),'d')
 apply16(*args(b,od),len(q),*args(w,p))
 l,u=w.T;d=q[:,2];assert ((l>=r[:,0])&(u<=r[:,1])&(l<=d)&(d<=u)).all()
 np.testing.assert_array_equal(p,np.clip(y,l,u))
 np.testing.assert_allclose(abs(p-d)+abs(p-y),abs(y-d),atol=1.e-8)
 return p,w
def fit(g):
 s=make(g);ex=Exact(s);v,t,groups,_,_=setup(s);D=matrix(s,groups,ex,True);ex.close()
 print(g,len(t),groups.shape,len(np.unique(groups[groups>=0])),flush=True)
 _,r,y=get(v,s.q);n=len(s.T);od=np.ascontiguousarray(s.T[:,:2],'u4')
 d=np.ascontiguousarray(s.T[:,2],'i4');R=r.astype('i4')
 e=np.empty(340,'i4');gain=np.empty(340,'d');allw=np.empty((n,2),'i4');tic=now()
 cnt=learn16(*args(v,od),n,*args(D,d,R,y),len(e),*args(e,gain,allw),0)
 sec=now()-tic
 assert cnt and (np.diff(gain[:cnt])<=1.e-12).all()
 trainAll=100*(abs(np.clip(y[:n],*allw.T)/d-1)).mean()
 f=here16/g;rec=dict(base=digest(v),matrix=digest(D),seconds=sec,all_train=trainAll,arms={})
 print(g,cnt,'seconds',sec,'unlimited train',trainAll,flush=True)
 for cap in [0,16,64,128,340]:
    m=min(cnt,cap);a=v if m==0 else attach(v,D,e[:m]);p,w=project(a,s.q,y,r)
    loss=100*abs(p/s.q[:,2]-1);train=loss[:n].mean();valid=loss[n:].mean()
    testrow=dict(m=m,train=train,valid=valid,changed=int((y[n:]!=p[n:]).sum()),sha=digest(a))
    rec['arms'][str(cap)]=testrow
    np.testing.assert_allclose(rec['arms']['0']['train']-train,100*gain[:m].sum()/n,atol=1.e-11)
    print(g,cap,train,valid,testrow['changed'],flush=True)
 np.savez(f/'edges.npz',edges=e[:cnt],gain=gain[:cnt])
 save(f/'fit.json',rec)
if __name__=='__main__':
 assert lock15()==read(out15/'lock.json')
 for g in sys.argv[1:]:fit(g)

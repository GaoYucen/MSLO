from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from train17 import *
native17=ct.CDLL(str(_native / 'lide-field17.dylib'))
for fn in (native17.base17,native17.upper17,native17.four17):
 fn.argtypes=[P,P,I,P,P,P];fn.restype=None
info17=native17.info17;info17.argtypes=[P,P,I,P];info17.restype=None
choose17=native17.choose17;choose17.argtypes=[P,I,I,P,P,P,P,I,I,P,P];choose17.restype=I
modes17=['risk','width','paths','tightpaths','four']
def compact(s,a,t,D=None,e=None):
 m=0 if e is None else len(e)
 head=16+t.nbytes+6*m
 assert head<=18448 and t.itemsize==8
 b=np.empty(len(a)-18448+head,'u1')
 b[:16]=a[:16];b[4:8].view('u2')[:]=[len(t),m]
 b[16:16+t.nbytes]=t.view('u1')
 if m:
    b[16+t.nbytes:head]=attach(a,D,e)[16404:16404+6*m]
 b[head:]=a[18448:]
 idx=head+3*s.n;offsets=b[idx:idx+4*(s.N+1)].view('u4');offsets-=18448-head
 assert offsets[0]==idx+4*(s.N+1) and offsets[-1]+8==len(b) and len(b)<=14*s.n
 return b
def run17(a,q,four=False):
 od=np.ascontiguousarray(q[:,:2],'u4');w=np.empty((len(q),2),'i4');p=np.empty(len(q),'d')
 fn=native17.upper17 if a[6:8].view('u2')[0] else native17.base17
 if four:fn=native17.four17
 fn(*args(a,od),len(q),None,*args(w,p))
 l,u=w.T;d=q[:,2]
 assert ((l<=d)&(d<=u)&(l<=p)&(p<=u)).all()
 return p,w
def origin(s,chosen,budget,verify):
 path=s.dst/(chosen['key']+'.npz');ts=2*chosen['leaves']-1
 cap=14*s.n+18448-(16+ts*8+6*budget)
 g,b,a,st=entry(s,path,cap,verify)
 return g,a,st
def table(s,chosen,budget):
 g,a,h=origin(s,chosen,budget,True);n=2*chosen['leaves']-1
 x,r,_=get(a,s.q)
 t=next(t for t in tree.train(x[:len(s.T)],r[:len(s.T)],s.T[:,2],24) if len(t)==n)
 a=pack(a,t);b=compact(s,a,t)
 p,w=run17(b,s.q)
 np.testing.assert_array_equal(w,r)
 np.testing.assert_array_equal(p,get(a,s.q)[2])
 np.save(s.dst/f'tree{budget}.npy',t)
 rec=dict(sha=digest(b),size=len(b),tree=len(t),bits=int(h[5]),valid=float(100*abs(p[len(s.T):]/s.V[:,2]-1).mean()))
 print(s.name,budget,rec,flush=True)
 return g,a,t,b,p,w,rec
def facts(s,g,ex,b):
 n=len(s.T);k=len(g);data=np.empty((n,2,k,3),'i4')
 od=np.ascontiguousarray(s.T[:,:2],'u4')
 info17(*args(b,od),n,data.ctypes.data)
 ids=identifiers(s);src=g.ravel()[data[:,:,:,0]];assert src.min()>=0
 # Gather exact endpoint-to-landmark values from CH before any quantization.
 lib17=ct.CDLL(str(_native / 'lide-transferscd.dylib'))
 fn=lib17.distances;fn.argtypes=[P,I,P];fn.restype=None
 lib17.init.argtypes=[ct.c_char_p];lib17.init.restype=P
 lib17.release.argtypes=[P];lib17.release.restype=None
 ch=lib17.init(bytes(s.home/'CH.bin'))
 order=np.argsort(src.ravel(),kind='stable');z=np.r_[0,np.cumsum(np.bincount(src.ravel(),minlength=640))]
 dist=np.empty((2,s.n),'u4');target=data.reshape(-1,3)
 for i in np.flatnonzero(np.diff(z)):
    f=order[z[i]:z[i+1]];pairs=f//k
    fn(ch,int(ids[i]),dist.ctypes.data)
    target[f,2]=dist[1-pairs%2,od.ravel()[pairs]]
 lib17.release(ch)
 assert ((target[:,2]>=0)&(target[:,2]<=target[:,1])).all()
 ix=np.arange(0,len(target),max(1,len(target)//4000));p=ix//k;land=ids[src.ravel()[ix]];ep=od.ravel()[p]
 od2=np.ascontiguousarray(np.where((p%2)[:,None]==0,np.c_[ep,land],np.c_[land,ep]),'u4')
 np.testing.assert_array_equal(labels(ex,od2)[:,2],target[ix,2])
 return data
def fit17(g):
 s=source(g);start=now();f=s.dst;chosen=choose(s);print('chosen',chosen['key'],chosen['valid'],flush=True)
 _,_,_,_,_,_,full=table(s,chosen,0)
 grp,a,t,b,p,w,base=table(s,chosen,340)
 ex=Exact(s);D=matrix(s,grp,ex,True);n=len(s.T)
 ex.check(s.q,True);d=np.ascontiguousarray(s.T[:,2],'i4');od=np.ascontiguousarray(s.T[:,:2],'u4')
 data=facts(s,grp,ex,b)
 meta=ex.meta();ex.close()
 rec=dict(chosen=chosen,full=full,base=base,matrix=digest(D),exact=meta,arms={})
 print('exact facts',now()-start,flush=True)
 for m,name in enumerate(modes17):
    e=np.empty(340,'i4');gain=np.empty(340,'d');tic=now()
    if m==4:
       allw=np.zeros((n,2),'i4')
       count=learn16(*args(a,od),n,*args(D,d,w,p),340,*args(e,gain,allw),0)
    else:count=choose17(data.ctypes.data,len(grp),n,*args(D,d,w,p),m,340,*args(e,gain))
    took=now()-tic;e=e[:count];gain=gain[:count]
    assert count and len(set(e))==count and np.all(np.diff(gain)<=1.e-10)
    np.savez(f/(name+'.npz'),edges=e,gain=gain)
    if m==4:
       v=compact(s,a,t,D,e);y,r=run17(v,s.q,True)
       ref,check=project(attach(a,D,e),s.q,p,w)
       np.testing.assert_array_equal(ref,y);np.testing.assert_array_equal(check,r)
    else:
       v=compact(s,a,t,D,e);y,r=run17(v,s.q)
       _,check=project(attach(a,D,e),s.q,p,w)
       np.testing.assert_array_equal(check[:,1],r[:,1]);np.testing.assert_array_equal(y,np.minimum(p,check[:,1]))
    assert (abs(y-s.q[:,2])<=abs(p-s.q[:,2])).all()
    if m in (0,4):np.testing.assert_allclose(gain.sum(),(abs(y[:n]-p[:n])/d).sum())
    if m==1:np.testing.assert_allclose(gain.sum(),((w[:n,1]-r[:n,1])/d).sum())
    z=dict(count=count,sha=digest(v),size=len(v),seconds=took,value=gain.sum(),valid=float(100*abs(y[n:]/s.V[:,2]-1).mean()))
    rec['arms'][name]=z
    print(g,name,z,flush=True)
 save(f/'model.json',rec)
if __name__=='__main__':fit17(sys.argv[1])

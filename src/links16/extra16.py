from fit16 import *
fast=lib.fast16;fast.argtypes=[P,P,I,P,P,P];fast.restype=None
def calc(b,q):
 od=np.ascontiguousarray(q[:,:2],'u4');p=np.empty(len(q),'d');w=np.empty((len(q),2),'i4')
 fast(*args(b,od),len(q),None,*args(w,p))
 return p,w
def scales(y,w,d):
 # Integrate slope changes at the truth and at the far boundary for each movable query.
 l,u=w.T;step=np.clip(y,l,u)-y
 result=[]
 for sign in (1,-1):
    active=sign*step>0
    b=step[active];p=y[active];t=d[active];end=(u if sign==1 else l)[active]
    rate=abs(b)/t;root=(t-p)/b;stop=(end-p)/b
    assert (root>=1).all() and (stop>=root).all()
    event=np.r_[root,stop];jump=np.r_[2*rate,-rate];order=np.argsort(event)
    grid=1+np.arange(16385)/16384.
    idx=np.searchsorted(event[order],grid,side='right')
    loss=(1-grid)*rate.sum()+grid*np.r_[0.,np.cumsum(jump[order])][idx]-np.r_[0.,np.cumsum((jump*event)[order])][idx]
    result.append(int(loss.argmin()))
 return result
def update(g):
 s=make(g);f=here16/g;ex=Exact(s);v,t,groups,_,_=setup(s);D=matrix(s,groups,ex,False);ex.close()
 rec=read(f/'fit.json');assert digest(D)==rec['matrix'] and digest(v)==rec['base']
 _,r,y=get(v,s.q);n=len(s.T);od=np.ascontiguousarray(s.T[:,:2],'u4')
 d=np.ascontiguousarray(s.T[:,2],'i4');R=r.astype('i4')
 e=np.empty(340,'i4');gain=np.empty(340,'d');allw=np.empty((n,2),'i4');res={}
 for mode in [0,1]:
    tic=now();cnt=learn16(*args(v,od),n,*args(D,d,R,y),len(e),*args(e,gain,allw),mode)
    print(g,mode,'search',now()-tic,cnt,flush=True);assert cnt==340
    if mode==0:
       with np.load(f/'edges.npz') as z:
          np.testing.assert_array_equal(e,z['edges']);np.testing.assert_array_equal(gain,z['gain'])
    else:np.savez(f/'width.npz',edges=e,gain=gain)
    a=attach(v,D,e);p,w=project(a,s.q,y,r)
    pred,lim=calc(a,s.q)
    np.testing.assert_array_equal(pred,p);np.testing.assert_array_equal(lim,w)
    if mode==1:
       diff=r[:n,1]-r[:n,0]-w[:n,1]+w[:n,0]
       np.testing.assert_allclose(gain.sum(),(diff/d).sum())
    alpha=[0,0] if mode else scales(y[:n],w[:n],d)
    a[18444:18448].view('u2')[:]=alpha
    pred,lim=calc(a,s.q)
    assert (abs(pred-s.q[:,2])<=abs(y-s.q[:,2])+1.e-8).all()
    loss=100*abs(pred/s.q[:,2]-1)
    if mode==0:assert loss[:n].mean()<=rec['arms']['340']['train']+1.e-10
    z=dict(alpha=alpha,train=loss[:n].mean(),valid=loss[n:].mean(),sha=digest(a))
    res['width' if mode else 'extend']=z;print(g,z,flush=True)
 save(f/'extra.json',res)
if __name__=='__main__':
 for g in sys.argv[1:]:update(g)

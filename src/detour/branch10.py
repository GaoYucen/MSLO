from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from freeze10 import *
libB=ct.CDLL(str(_native / 'lide-branches.dylib'))
call=libB.branches
call.argtypes=[P,P,I,P,P,P];call.restype=None
def packed(a,p):
 b=tree.packed(a,p);b[12:16].view('u4')[:]=0x42444353
 return b
def prep(a,q):
 od=np.ascontiguousarray(q[:,:2],'u4')
 x=np.empty((len(q),24),'f');w=np.empty((len(q),4),'i4')
 call(*args(a,od),len(q),*args(x,w),None)
 np.testing.assert_array_equal(x,tree.get(a,q))
 np.testing.assert_array_equal(w[:,2].astype('f'),x[:,11])
 return x,w
def which(x,t):
 idx=np.zeros(len(x),'i4')
 for _ in range(20):
    node=t[idx];active=np.flatnonzero(node['child'])
    if not len(active):return idx
    z=node[active];idx[active]=z['child']+(x[active,z['f']]>z['v'])
 raise AssertionError('depth')
def endpoints(w):
 l,u,q,h=w.astype('d').T;t=np.minimum(u,l+l)
 return [(l,t),(np.clip(u-q,l,t),t),(l,np.clip(u-q*.5,l,t)),(l,np.minimum(t,l+h)),(np.minimum(t,l+h*.5),t)]
def estimate(x,w,p):
 leaf=p[which(x,p)]
 y=np.full(len(x),np.nan)
 for k,(a,b) in enumerate(endpoints(w)):
    mask=leaf['f']==k
    y[mask]=a[mask]+(b[mask]-a[mask])*leaf['v'][mask]
 return y
def verify(a,x,w,p,q):
 y=estimate(x,w,p)
 l,u=w[:,:2].T
 assert ((y>=l)&(y<=u)&(y<=2*l)).all()
 z=np.empty(len(y),'d');od=np.ascontiguousarray(q[:,:2],'u4')
 b=packed(a,p);call(*args(b,od),len(q),None,None,z.ctypes.data)
 np.testing.assert_array_equal(z,y)
 return y
def fit_subsets(x,w,d,p):
 leaf=which(x,p)
 init=np.flatnonzero(p['child']==0);counts=np.bincount(leaf,minlength=len(p))
 assert np.array_equal(init,np.flatnonzero(counts>0))
 risk=np.zeros((len(p),5));coef=np.zeros_like(risk,dtype='f')
 for k,(a,b) in enumerate(endpoints(w)):
    gap=b-a;wt=gap/d
    target=np.divide(np.clip(d-a,0,gap),gap,out=np.zeros_like(a),where=gap>0)
    order=np.lexsort((target,leaf))
    for j,ix in zip(init,np.split(order,counts[init].cumsum()[:-1])):
       coef[j,k]=tree.median(target[ix],wt[ix]) if k else p['v'][j]
    err=abs((a+gap*coef[leaf,k])/d-1)
    risk[:,k]=np.bincount(leaf,weights=err,minlength=len(p))
 for name,choices in [('high',[0,1,2]),('low',[0,3,4]),('both',[0,1,2,3,4])]:
    z=p.copy();best=np.array(choices)[risk[init][:,choices].argmin(1)]
    z['f'][init]=best;z['v'][init]=coef[init,best]
    assert (risk[init,best]<=risk[init,0]).all()
    yield name,z,dict(count=np.bincount(best,minlength=5).tolist(),use=np.bincount(z['f'][leaf],minlength=5).tolist(),before=risk[:,0].sum()/len(d)*100,after=risk[init,best].sum()/len(d)*100)
def train(s):
 f=out/s.name
 z=read(f/'frozen.json');res={}
 for m in ['legacy','protect']:
    a,p,b=load(s,z[m],base_for(m));x,w=prep(a,s.q);n=len(s.T)
    np.testing.assert_array_equal(estimate(x,w,p),tree.run(b,s.q))
    np.testing.assert_array_equal(w[:,:2],tree.facts(s,a,s.q)[0][:,:2])
    for typ,t,stats in fit_subsets(x[:n],w[:n],s.T[:,2],p):
       name=m+'_'+typ
       y=verify(a,x,w,t,s.q)
       tr,va=[100*abs(v/d[:,2]-1).mean() for v,d in zip([y[:n],y[n:]],[s.T,s.V])]
       assert abs(tr-stats['after'])<1e-10
       np.save(f/(name+'.npy'),t)
       res[name]=dict(**stats,valid=va,sha=digest(packed(a,t)),table=z[m]['sha'])
       print(s.name,name,z[m]['valid'],va,stats['use'],flush=True)
 save(f/'branches.json',res)
if __name__=='__main__':train(graph(sys.argv[1]))

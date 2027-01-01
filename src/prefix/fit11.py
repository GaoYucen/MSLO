from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import sys
sys.path[:0]=['detour','joint']
from freeze10 import *
directory=Path('prefix')
cx=ct.CDLL(str(_native / 'lide-prefix.dylib'))
cx.shrink.argtypes=[P,P,P,I,I,I,P,P,I];cx.shrink.restype=I
cx.queryprefix.argtypes=[P,P,I,P,P,P];cx.queryprefix.restype=None
modes=['flat','span','active']
def pack(a,p):
 b=a.copy();b[16:18448]=0;b[16:16+p.nbytes]=p.view('u1');return b
def compress11(s,old,mode,budget,verify):
 o=np.zeros(s.n*budget,'u1');hist=np.zeros(7,'u8')
 d=np.ascontiguousarray(s.T[:,2],'i4');od=np.ascontiguousarray(s.T[:,:2],'u4')
 size=cx.shrink(*args(old,od,d),len(d),modes.index(mode),len(o),*args(o,hist),int(verify))
 assert 0<size<=len(o)
 return o[:size],hist.tolist()
def get(a,q):
 od=np.ascontiguousarray(q[:,:2],'u4')
 x=np.empty((len(q),24),'f');r=np.empty((len(q),2),'i4');y=np.empty(len(q),'d')
 cx.queryprefix(*args(a,od),len(q),*args(x,r,y))
 l,u=r.T;d=q[:,2]
 assert ((l>=1)&(l<=d)&(d<=u)&(y>=l)&(y<=u)&(y<=2*l)).all()
 return x,r.astype('i8'),y
def refit(s,a):
 x,r,_=get(a,s.q);l,u=r[len(s.T):].T
 grid=[];best=np.inf
 for t in tree.train(x[:len(s.T)],r[:len(s.T)],s.T[:,2],24):
    p=l+np.minimum(l,u-l)*tree.apply(x[len(s.T):],t).astype('d')
    e=float(100*abs(p/s.V[:,2]-1).mean());grid.append([(len(t)+1)//2,e])
    if e<best:best=e;keep=t
 b=pack(a,keep);l,u=r.T
 y=get(b,s.q)[2];np.testing.assert_array_equal(y,l+np.minimum(u-l,l)*tree.apply(x,keep).astype('d'))
 assert abs(best-100*abs(y[len(s.T):]/s.V[:,2]-1).mean())<1e-10
 return keep,b,dict(valid=best,sha=digest(b),leaves=(len(keep)+1)//2,grid=grid)
def original(s):
 r=read(folder/s.name/'frozen.json')['legacy']
 return load(s,r)[2],r
def prepare(s):
 f=directory/s.name
 a,prior=original(s)
 records={}
 for budget in [14,18]:
    for mode in modes:
       name=f'{mode}{budget}'
       t=now();b,h=compress11(s,a,mode,budget,True);sec=now()-t
       p,c,z=refit(s,b)
       np.save(f/(name+'.npy'),p)
       r=records[name]=dict(**z,budget=budget,mode=mode,hist=h,size=len(c),source=prior['sha'],compress_verify=sec,elapsed=now()-t)
       save(f/(name+'.json'),r)
       print(s.name,name,len(c),round(z['valid'],6),h,round(now()-t,2),flush=True)
    assert len({r['size'] for r in records.values() if r['budget']==budget})==1
 save(f/'frozen.json',records)
if __name__=='__main__':prepare(graph(sys.argv[1]))

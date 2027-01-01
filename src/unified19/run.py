import sys
sys.path.insert(0,'field17')
from fit17 import *
out=Path('unified19')
def context(g):
 s=source(g) if g in ['LU','NH'] else make(g)
 ex=Exact(s)
 rng=np.random.default_rng(704921)
 a=rng.integers(s.n,size=(120000,2))
 def keys(z):
  x,y=z[:,:2].astype('i8').T
  return np.minimum(x,y)*s.n+np.maximum(x,y)
 past=np.vstack([s.T,s.V,np.load(s.home/'test.npy')])
 a=a[(a[:,0]!=a[:,1])&~np.isin(keys(a),keys(past))]
 a=np.ascontiguousarray(a[np.sort(np.unique(keys(a),return_index=True)[1])[:100000]],'u4')
 assert len(a)==100000
 q=labels(ex,a);assert q[:,2].min()>0
 return s,ex,q
def main(g):
 s,ex,q=context(g);ex.check(q);print(g,digest(q))
 home=s.dst if g not in ['CT','DE'] else Path('joint')/g
 rec=[]
 for src in sorted(home.glob('legacy_*_?.npz')):
  grp,b,a,h=entry(s,src,14*s.n)
  t,v,z=refit(s,a)
  rec.append((z['valid'],len(v),src.stem,len(t)))
  print(g,rec[-1])
 assert len(rec)==14
 val,size,name,nodes=min(rec);s.dst=home
 results=[]
 for m in [0,340]:
  grp,a,h=origin(s,dict(key=name,leaves=(nodes+1)//2),m,True)
  x,r,_=get(a,s.T);n=len(x)
  if m:
   D=matrix(s,grp,ex,False)
   data=np.empty((n,2,len(grp),3),'i4');od=np.ascontiguousarray(s.T[:,:2],'u4')
   info17(*args(compact(s,a,np.zeros(nodes,dtype=tree.dtype)),od),n,data.ctypes.data)
  for seed in (42,99,1234):
   idx=np.random.default_rng(seed).integers(n,size=n)
   d=np.ascontiguousarray(s.T[idx,2],'i4')
   t=next(t for t in tree.train(x[idx],r[idx],d,24) if len(t)==nodes)
   b=compact(s,a,t)
   if m:
    p,w=run17(b,s.T[idx]);e=np.empty(m,'i4');gain=np.empty(m,'d')
    facts19=np.ascontiguousarray(data[idx])
    count=choose17(facts19.ctypes.data,len(grp),n,*args(D,d,w,p),0,m,*args(e,gain))
    assert count>0
    b=compact(s,a,t,D,e[:count])
   pred,bd=run17(b,q)
   times=[]
   for j in range(5):
    st=now();run17(b,q);times.append((now()-st)*10)
   err=100*abs(pred/q[:,2]-1)
   results.append(dict(seed=seed,method='risk' if m else 'full',bytes=len(b),mre=err.mean(),p99=np.quantile(err,.99),us=np.median(times),sha=digest(b)))
   print(g,results[-1])
 ex.close()
 save(out/(g+'.json'),dict(graph=g,n=s.n,query=digest(q),grid=rec,chosen=name,results=results))
if __name__=='__main__':main(sys.argv[1])

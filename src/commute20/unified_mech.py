from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from build_cost import *
from statistics import NormalDist
same=ct.CDLL(str(_native / 'lide-same14.dylib')).same14
same.argtypes=trie.encode13.argtypes;same.restype=I
def study(g):
 s,ex,q=check(g);u=read(out/(g+'.json'));n=len(s.T)
 rec=dict(query=digest(q));d=np.ascontiguousarray(s.T[:,2],'i4')
 def err(y):return 100*np.abs(y/q[:,2]-1)
 def report(k,y,b):
  z=err(y);rec[k]=dict(mre=z.mean(),p99=np.quantile(z,.99),maximum=z.max(),size=len(b),sha=digest(b))
  print(g,k,z.mean(),flush=True)
 def fit(a,nodes,rng,c=1):
  x,r,_=get(a,s.T)
  # train uses min(high-low,low); explicit gap override for relaxed caps
  return next(t for t in tree.train(x[rng],r[rng],d[rng],24,c) if len(t)==nodes)
 idx=np.random.default_rng(42).integers(n,size=n)
 old=s.dst
 _,k,nn=min(read(out/(g+'_single.json'))['grid'])
 s.dst=out/g
 _,a,_=origin(s,dict(key=f'single{k}',leaves=(nn+1)//2),0,False)
 b=serialize(14,s,a,fit(a,nn,idx));y,_=run17(b,q);report('Single',y,b)
 assert digest(b)==read(out/(g+'_single.json'))['results'][0]['sha']
 np.save(work/(g+'Single.npy'),y)
 s.dst=Path('joint')/g if g in ['CT','DE'] else old
 nodes=min(u['grid'])[-1];key=dict(key=u['chosen'],leaves=(nodes+1)//2)
 grp,a,_=origin(s,key,0,False)
 b=serialize(14,s,a,fit(a,nodes,idx));y,_=run17(b,q);report('Precision',y,b)
 assert digest(b)==u['results'][0]['sha']
 b.tofile(work/(g+'Precision.bin'));np.save(work/(g+'Precision.npy'),y)
 start=now()
 grp,a,_=origin(s,key,340,False);D=matrix(s,grp,ex,False)
 t=fit(a,nodes,idx);b=serialize(14,s,a,t);p,w=run17(b,s.T[idx])
 data=np.empty((n,2,len(grp),3),'i4');od=np.ascontiguousarray(s.T[idx,:2],'u4')
 info17(*args(b,od),n,data.ctypes.data)
 e=np.empty(340,'i4');gain=np.empty(340,'d');dd=d[idx]
 def choose(m):
  count=choose17(data.ctypes.data,len(grp),n,*args(D,dd,w,p),m,340,*args(e,gain))
  return e[:count].copy()
 edges=choose(0);full=serialize(14,s,a,t,D,edges)
 rec['refit']=[now()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]
 assert digest(full)==u['results'][3]['sha']
 base,bd=run17(b,q);report('Base',base,b)
 for m in [16,64,128,340]:
  v=serialize(14,s,a,t,D,edges[:m]);y,_=run17(v,q);report(str(m),y,v)
 np.save(work/(g+'Oracle.npy'),y)
 z=err(y);floor=100*np.maximum(0,1-2*bd[:,0]/q[:,2])
 f=dict(query=digest(q),count=int((floor>0).sum()),worst=int((floor[np.argsort(z)[-1000:]]>0).sum()),mean=floor.mean(),fraction=100*floor.mean()/z.mean(),p99=np.quantile(floor,.99),caps={})
 if g in ('CT','SYD','LU'):
  X,R,_=get(a,q);L,U=R.T
  for c in [1,2,4,1e9]:
   tt=fit(a,nodes,idx,c);v=serialize(14,s,a,tt,D,edges)
   _,limits=run17(v,q)
   pred=np.minimum(limits[:,1],L+tree.apply(X,tt).astype('d')*np.minimum(U-L,c*L))
   if c==1:np.testing.assert_allclose(pred,y)
   zz=err(pred);f['caps'][str(c)]=[zz.mean(),np.quantile(zz,.99),zz.max()]
 save(dest/(g+'_floor.json'),f)
 _,ii=np.unique(q[:,0],return_inverse=True)
 def compare(k,v):
  y,_=run17(v,q,k=='Four');report(k,y,v);diff=z-err(y)
  h=np.bincount(ii,weights=diff-diff.mean());margin=NormalDist().inv_cdf(1-.025/21)*np.std(h,ddof=1)*np.sqrt(len(h))/len(z)
  rec[k]['ci']=[diff.mean()-margin,diff.mean()+margin]
 compare('Precision',np.fromfile(work/(g+'Precision.bin'),'u1'))
 compare('Slack',serialize(14,s,a,t,D,choose(1)))
 data=np.ascontiguousarray(facts(s,grp,ex,b)[idx]);ex.close()
 compare('Coverage',serialize(14,s,a,t,D,choose(2)))
 allw=np.zeros((n,2),'i4')
 count=learn16(*args(a,od),n,*args(D,dd,w,p),340,*args(e,gain,allw),0)
 compare('Four',serialize(14,s,a,t,D,e[:count]))
 path=s.dst/(key['key']+'.npz')
 raw=s.deploy(grp,np.load(path)['b'],np.zeros(4608,'f'),False)
 cap=14*s.n+18448-16-8*nodes
 for mode in ['flat','active','span','same']:
  o=np.zeros(cap,'u1');hist=np.zeros(7,'u8')
  size=cx.shrink(*args(raw,np.ascontiguousarray(s.T[:,:2],'u4'),d),n,modes.index(mode if mode!='same' else 'span'),cap,*args(o,hist),0)
  assert 0<size<=cap
  if mode=='same':
   prior,_=compress11(s,raw,'span',14,False);stats=np.zeros(16,'d')
   o.fill(0);size=same(*args(raw,prior),cap,1,*args(o,stats),0)
  v=serialize(14,s,o[:size],fit(o[:size],nodes,idx));report(mode,run17(v,q)[0],v)
 save(dest/(g+'_mech.json'),rec)
if __name__=='__main__':study(sys.argv[1])

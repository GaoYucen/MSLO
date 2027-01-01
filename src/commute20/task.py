from build import *
from exact12 import mc,hub
import pandas as pd
from scipy.spatial import cKDTree
from hashlib import sha256
orig=Path.home().joinpath('research/distance/research_validation/multi_source/commute20')
def xyz(ll):
 a,b=np.deg2rad(ll.astype('d')).T
 return np.column_stack((np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)))
def prepare(g):
 s=source(g) if g=='NH' else make(g)
 st=g.lower()
 f=orig/(st+'_xwalk.csv.gz');o=orig/(st+'_od_main_JT00_2022.csv.gz')
 x=pd.read_csv(f,usecols=['tabblk2020','trct','blklatdd','blklondd']).set_index('tabblk2020')
 links=pd.read_csv(o,usecols=['h_geocode','w_geocode','S000'])
 assert x.index.is_unique
 ll=np.fromfile(s.home/'cch-coordinates.bin','f').reshape(2,s.n).T
 dist,v=cKDTree(xyz(ll)).query(xyz(x[['blklatdd','blklondd']].values))
 dist=12742000*np.arcsin(dist/2)
 h,w=(x.index.get_indexer(links[c]) for c in ('h_geocode','w_geocode'))
 assert min(h.min(),w.min())>=0
 ok=(dist[h]<=1000)&(dist[w]<=1000)
 h,w=h[ok],w[ok];wt=links.S000.values[ok]
 tr,tid=np.unique(x.trct.values[h],return_inverse=True)
 od=np.ascontiguousarray(np.c_[v[h],v[w]],'u4')
 diff=od[:,0]!=od[:,1]
 meta=dict(n=s.n,xwalk=sha256(f.read_bytes()).hexdigest(),od=sha256(o.read_bytes()).hexdigest(),total_jobs=int(links.S000.sum()),total_rows=len(links),jobs=int(wt.sum()),rows=len(wt),self_jobs=int(wt[~diff].sum()),queries=int(diff.sum()),tracts=len(tr),homes=len(np.unique(od[:,0])),works=len(np.unique(od[:,1])))
 print(g,meta,flush=True)
 save(here20/(g+'_links.json'),meta)
 np.savez(work/(g+'.npz'),od=od[diff],wt=wt[diff],tid=tid[diff],a=len(tr),tr=tr)
def study(g,rounds=5):
 exact12.exp=Path("external12")
 s,ex,q=context(g);model=np.fromfile(work/(g+'.bin'),'u1')
 assert digest(model)==read(out/(g+'.json'))['results'][3]['sha']
 f=np.load(work/(g+'.npz'));od,wt,tid=f['od'],f['wt'],f['tid']
 n=len(od);a=int(f['a']);k=(a+9)//10;den=read(here20/(g+'_links.json'))['jobs']
 truth=np.empty(n,'u4');p=np.empty(n,'d');bounds=np.empty((n,2),'i4')
 def exact(z):
  y=np.empty(len(z),'u4');mc.query(ex.tmp,*args(ex.z,z),len(z),y.ctypes.data);return y
 def hhl():
  hub(*args(ex.h,od),n,truth.ctypes.data);return truth
 def predict(cert=False):
  native17.upper17(*args(model,od),n,None,bounds.ctypes.data if cert else None,p.ctypes.data);return p
 def count(flag):
  return np.bincount(tid,weights=wt*flag,minlength=a)
 def rank(c):
  return np.argsort(-c,kind='stable')[:k]
 hhl();predict(True)
 l,u=bounds.T
 assert np.all((l<=truth)&(truth<=u)&(l<=p)&(p<=u))
 ll=np.fromfile(s.home/'cch-coordinates.bin','f').reshape(2,s.n).T
 def chord(z):
  return np.linalg.norm(xyz(ll[z[:,0]])-xyz(ll[z[:,1]]),axis=1)
 scale=float(np.median(s.T[:,2]/np.maximum(1.e-12,chord(s.T))))
 geo=scale*chord(od)
 res=dict(k=k,bytes=dict(Oracle=len(model),CH=len(ex.z),HHL=ex.h.nbytes),speed_kmh=6371000*3600/scale,tests={})
 for mins in (15,30,45,60):
  threshold=60000*mins
  flag=truth>=threshold;c=count(flag);top=rank(c);mass=c[top].sum()
  test=dict(long=int(c.sum()),opt=int(mass),uncertain=int(((l<threshold)&(u>=threshold)).sum()))
  for name,y in [('Oracle',p),('Harmonic',2.*l*u/(l.astype('d')+u)),('Geo',geo)]:
   guess=y>=threshold;est=count(guess);sel=rank(est);hit=len(set(sel)&set(top))
   fp=int(wt[guess&~flag].sum());fn=int(wt[~guess&flag].sum())
   test[name]=dict(hit=hit,miss=int(mass-c[sel].sum()),regret=100*(1-c[sel].sum()/mass),fp=fp,fn=fn,disagree=100*(fp+fn)/den,bias=100*(fp-fn)/den)
  print(g,mins,test,flush=True);res['tests'][str(mins)]=test
 T=1800000
 def hybrid():
  predict(True);sure=l>=T;idx=np.flatnonzero(~sure&(u>=T))
  sure[idx]=exact(od[idx])>=T
  return sure
 def contenders():
  predict(True);sure=l>=T;possible=u>=T
  lo=count(sure);hi=count(possible)
  certain=lo>np.sort(hi)[-k-1];outset=hi<np.sort(lo)[-k]
  idx=np.flatnonzero(~sure&possible&~(certain|outset)[tid])
  sure[idx]=exact(od[idx])>=T
  return rank(count(sure)),len(idx)
 target=rank(count(truth>=T))
 np.testing.assert_array_equal(hybrid(),truth>=T)
 sel,r=contenders();np.testing.assert_array_equal(np.sort(sel),np.sort(target))
 res['refine']=r
 times={key:[] for key in ['Oracle','HHL','CH','Filter','Rank']}
 for j in range(rounds+1):
  for method in np.random.default_rng(660+j).permutation(list(times)):
   tick=now()
   if method=='Rank':sel,r=contenders()
   else:
    if method=='Oracle':y=predict()
    if method=='HHL':y=hhl()
    if method=='CH':y=exact(od)
    sel=rank(count(hybrid() if method=='Filter' else y>=T))
   dt=now()-tick
   if method=='CH':np.testing.assert_array_equal(y,truth)
   if method!='Oracle':np.testing.assert_array_equal(np.sort(sel),np.sort(target))
   if j:times[method].append(dt)
  print(g,j,{key:round(val[-1],4) for key,val in times.items() if val},flush=True)
 res['times']=times;res['median']={k:np.median(v) for k,v in times.items()}
 ex.close();save(here20/(g+'_task.json'),res)
if __name__=='__main__':
 for g in sys.argv[2:]:
  (prepare if sys.argv[1]=='prepare' else study)(g)

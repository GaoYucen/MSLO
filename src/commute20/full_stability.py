"""Full pipeline from graph and supplied OD splits. Rebuild CH only, no HHL."""
from build_cost import *
import subprocess
from model import Pennsylvania
import run,tempfile
def replay(g,seed):
 assert g in ['DE','LU']
 expected=read(dest/(g+'_times.json'))['query']
 target=dest/(g+'_stability.json')
 result=read(target) if target.exists() else dict(query=expected,builds=[])
 assert result['query']==expected and seed not in [z['seed'] for z in result['builds']]
 r=dict(seed=seed)
 folder=Path(tempfile.mkdtemp(prefix='stability'+g+str(seed),dir=work))
 cover,group,fit=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
 src=Path.home()/'research/distance/research_validation/multi_source'/dict(CT='new_roads/CT',DE='shared_codes/DE',VT='joint/VT',FLA='external12/FLA',SYD='external12/SYD',LU='field17/LU',NH='field17/NH')[g]
 def stage(k):
  nonlocal last
  cur=now();r[k]=[cur-last,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss];last=cur
  print(g,k,r[k],flush=True)
 start=last=now()
 seconds,rss=subprocess.check_output(['/tmp/ch16',src/'graph.bin',folder/'CH.bin']).split()
 r['ch_child']=[float(seconds),int(rss)];stage('CH')
 n=int(np.fromfile(src/'graph.bin','u4',1)[0]);N=(n+127)//128
 L=data12.L;ch=L.init(bytes(folder/'CH.bin'));tmp=L.query_init(ch)
 def dist(x):
  z=np.empty(len(x),'u4');a=np.ascontiguousarray(x,'u4')
  L.pointquery(tmp,a.ctypes.data,len(a),z.ctypes.data);return z
 pairs=np.vstack([np.load(src/(k+'.npy'))[:,:2] for k in ['train','valid']]).astype('u4',order='C')
 y=dist(pairs);T,V=np.split(np.c_[pairs,y].astype('i8'),[200000])
 stage('label')
 first=np.empty((32,2,n),'u4');ids=np.zeros(640,'u4');best=np.full(n,2**30,'i4')
 for j in range(32):
  ids[j]=best.argmax();L.distances(ch,int(ids[j]),first[j].ctypes.data);best=np.minimum(best,first[j,0]+first[j,1])
 order=data12.partition(np.ascontiguousarray(first.reshape(64,n).T,'i4'),128)[0].astype('u4')
 del first
 routes=np.ascontiguousarray(pairs[cover.choice(len(T),65536,replace=False)])
 r['routes']=digest(routes)
 L.diverse(ch,ids.ctypes.data,640,65536,routes.ctypes.data)
 r['candidates']=digest(ids)
 # Random permutation makes the fixed internal 32768 positions a new sample.
 T=T[group.permutation(len(T))];pairs=np.ascontiguousarray(np.vstack([T,V])[:,:2],'u4')
 r['group_input']=digest(T)
 v=np.empty((2,n),'u4');mx=0
 for i in ids:
  L.distances(ch,int(i),v.ctypes.data);mx=max(mx,int(v.max()))
 h=mx//8192+1
 pool=np.empty((640,2,N,140),'u1')
 for j,i in enumerate(ids):
  L.distances(ch,int(i),v.ctypes.data);L.encode(v.ctypes.data,order.ctypes.data,n,h,pool[j].ctypes.data)
 stage('pool')
 s=VT.__new__(VT);s.n=n;s.N=N;s.cap=24*n;s.h=h;s.name=g;s.T=T;s.V=V;s.order=order;s.inv=np.argsort(order).astype('u4');s.pool=pool;s.dst=folder;s.ids=np.arange(640,dtype='i4')
 s.keys=np.empty((640,N,4),'u2');A.classes(pool.ctypes.data,n,640,s.keys.ctypes.data)
 s.q=np.vstack([T,V]);s.query=np.ascontiguousarray(s.inv[s.q[:,:2]],'u4');s.od=pairs
 Pennsylvania.initial(s,len(np.load((Path('byte_fit')/g if g in ['CT','DE'] else Path('field17' if g in ['LU','NH'] else 'joint' if g=='VT' else 'external12')/g)/'base1.npy')))
 # Skip historical checkpoint comparison in trajectory.learn for CT/DE.
 s.name=folder.name
 for rate in [100,80]:trajectory.learn(s,'legacy',rate,work)
 stage('groups')
 scores=[]
 for path in sorted(folder.glob('legacy_*_?.npz')):
  _,_,a,_=entry(s,path,n*14)
  t,_,z=refit(s,a);scores.append((z['valid'],path.stem,len(t)))
 assert len(scores)==14
 _,key,nodes=min(scores);stage('select')
 grp,a,_=origin(s,dict(key=key,leaves=(nodes+1)//2),340,False)
 ix=np.flatnonzero(grp.ravel()>=0);u=ids[grp.ravel()[ix]]
 D=np.full((768,768),-1,'i4');D[np.ix_(ix,ix)]=dist(np.stack(np.meshgrid(u,u,indexing='ij'),-1).reshape(-1,2)).reshape(len(ix),-1)

 x,R,_=get(a,T);idx=fit.integers(len(T),size=len(T));d=np.ascontiguousarray(T[idx,2],'i4')
 t=next(t for t in tree.train(x[idx],R[idx],d,24) if len(t)==nodes)
 b=serialize(14,s,a,t);p,w=run17(b,T[idx]);od=np.ascontiguousarray(T[idx,:2],'u4')
 data=np.empty((len(T),2,len(grp),3),'i4');info17(*args(b,od),len(T),data.ctypes.data)
 e=np.empty(340,'i4');gain=np.empty(340,'d')
 count=choose17(data.ctypes.data,len(grp),len(T),*args(D,d,w,p),0,340,*args(e,gain))
 b=serialize(14,s,a,t,D,e[:count]);stage('refit')
 s.home=src
 # Reuse the context split algorithm with CH-backed labels only.
 run.make=run.source=lambda name:s
 run.Exact=lambda graph:None
 run.labels=lambda ex,a:np.c_[a,dist(a)].astype('i8')
 _,_,q=run.context(g)
 assert digest(q)==expected and len(q)==100000
 L.query_free(tmp);L.release(ch)
 pred,_=run17(b,q);err=100*abs(pred/q[:,2]-1)
 r.update(total=last-start,sha=digest(b),bytes=len(b),key=key,K=len(grp),grid=scores,
          query=digest(q),n=n,mre=float(err.mean()),p99=float(np.quantile(err,.99)),relations=int(count))
 b.tofile(folder/'deployment.bin')
 result['builds'].append(r);save(target,result);print(g,seed,r['mre'],r['p99'],flush=True)
if __name__=='__main__':replay(sys.argv[1],int(sys.argv[2]))

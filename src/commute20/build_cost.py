from build import *
import resource,re,trajectory,data12
from exact12 import mc,hub
dest=Path('../../Distance_Query_v2_20261214/data')
def check(g):
 print('loading',g,flush=True)
 s,e,q=context(g)
 assert digest(q)==read(dest/(g+'_times.json'))['query']
 return s,e,q
def cost(g):
 s,e,q=check(g);res={'query':digest(q)}
 def stage(name,start):
  res[name]=[now()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]
  print(g,name,res[name],flush=True);save(dest/(g+'_build.json'),res)
 pairs=np.ascontiguousarray(np.vstack((s.T,s.V))[:,:2],'u4');y=np.empty(len(pairs),'u4')
 for name in ['CH','HHL']:
  start=now()
  if name=='CH':mc.query(e.tmp,*args(e.z,pairs),len(y),y.ctypes.data)
  else:hub(*args(e.h,pairs),len(y),y.ctypes.data)
  stage(name,start);np.testing.assert_array_equal(y,np.r_[s.T[:,2],s.V[:,2]])
 start=now();z=exact12.merged(s);stage('merge',start);assert digest(z)==digest(e.z)
 e.close();del z,e
 log=Path('field17')/g/'build.log' if g in ['NH','LU'] else Path('external12')/g/'hubs.log'
 txt=log.read_text();res['hub_build']=[float(re.search(r'build_seconds ([\d.]+)',txt)[1]),int(re.search(r'(\d+) +maximum resident',txt)[1])]
 start=now();L=data12.L;ch=L.init(bytes(s.home/'CH.bin'))
 ids=np.zeros(640,'u4');best=np.full(s.n,2**30,'i4');v=np.empty((2,s.n),'u4')
 for j in range(32):
  ids[j]=best.argmax();L.distances(ch,int(ids[j]),v.ctypes.data);best=np.minimum(best,v[0]+v[1])
 L.diverse(ch,ids.ctypes.data,640,65536,pairs.ctypes.data)
 res['matches_archive']=bool(np.array_equal(ids,identifiers(s)))
 code=np.empty((2,s.N,140),'u1');order=np.ascontiguousarray(s.order,'u4')
 for i in ids:
  L.distances(ch,int(i),v.ctypes.data);L.encode(v.ctypes.data,order.ctypes.data,s.n,s.h,code.ctypes.data)
 L.release(ch);stage('pool',start)
 (work/g).mkdir(exist_ok=True)
 start=now()
 for rate in [100,80]:trajectory.learn(s,'legacy',rate,work)
 stage('groups',start)
if __name__=='__main__':cost(sys.argv[1])

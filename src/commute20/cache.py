from task import *
cached=ct.CDLL(str(work/'cache.dylib')).cached20
cached.argtypes=[P,P,I,I,P,P];cached.restype=ct.c_uint64
def score20(g):
 exact12.exp=Path('external12')
 s,ex,q=context(g)
 root=work if (work/(g+'.bin')).exists() else orig/'derived_20261214'
 b=np.fromfile(root/(g+'.bin'),'u1')
 assert digest(b)==read(out/(g+'.json'))['results'][3]['sha']
 f=np.load(root/(g+'.npz'));od,wt,tid=f['od'],f['wt'],f['tid']
 n=len(od);a=int(f['a']);k=(a+9)//10;T=1800000
 truth=np.empty(n,'u4');hub(*args(ex.h,od),n,truth.ctypes.data)
 flag=truth>=T;p=np.empty(n,'d');pred=np.empty(n,'?');stats=np.empty(2,'u8')
 def rank(mask):return np.argsort(-np.bincount(tid,weights=mask*wt,minlength=a),kind='stable')[:k]
 gold=rank(flag);times={'Cache':[],'Oracle':[]}
 for i in range(6):
  for name in np.random.default_rng(454+i).permutation(list(times)):
   tic=now()
   if name=='Cache':
    buf=cached(*args(ex.z,od),n,T,*args(pred,stats))
    sel=rank(pred)
   else:
    native17.upper17(*args(b,od),n,None,None,p.ctypes.data)
    sel=rank(p>=T)
   dt=now()-tic
   if name=='Cache':
    np.testing.assert_array_equal(pred,flag);np.testing.assert_array_equal(sel,gold)
   else:assert len(set(sel)&set(gold))==read(here20/(g+'_task.json'))['tests']['30']['Oracle']['hit']
   if i:times[name].append(dt)
  print(g,i,buf,stats,[round(v[-1],4) for v in times.values() if v],flush=True)
 save(here20/(g+'_cache.json'),dict(allocated=buf,entries=int(stats[0]),times=times,median={k:np.median(v) for k,v in times.items()}))
 ex.close()
if __name__=='__main__':
 for g in sys.argv[1:]:score20(g)

def full_distance(g):
 from build_cost import check,dest,resource
 s,e,q=check(g)
 fn=ct.CDLL(str(work/'cache.dylib')).cached_dist20
 fn.argtypes=[P,P,I,P,P];fn.restype=ct.c_uint64
 archive=orig/'derived_20261214'
 b=np.fromfile(archive/(g+'.bin'),'u1')
 assert digest(b)==read(out/(g+'.json'))['results'][3]['sha']
 target=dest/(g+'_cache.json');res=read(target);res['query']=digest(q)
 res['CacheFull']={}
 for key,od in [('uniform',np.ascontiguousarray(q[:,:2],'u4')),('LODES',np.load(archive/(g+'.npz'))['od'])]:
  assert od.flags.c_contiguous and od.dtype=='u4'
  n=len(od);y=np.empty(n,'u4');gold=np.empty_like(y);p=np.empty(n,'d');stats=np.empty(2,'u8')
  hub(*args(e.h,od),n,gold.ctypes.data)
  ref=run17(b,np.c_[od,gold])[0]
  vals={k:[] for k in ('CH','MSLO','CacheFull')}
  for j in range(6):
   for k in np.random.default_rng(540+j).permutation(list(vals)):
    tic=now()
    if k=='CacheFull':mem=fn(*args(e.z,od),n,*args(y,stats))
    elif k=='CH':mc.query(e.tmp,*args(e.z,od),n,y.ctypes.data)
    else:native17.upper17(*args(b,od),n,None,None,p.ctypes.data)
    elapsed=now()-tic
    np.testing.assert_array_equal(p if k=='MSLO' else y,ref if k=='MSLO' else gold)
    if j:vals[k].append(elapsed)
  row=dict(times=vals,allocated=mem,rows=n,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,mre=float(np.mean(abs(ref/gold-1))*100))
  print(g,key,row,flush=True);res['CacheFull'][key]=row;save(target,res)
 e.close()

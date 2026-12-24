from variants import *
import run,hashlib
from statistics import median,mean,stdev
def eval_ma():
 g='MA';rec=read(folder/'replay.json');n=rec['n']
 if n>=2**22:
  M=ct.CDLL('/tmp/wp3wide.dylib')
  for name,types,ret in [('allocate',[I],P),('encode',[P,P,I],I),('finish',[P],None),('query',[P,P,P,I,P],None)]:exact12.func(M,name,types,ret)
  exact12.mc=M
 t=now();z=exact12.merged(type('MA',(),dict(home=folder)))
 rec['merged_seconds']=now()-t;rec['merged_sha']=digest(z);del z
 exact12.exp=work;exact12.cities.append(g);run.make=lambda name:VT(name,work)
 s,ex,q=run.context(g);ex.check(q);ex.check(s.V);ex.check(s.T)
 assert len(q)==100000 and digest(ex.z)==rec['merged_sha']
 ind=read(folder/'independent.json');assert digest(q)==ind['query']
 np.testing.assert_array_equal(q,np.load(folder/'independent.npy'))
 check=read(folder/'check.json');assert check['sha']==rec['merged_sha']
 rec['merge_check']=check
 print('exact checks',digest(q),flush=True)
 np.save(folder/'uniform.npy',q)
 od=np.ascontiguousarray(q[:,:2],'u4');y=np.empty(len(q),'d');d=np.empty(len(q),'u4')
 rows={};runners={};tabs={}
 for name in ['Single','Precision','MSLO']:
  vals=[]
  for seed in [42,99,1234]:
   b=np.fromfile(folder/f'{name}{seed}.bin','u1')
   pred,bd=run17(b,q);err=100*abs(pred/q[:,2]-1)
   vals.append(dict(seed=seed,sha=digest(b),bytes=len(b),mre=err.mean(),p99=np.quantile(err,.99)))
   if seed==42:
    tabs[name]=b
    runners[name]=(native17.upper17 if name=='MSLO' else native17.base17,(*args(b,od),len(q),None,None,y.ctypes.data),y,pred)
  rows[name]=dict(fits=vals,bytes=vals[0]['bytes'])
  print(name,vals,flush=True)
 for k,fn,x in [('HHL',hub,args(ex.h)),('CH',exact12.mc.query,[ex.tmp,ex.z.ctypes.data])]:
  runners[k]=(fn,(*x,od.ctypes.data,len(q),d.ctypes.data),d,q[:,2])
  rows[k]=dict(bytes=ex.h.nbytes if k=='HHL' else len(ex.z))
 rng=np.random.default_rng(81700)
 for i in range(6):
  for k in rng.permutation(list(runners)):
   fn,x,output,ref=runners[k];start=now();fn(*x);elapsed=now()-start
   np.testing.assert_array_equal(output,ref)
   if i:rows[k].setdefault('us',[]).append(elapsed*10)
 ex.close()
 txt=(work/'hubtime.log').read_text()
 rec.update(hub_seconds=float(re.search(r'build_seconds ([\d.]+)',txt)[1]),hub_peak=int(re.search(r'(\d+) +maximum resident',txt)[1]))
 result=dict(independent=ind,query=digest(q),seed=704921,count=len(q),rows=rows,build=rec,variants=read(folder/'variants.json'),wide=n>=2**22,source='https://download.geofabrik.de/north-america/us/massachusetts/massachusetts-261214.osm.pbf')
 save(dest/'MA_wp3.json',result)
 print({k:median(v['us']) for k,v in rows.items()})
if __name__=='__main__':eval_ma()

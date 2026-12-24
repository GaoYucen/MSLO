import cProfile
from build import *
from baselines import nn19,torch,CatBoostRegressor
import copy
from build_cost import check,dest,resource
def longer(g):
 import fcntl
 lock=open(work/(g+".lock"),"a")
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:return
 if (dest/(g+"_learned.json")).exists():return
 s,ex,q=check(g);ex.close()
 target=dest/(g+'_learned.json')
 start=now();a=nn19.Table(s,'cover');a.normalize()
 results=dict(query=digest(q),features=now()-start)
 for method in ('nn','cat'):
  X,_,_=a.batch(s.T,method)
  V,l,h=a.batch(s.V,method);Q,L,H=a.batch(q,method)
  seed=42;rng=np.random.default_rng(seed);y=s.T[:,2];best=1.e9;history=[]
  if method=='nn':
   torch.manual_seed(seed);net=nn19.net('nn')
   opt=torch.optim.Adam(net.parameters(),lr=.0003);xt=torch.from_numpy(X);yt=torch.tensor(y/a.scale,dtype=torch.float32)
  else:model=None
  start=now()
  for k in range(1,41 if method=="cat" and g in ["CT","LU"] else 21):
   if method=='nn':
    for _ in range(500):
     ids=torch.from_numpy(rng.integers(len(y),size=1024));opt.zero_grad(set_to_none=True)
     loss=torch.nn.functional.mse_loss(net(xt[ids]).flatten(),yt[ids]);loss.backward();opt.step()
    v=nn19.infer(net,V,None,None,'nn',a.scale)
    size=sum(p.numel()*4 for p in net.parameters())+4*133
   else:
    model=CatBoostRegressor(iterations=250,learning_rate=.3,random_seed=seed,loss_function='RMSE',thread_count=2,allow_writing_files=False,verbose=False).fit(X,y,init_model=model)
    v=model.predict(V,thread_count=1);size=len(model._serialize_model())
   scores=[nn19.err(v,s.V[:,2]),nn19.err(np.clip(v,l,h),s.V[:,2])]
   history.append(dict(stage=k,raw=scores[0],clipped=scores[1],seconds=now()-start))
   if min(scores)<best:
    best=min(scores);stage=k;clip=scores[1]<scores[0];storage=264*s.n+size
    keep=copy.deepcopy(net) if method=='nn' else model.copy()
   print(g,method,k,scores,stage,now()-start,flush=True)
   if k-stage>=4:break
  pred=nn19.infer(keep,Q,None,None,'nn',a.scale) if method=='nn' else keep.predict(Q,thread_count=1)
  if clip:pred=np.clip(pred,L,H)
  err=abs(pred/q[:,2]-1)*100
  results[method]=dict(stage=stage,clip=clip,valid=best,bytes=storage,mre=err.mean(),p99=np.quantile(err,.99),history=history)
  np.save(work/(g+method+'.npy'),pred)
  results[method]['rss']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  for batch in ([1024,1] if method=='nn' else [len(q)]):
   times=[]
   for trial in range(2 if batch==1 else 6):
    st=now();parts=[]
    for i in range(0,len(q),batch):
     xx,ll,hh=a.batch(q[i:i+batch,:2],method)
     z=nn19.infer(keep,xx,None,None,'nn',a.scale) if method=='nn' else keep.predict(xx,thread_count=1)
     parts.append(np.clip(z,ll,hh) if clip else z)
    zz=np.concatenate(parts);elapsed=(now()-st)*10
    assert np.isfinite(zz).all()
    if trial:times.append(elapsed)
   results['Cat_1' if method=='cat' else ('NN_batch' if batch==1024 else 'NN_1')]=times
  save(target,results)
if __name__=='__main__':longer(sys.argv[1])

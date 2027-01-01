import cProfile
from run import *
sys.path.insert(0,'outside')
import neural as nn19
import torch
from catboost import CatBoostRegressor
def main19(g):
 dest=out/(g+'_ref.json')
 if dest.exists() and len(read(dest)['results'])==6:return
 s,ex,q=context(g);ex.close();print(g,digest(q))
 a=nn19.Table(s,'cover');a.normalize()
 results=[]
 for method in ('nn','cat'):
  X,_,_=a.batch(s.T,method)
  V,l,h=a.batch(s.V,method);Q,L,H=a.batch(q,method)
  for seed in (42,99,1234):
   rng=np.random.default_rng(seed);idx=rng.integers(len(X),size=len(X))
   y=s.T[idx,2];best=1e9
   if method=='nn':
    torch.manual_seed(seed);net=nn19.net('nn')
    opt=torch.optim.Adam(net.parameters(),lr=.0003);xt=torch.from_numpy(X[idx]);yt=torch.tensor(y/a.scale,dtype=torch.float32)
   else:model=None
   for k in range(1,5):
    if method=='nn':
     for _ in range(500):
      ids=torch.from_numpy(rng.integers(len(y),size=1024));opt.zero_grad(set_to_none=True)
      loss=torch.nn.functional.mse_loss(net(xt[ids]).flatten(),yt[ids]);loss.backward();opt.step()
     def infer(x):return nn19.infer(net,x,None,None,'nn',a.scale)
     size=sum(p.numel()*4 for p in net.parameters())+4*133
    else:
     model=CatBoostRegressor(iterations=250,learning_rate=.3,random_seed=seed,loss_function='RMSE',thread_count=2,allow_writing_files=False,verbose=False).fit(X[idx],y,init_model=model)
     def infer(x):return model.predict(x,thread_count=1)
     size=len(model._serialize_model())
    v=infer(V)
    for clip in (False,True):
     score=nn19.err(np.clip(v,l,h) if clip else v,s.V[:,2])
     if score<best:
      best=score;pred=infer(Q);pred=np.clip(pred,L,H) if clip else pred
      meta=dict(method=method,seed=seed,clip=clip,stage=k,valid=score,bytes=size+264*s.n)
   err=abs(pred/q[:,2]-1)*100
   results.append(dict(**meta,mre=err.mean(),p99=np.quantile(err,.99)))
   print(g,results[-1],flush=True)
   save(out/(g+'_ref.json'),dict(query=digest(q),results=results))
if __name__=='__main__':main19(sys.argv[1])

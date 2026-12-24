import cProfile, pickle, hashlib, json, time
from bench_learned import check,dest,work,nn19,torch,CatBoostRegressor,np,sys,digest
from torch import nn
torch.set_num_threads(1)
def pack(obj):return pickle.dumps(obj,protocol=5)
def encode(a,k,bits):
 z=a.node[:,np.r_[:k,32:32+k]].astype('d')
 step=np.ceil((z.max(0)+4)/(2**bits-1))
 c=a.coord.astype('d');lo=c.min(0);delta=np.maximum(np.ptp(c,axis=0),1e-10)/65535
 u=np.floor(z/step).astype('u'+str(bits//8))
 w=np.rint((c-lo)/delta).astype('u2')
 table=np.column_stack((u.copy().view('u1'),w.copy().view('u1')))
 return dict(table=table,step=step,lo=lo,delta=delta,k=k,bits=bits,scale=a.scale,
  mu=u.mean(0).astype('f'),sd=np.maximum(1e-6,u.std(0)).astype('f'),cm=w.mean(0).astype('f'),cs=np.maximum(1e-6,w.std(0)).astype('f'))
def features(o,q,mode):
 k=o['k'];u=o['table'][q[:,:2]]
 a,b=u[:,:,:-4].view('u'+str(o['bits']//8)).astype('f').transpose(1,0,2)
 c,d=u[:,:,-4:].view('u2').astype('f').transpose(1,0,2)
 x=a*o['step'];y=b*o['step'];X=x+o['step']+4;Y=y+o['step']+4
 l=np.maximum(0,np.maximum((y[:,:k]-4-X[:,:k]).max(1),(x[:,k:]-4-Y[:,k:]).max(1)))
 h=(X[:,k:]+Y[:,:k]).min(1)
 if q.shape[1]==3:assert ((l<=q[:,2])&(h>=q[:,2])).all()
 if mode!='cat':
  a,b=[(z-o['mu'])/o['sd'] for z in (a,b)];c,d=[(z-o['cm'])/o['cs'] for z in (c,d)]
 if mode=='embed':return np.column_stack((a,c,b,d)),l,h
 cos=nn.functional.cosine_similarity(torch.from_numpy(a),torch.from_numpy(b)).numpy()
 dist=abs(c-d).sum(1) if mode=='cat' else np.linalg.norm(c-d,axis=1)
 return np.column_stack((a,b,c,d,cos,dist)),l,h
def mlp(d,w,out=1):return nn.Sequential(nn.Linear(d,w),nn.ReLU(),nn.Linear(w,w//2),nn.ReLU(),nn.Linear(w//2,out))
class Directed(nn.Module):
 def __init__(self,d,w):
  super().__init__();self.enc=mlp(d//2,w,6);self.head=mlp(9,w)
 def forward(self,x):
  a,b=x.chunk(2,1);u=self.enc(a)[:,:3];v=self.enc(b)[:,3:]
  return self.head(torch.cat((u,v,abs(u-v)),1))
@torch.no_grad()
def freeze(model,o):
 n=len(o['table']);z=np.empty((n,6),'f')
 for i in range(0,n,65536):
  ids=np.arange(i,min(i+65536,n));x=features(o,np.column_stack((ids,ids)),'embed')[0]
  z[ids]=model.enc(torch.from_numpy(x).chunk(2,1)[0]).numpy()
 step=np.maximum(abs(z).max(0),1e-8)/32767
 return dict(table=np.rint(z/step).astype('i2'),step=step,net=model.head,scale=o['scale'],clip=False)
@torch.no_grad()
def predict(o,q,mode):
 if mode=='embed':
  t=o['table'];s=o['step'];a=t[q[:,0],:3]*s[:3];b=t[q[:,1],3:]*s[3:]
  x=np.column_stack((a,b,abs(a-b)))
 else:x,l,h=features(o,q,mode)
 p=o['net'].predict(x,thread_count=1) if mode=='cat' else o['net'](torch.from_numpy(x)).flatten().numpy()*o['scale']
 return np.clip(p,l,h) if o['clip'] else p
def score(p,y):return float(100*abs(p/y-1).mean())
def run(g,timing,prepared=None):
 if prepared is None:
  s,e,q=check(g);e.close();del e
 else:s,q=prepared
 assert len(s.T)==200000 and len(q)==100000
 root=work/(g+'_budget14');root.mkdir(exist_ok=True)
 path=root/'run.json';res=dict(n=int(s.n),query=digest(q),train=digest(s.T),validset=digest(s.V),seed=42)
 if timing:
  r=json.loads(path.read_text());assert all(r[k]==v for k,v in res.items())
  for mode in ('nn','cat','embed'):
   row=r[mode];blob=(root/mode).read_bytes();assert hashlib.sha256(blob).hexdigest()==row['sha']
   o=pickle.loads(blob);batch=100000 if mode=='cat' else 1024
   times=[]
   for trial in range(6):
    start=time.perf_counter();p=np.concatenate([predict(o,q[i:i+batch,:2],mode) for i in range(0,len(q),batch)])
    times.append((time.perf_counter()-start)*10)
   err=100*abs(p/q[:,2]-1);assert np.isfinite(err).all()
   row.update(mre=float(err.mean()),p99=float(np.quantile(err,.99)),batch=batch,times=times[1:],us=float(np.median(times[1:])),prediction=digest(p))
  (dest/(g+'_budget14.json')).write_text(json.dumps(r,indent=1));return
 a=nn19.Table(s,'cover');y=s.T[:,2];target=s.V[:,2]
 for mode in ('nn','cat','embed'):
  hist=[];best=np.inf
  for k,bits,w in ([(4,8,64),(2,16,96)] if mode=='embed' else [(2,16,128),(4,8,256)]):
   o=encode(a,k,bits);x=features(o,s.T,mode)[0];v,l,h=features(o,s.V,mode)
   torch.manual_seed(42);rng=np.random.default_rng(42);net=None
   if mode!='cat':
    net=Directed(x.shape[1],w) if mode=='embed' else mlp(x.shape[1],w)
    opt=torch.optim.Adam(net.parameters(),lr=.0003);xt=torch.from_numpy(x);yt=torch.tensor(y/a.scale,dtype=torch.float32)
   local=np.inf;last=0
   for stage in range(1,21):
    if mode=='cat':
     net=CatBoostRegressor(depth=3 if g=='SYD' else 6,iterations=250,learning_rate=.3,random_seed=42,loss_function='RMSE',thread_count=2,allow_writing_files=False,verbose=False).fit(x,y,init_model=net)
     p=net.predict(v,thread_count=1)
    else:
     for _ in range(500):
      ix=torch.from_numpy(rng.integers(len(y),size=1024));opt.zero_grad(set_to_none=True)
      z=net(xt[ix]).flatten();loss=abs(z/yt[ix]-1).mean() if mode=='embed' else nn.functional.mse_loss(z,yt[ix])
      loss.backward();opt.step()
     if mode=='embed':
      frozen=freeze(net,o);p=predict(frozen,s.V,mode)
     else:p=nn19.infer(net,v,None,None,'nn',a.scale)
    scores=[score(p,target)]
    if mode!='embed':scores.append(score(np.clip(p,l,h),target))
    val=min(scores);obj=frozen if mode=='embed' else dict(o,net=net,clip=scores[1]<scores[0])
    blob=pack(obj);size=len(blob)
    row=dict(k=k,bits=bits,width=w if mode!='cat' else None,stage=stage,scores=scores,clip=obj['clip'],valid=val,bytes=size,table=obj['table'].nbytes)
    hist.append(row);print(g,mode,k,stage,val,size,flush=True)
    if size>14*s.n:break
    if val<best:
     best=val;(root/mode).write_bytes(blob);res[mode]=dict(row,sha=hashlib.sha256(blob).hexdigest())
    if val<local:local=val;last=stage
    if stage-last>=4:break
  res[mode]['history']=hist;path.write_text(json.dumps(res,indent=1))
if __name__=='__main__':run(sys.argv[1],'--time' in sys.argv)

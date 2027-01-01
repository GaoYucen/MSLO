import cProfile
from data import *
from torch import nn
def net(kind,alpha=0.5):
 lide=kind=='lide'
 m=nn.Sequential(nn.Linear(139 if lide else 134,1024),nn.ReLU(),nn.Linear(1024,512),nn.ReLU(),nn.Linear(512,1))
 if lide:
    x=np.clip(alpha,1e-5,1-1e-5)
    nn.init.zeros_(m[-1].weight);nn.init.constant_(m[-1].bias,np.log(x/(1-x)))
 return m
def weighted(l,h,d):
 gap=h-l;ok=gap>1e-12
 a=np.clip((d[ok]-l[ok])/gap[ok],0,1);w=gap[ok]/d[ok];ix=a.argsort(kind='stable');c=w[ix].cumsum()
 return float(a[ix[np.searchsorted(c,c[-1]*.5)]])
@torch.inference_mode()
def infer(m,x,l,h,kind,scale):
 out=torch.cat([m(z).flatten() for z in torch.from_numpy(x).split(1024)])
 if kind=='lide':return l+(h-l)*torch.sigmoid(out).numpy()
 return (out*scale).numpy()
def fit(a,kind):
 torch.manual_seed(42);rng=np.random.default_rng(42)
 s=a.s;start=time.perf_counter()
 xt,lt,ht=a.batch(s.T,kind,True);x,l,h=a.batch(s.V,kind)
 alpha=weighted(lt,ht,s.T[:,2]);m=net(kind,alpha)
 X=torch.from_numpy(xt);L=torch.from_numpy(lt.astype('f'));G=torch.from_numpy((ht-lt).astype('f'))
 Y=torch.from_numpy(s.T[:,2].astype('f'))
 lide=kind=='lide'
 opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1e-5) if lide else torch.optim.Adam(m.parameters(),lr=.0003)
 hist=[];chosen={}
 for step in range(1,6001):
    ix=torch.from_numpy(rng.integers(len(Y),size=1024))
    opt.zero_grad(set_to_none=True);raw=m(X[ix]).flatten()
    if lide:
       p=L[ix]+G[ix]*torch.sigmoid(raw)
       r=(p-Y[ix])/Y[ix];loss=F.smooth_l1_loss(r,torch.zeros_like(r),beta=.02)
    else:loss=F.mse_loss(raw,Y[ix]/a.scale)
    loss.backward();opt.step()
    if step%250:continue
    p=infer(m,x,l,h,kind,a.scale)
    z=dict(step=step,raw=err(p,s.V[:,2]),clip=err(np.clip(p,l,h),s.V[:,2]),sec=time.perf_counter()-start)
    hist.append(z)
    for k in (['raw'] if lide else ['raw','clip']):
       if k not in chosen or z[k]<chosen[k]['valid']:
          path=tmp/f'{s.name}_{a.mode}_{kind}_{k}.pt'
          torch.save(m.state_dict(),path)
          chosen[k]=dict(valid=z[k],step=step,file=path.name,sha=sha(path))
    print(s.name,a.mode,kind,z,flush=True)
    save(base/s.name/f'{a.mode}_{kind}.json',dict(table=a.info,alpha=alpha,scale=a.scale,history=hist,chosen=chosen))
if __name__=='__main__':
 tmp.mkdir(exist_ok=True)
 torch.set_num_threads(2)
 for name in sys.argv[1:]:
    for mode in ['random','cover']:
       a=Table(Graph(name),mode);a.normalize()
       for kind in ['nn','lide']:fit(a,kind)
       del a

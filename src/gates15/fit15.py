from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import sys
sys.path.insert(0,'depth14')
from test14 import *
out15=Path('gates15')
native15=ct.CDLL(str(_native / 'lide-gates15.dylib'))
local=native15.local15
local.argtypes=[P]*6+[I]+[P]*4;local.restype=None
def setup(s):
 g=s.name;b,v,p,r,key,z=inputs14(s,'legacy')
 a,h=encode(s,b,v,1,False);t=np.load(dst/g/(key+'.npy'));v=pack(a,t)
 assert digest(v)==z['sha'] and h==z['stats']
 source=r['key']+'.npz' if g in gs else prior(g,'legacy')['file']
 with np.load(home(g)/g/source) as data:
    groups=np.ascontiguousarray(data['g'],'i4');bias=np.ascontiguousarray(data['b'],'i4')
 assert groups.shape==bias.shape==(int(v[:12].view('u4')[2]),8)
 assert digest(groups.tobytes()+bias.tobytes())==read(home(g)/g/source.replace('.npz','.json'))['groups']
 return v,t,groups,bias,z
def stats(s,v):
 y=get(v,s.q)[2];e=100*abs(y/s.q[:,2]-1)
 return [float(e[:len(s.T)].mean()),float(e[len(s.T):].mean())]
def search(s,v,group,bias,z):
 T=s.T;od=np.ascontiguousarray(T[:,:2],'u4');d=np.ascontiguousarray(T[:,2],'i4')
 proxy=v.copy();risk=v.copy();trace=np.zeros((s.N,16),'d')
 local(*args(v,s.pool,group,bias,od,d),len(d),cx.queryprefix,*args(proxy,risk,trace))
 assert trace[:,3].sum()==z['stats']['total']-z['stats']['gain']
 assert (trace[:,4]<=trace[:,3]).all() and (trace[:,7]<=trace[:,6]).all()
 which=s.inv[T[:,:2]]//128;assert trace[:,0].sum()==len(T)+(which[:,0]!=which[:,1]).sum()
 assert (trace[:,8:10]<=trace[:,2,None]).all() and trace[:,2].sum()==z['stats']['stored']
 return {'proxy':proxy,'risk':risk},trace
def train(s):
 g=s.name;f=out15/g
 v,t,groups,bias,z=setup(s);base=stats(s,v);assert abs(base[1]-z['valid'])<1e-10
 start=now();tables,tr=search(s,v,groups,bias,z)
 elapsed=now()-start;print(g,'search seconds',elapsed,'base',base,'pairs',np.quantile(tr[:,0],[0,.5,1]),flush=True)
 np.savez_compressed(f/'moves.npz',tr=tr)
 results=dict(base=base,sha=digest(v),groups=digest(groups.tobytes()+bias.tobytes()),seconds=elapsed,size=len(v))
 for i,(m,a) in enumerate(tables.items()):
    metric=stats(s,a);legs=int((tr[:,10+3*i]>=0).sum());print(g,m,legs,s.N,'fixed',metric,flush=True)
    if m=='risk':assert abs(base[0]-metric[0]-100*np.sum(tr[:,6]-tr[:,7])/len(s.T))<1e-9
    st=now();p,final,r=refit(s,a);np.save(f/(m+'.npy'),p)
    score=stats(s,final);assert abs(score[1]-r['valid'])<1.e-10
    results[m]=dict(**r,edits=legs,fit=now()-st,fixed=metric,calibrated=score,source=digest(a),unused=int((tr[:,2]-tr[:,8+i]).sum()),proxy_drop=100*(1-tr[:,4+i].sum()/tr[:,3].sum()))
    print(g,m,'refit',score,'proxy_drop',results[m]['proxy_drop'],flush=True)
 save(f/'frozen.json',results)
if __name__=='__main__':
 assert lock14()==read(here/'lock.json')
 train(make(sys.argv[1]))

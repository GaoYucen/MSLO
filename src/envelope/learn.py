from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from probe import *
import heapq
libtree=ct.CDLL(str(_native / 'lide-envelope.dylib'))
libtree.decode.argtypes=[P,P,I,P,P];libtree.decode.restype=None
libtree.split.argtypes=[P,I,I,P,P,I,P];libtree.split.restype=ct.c_double
dtype=np.dtype([('f','u2'),('child','u2'),('v','f')])
def get(a,q):
 od=np.ascontiguousarray(q[:,:2],'u4');x=np.empty((len(q),24),'f')
 libtree.decode(*args(a,od),len(q),x.ctypes.data,None)
 assert np.isfinite(x).all()
 return x
def packed(a,tree):
 b=a.copy();b[16:18448]=0;b[16:16+tree.nbytes]=tree.view('u1')
 b[12:16].view('u4')[:]=0x54444353
 return b
def run(b,q):
 od=np.ascontiguousarray(q[:,:2],'u4');p=np.empty(len(q),'d')
 libtree.decode(*args(b,od),len(q),None,p.ctypes.data)
 return p
def apply(x,t):
 idx=np.zeros(len(x),'i4')
 for depth in range(20):
    node=t[idx];active=np.flatnonzero(node['child'])
    if not len(active):return node['v']
    z=node[active];idx[active]=z['child']+(x[active,z['f']]>z['v'])
 raise AssertionError('depth')
def median(y,w):
 a=w.cumsum()
 return float(y[np.searchsorted(a,a[-1]*.5)]) if a[-1]>0 else .5
def split(data,y,w,least):
 assert data.flags.c_contiguous and y.flags.c_contiguous and w.flags.c_contiguous
 z=np.empty(2,'i4')
 loss=libtree.split(data.ctypes.data,len(y),len(data),*args(y,w),least,z.ctypes.data)
 return loss,int(z[0]),int(z[1])
def train(x,rows,d,dim,cap_factor=1):
 l,u=rows[:,:2].T;g=np.minimum(u-l,l*cap_factor)
 target=np.minimum(1,(d-l)/np.maximum(g,1));weight=g/d
 grid=np.quantile(x[:,:dim],np.arange(1,64)/64,axis=0,method='inverted_cdf').T.copy()
 bins=np.stack([np.searchsorted(grid[j],x[:,j]).astype('u1') for j in range(dim)])
 tree=np.zeros(2048,dtype=dtype);queue=[]
 def visit(i,idx,depth):
    y=target[idx];w=weight[idx];t=median(y,w)
    tree[i]['v']=t
    if len(idx)<96 or depth>=18:return
    raw=np.sum(np.abs(y-t)*w)
    if raw<=1e-10:return
    loss,j,b=split(np.ascontiguousarray(bins[:,idx]),y,w,48)
    if j>=0 and loss+1e-10<raw:
       heapq.heappush(queue,(loss-raw,i,j,b,depth,idx))
 visit(0,np.argsort(target,kind='stable'),0);n=1
 while True:
    if (n&(n-1))==0:yield tree[:2*n-1].copy()
    if not queue or n>=1024:break
    gain,i,j,b,depth,idx=heapq.heappop(queue)
    tree[i]=(j,2*n-1,grid[j,b]);mask=bins[j,idx]<=b
    assert np.array_equal(mask,x[idx,j]<=grid[j,b])
    visit(2*n-1,idx[mask],depth+1);visit(2*n,idx[~mask],depth+1);n+=1
def check(a,t,x,rows,q):
 b=packed(a,t);p=run(b,q)
 l,u=rows[:,:2].T;g=np.minimum(u-l,l)
 np.testing.assert_array_equal(l+g*apply(x,t).astype('d'),p)
 assert ((p>=l)&(p<=u)&(p<=2*l)).all()
 return p
def solve(s):
 folder=out/s.name;selection={}
 with (folder/'trees.csv').open('w') as fp:
    w=csv.writer(fp);w.writerow('model dim leaves seconds valid_pct'.split())
    for key in ('cap2','multi','historical'):
       a=read(s,key);x,v=get(a,s.T),get(a,s.V)
       rows,_=facts(s,a,s.T);valid,old=facts(s,a,s.V)
       assert np.array_equal(x[:,:2],rows[:,:2].astype('f'))
       choices=[]
       for dim in (8,24):
          start=time.perf_counter();best=np.inf
          for tree in train(x,rows,s.T[:,2],dim):
             leaves=(len(tree)+1)//2
             p=check(a,tree,v,valid,s.V);loss=100*float(abs(p/s.V[:,2]-1).mean())
             w.writerow([key,dim,leaves,time.perf_counter()-start,loss]);fp.flush()
             if loss<best:best=loss;keeper=tree
          path=f'{key}_{dim}.npy';np.save(folder/path,keeper)
          b=packed(a,keeper)
          choices.append(dict(valid=best,leaves=(len(keeper)+1)//2,file=path,sha=hashlib.sha256(b).hexdigest(),dim=dim))
          print(s.name,key,dim,round(time.perf_counter()-start,2),choices[-1],flush=True)
       selection[key]=dict(chosen=min(choices,key=lambda z:z['valid']),options=choices,base=float(abs(old/s.V[:,2]-1).mean()*100))
 (folder/'frozen.json').write_text(json.dumps(selection,indent=2))
if __name__=='__main__':
 for c in sys.argv[1:]:solve(Front(c))

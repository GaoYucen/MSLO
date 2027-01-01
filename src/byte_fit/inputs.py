from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from pathlib import Path
import sys,ctypes as ct,numpy as np,time,hashlib,csv,json
sys.path[:0]=['directed_bias','shared_codes']
from fit import args,I,P,guard,predict63,lib
from encoding import compress,D
root=Path.home().joinpath('research/distance/research_validation/multi_source')
class Graph:
 def __init__(self,city):
    assert city in ['CT','DE']
    self.name=city
    self.dst=Path('byte_fit')/city
    self.home=root/('new_roads/CT' if city=='CT' else 'shared_codes/DE')
    self.h=5493 if city=='CT' else int(np.load(self.home/'step.npy'))
    self.order=np.load(self.home/'order.npy')
    self.inv=np.argsort(self.order).astype('u4')
    self.n=len(self.inv);self.N=(self.n+127)//128
    self.cap=self.n*24
    self.T,self.V=[np.load(self.home/(s+'.npy')) for s in ['train','valid']]
    path=root/'block_learning' if city=='CT' else self.home
    self.pool=np.memmap(path/'codes.bin',mode='r',dtype='u1').reshape(-1,2,self.N,140)[:640]
    self.ids=np.arange(640,dtype='i4')
 def training(self):
    idx=np.random.default_rng(7541).choice(len(self.T),32768,replace=False)
    q=np.ascontiguousarray(self.inv[self.T[idx,:2]],'u4')
    x=np.empty((640,len(idx),4,3),'i4')
    Q=ct.CDLL(str(_native / 'lide-quota32.dylib'))
    Q.gather.argtypes=[P,I,P,I,P,I,P];Q.gather.restype=None
    Q.gather(self.pool.ctypes.data,self.N,self.ids.ctypes.data,len(self.ids),q.ctypes.data,len(idx),x.ctypes.data)
    return x,np.ascontiguousarray(self.T[idx,2],'i4')
 def init(self):
    start=time.perf_counter();x,d=self.training()
    y=np.ascontiguousarray((x[:,:16384,:2,:2].sum(-1)//2).transpose(0,2,1),'i4')
    z=np.ascontiguousarray(y[:8].sum(1).min(0),'i4')
    for mode in [0,1]:
       out=np.empty((68,2),'i4')
       lib.select_cols(len(z),len(y)-8,len(out),-mode,*args(y[8:],d,z,out))
       g=np.full((76,8),-1,'i4');g[:8,0]=np.arange(8);g[8:,0]=out[:,0]+8
       g[8:,1]=np.where(out[:,0]==out[:,1],-1,out[:,1]+8)
       if self.name=='CT':np.testing.assert_array_equal(g,np.load(f'block_learning/640_base{mode}.npz')['g'])
       elif not mode:np.testing.assert_array_equal(g[:32],np.load('shared_codes/DE/base.npz')['g'])
       np.save(self.dst/f'base{mode}.npy',g)
       print(mode,len(g),time.perf_counter()-start,flush=True)
if __name__=='__main__':Graph(sys.argv[1]).init()

from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import sys
sys.path[:0]=['envelope','renewal','byte_fit']
import learn as tree
from train_models import *
from pennsylvania import Pennsylvania
folder=Path('joint')
class VT(Front):
 def __init__(self,name='VT',experiment=folder):
    self.name=name;self.home=data=root/experiment/name
    self.dst=experiment/name
    self.h=int(np.load(data/'step.npy'));self.order=np.load(data/'order.npy')
    self.inv=np.argsort(self.order).astype('u4')
    self.n=len(self.inv);self.N=(self.n+127)//128;self.cap=self.n*24
    self.T,self.V=[np.load(data/(s+'.npy')) for s in ['train','valid']]
    assert len(self.T)==200000 and len(self.V)==30000
    self.pool=np.memmap(data/'codes.bin',mode='r',dtype='u1',shape=(640,2,self.N,140))
    self.ids=np.arange(640,dtype='i4')
    self.keys=np.empty((640,self.N,4),'u2')
    A.classes(self.pool.ctypes.data,self.n,640,self.keys.ctypes.data)
    self.q=np.vstack([self.T,self.V]);self.od=np.ascontiguousarray(self.q[:,:2],'u4')
    self.query=np.ascontiguousarray(self.inv[self.q[:,:2]],'u4')
 def init(self):
    Pennsylvania.initial(self,96)
    assert 10<len(self.maxbase(1))<96
def graph(name):return VT() if name=='VT' else Front(name)
J=ct.CDLL(str(_native / 'lide-joint.dylib'))
J.adapt.argtypes=R.renew.argtypes;J.adapt.restype=None
def adapt(s,g,b,x,d,p,limit,cursor,start=8):
 trace=np.zeros((len(g),10),'i4');gains=np.zeros(len(g))
 assert p.dtype==tree.dtype and p['f'].max()<9
 J.adapt(len(d),len(x),s.h,*args(x,d,p,g,b),start,len(g),s.keys.ctypes.data,s.n,s.cap,limit,*args(cursor,trace,gains))
 return trace,gains
if __name__=='__main__':VT().init()

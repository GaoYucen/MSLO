from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from inputs import *
A=ct.CDLL(str(_native / 'lide-bf.dylib'))
for fn,ins in [(A.classes,[P,I,I,P]),(A.sizes,[P,I,I,I,P,P,P]),(A.prefixes,[P,P,I,P,P,I,P,I,P]),(A.emit,[P,I,P,P,P,P]),(A.extend,[P,P,I,I,P])]:
 fn.argtypes=ins;fn.restype=None
def now():return time.perf_counter()
class Front(Graph):
 def __init__(self,city):
    super().__init__(city)
    self.keys=np.empty((640,self.N,4),'u2')
    A.classes(self.pool.ctypes.data,self.n,640,self.keys.ctypes.data)
    self.q=np.vstack([self.T,self.V])
    self.query=np.ascontiguousarray(self.inv[self.q[:,:2]],'u4')
    self.od=np.ascontiguousarray(self.q[:,:2],'u4')
 def base(self,mode):
    return np.load(self.dst/f'base{mode}.npy')
 def sizes(self,g,b):
    z=np.empty(len(g),'i4')
    A.sizes(self.keys.ctypes.data,self.n,640,len(g),*args(g,b,z))
    assert np.all(np.diff(z)>0)
    return z
 def maxbase(self,mode):
    g=self.base(mode)
    return g[:np.count_nonzero(self.sizes(g,np.zeros_like(g))<=self.cap)].copy()
 def deploy(self,g,b,p,verify=True):
    k=len(g)
    a=np.zeros(18448+4*self.n+16*k*self.N+2*k*6*self.n//8,'u1')
    a[:16].view('u4')[:]=self.n,self.h,6,3
    a[16:18448].view('f')[:]=p;a[18448:18448+4*self.n].view('u4')[:]=self.inv
    A.emit(a.ctypes.data,k,*args(self.pool,self.keys,g,b))
    z,_=compress(a,k,verify)
    assert len(z)==self.sizes(g,b)[-1]
    return z
 def stats(self,g,b):
    raw=np.empty((len(g),len(self.q),2),'i4')
    A.prefixes(*args(self.pool,self.keys),self.n,*args(g,b),len(g),self.query.ctypes.data,len(self.q),raw.ctypes.data)
    return raw
 def fitprefix(self,tag,g,b,ep,writer,trainfull=False):
    sizes=self.sizes(g,b);n=len(self.q)
    top=np.count_nonzero(sizes<=self.cap);assert top>=8
    end=len(g) if trainfull else top
    vals=self.stats(g[:end],b[:end])
    states=np.tile(np.array([0,0,1<<27,1<<27],'i4'),(n,1))
    x=np.empty((n,4),'i4');best=np.inf;opt=None
    for j,val in enumerate(vals):
       A.extend(*args(states,val),n,self.h,x.ctypes.data)
       if j<7 or (j>=top and j+1<end):continue
       assert ((x[:,0]<=self.q[:,2])&(self.q[:,2]<=x[:,1])).all()
       t,v=np.split(x.astype('i8'),[len(self.T)])
       p=guard(t,self.T[:,2],self.h)
       err=100*np.mean(abs(predict63(v,p,self.h)/self.V[:,2]-1))
       if j<top:
          writer.writerow([tag,ep,j+1,int(sizes[j]),err])
          if err<best:best=err;opt=(j+1,p.copy())
    k,pp=opt
    print(tag,ep,'limit',top,'best',k,round(best,6),sizes[k-1],'full',len(g),sizes[-1],flush=True)
    np.savez(self.dst/f'{tag}_{ep}.npz',g=g[:k],b=b[:k],p=pp,err=best,size=sizes[k-1],fullg=g,fullb=b,fullp=p)
    return p
def writer(f):
 w=csv.writer(f);w.writerow('tag epoch k bytes valid_pct'.split());return w
def init(city):
 start=now();s=Front(city)
 print('classes',now()-start,flush=True)
 with open(s.dst/'base.csv','w') as f:
    w=writer(f)
    for mode in [0,1]:
       g=s.base(mode);b=np.zeros_like(g)
       print(mode,'max',len(s.maxbase(mode)),flush=True)
       s.fitprefix(['single','greedy'][mode],g,b,0,w);f.flush()
 print('done',now()-start,flush=True)
if __name__=='__main__':init(sys.argv[1])

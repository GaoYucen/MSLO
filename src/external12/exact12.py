from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from train12 import *
from system_bench import chread
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
def func(lib,name,ins,ret=None):
 c=getattr(lib,name);c.argtypes=ins;c.restype=ret;return c
hubs=ct.CDLL(str(_native / 'lide-hubs12.dylib'));hub=func(hubs,'intersect',[P,P,I,P])
rk=ct.CDLL(str(_native / 'lide-rk12.dylib'))
for name,types,ret in [('init',[ct.c_char_p],P),('release',[P],None),('query_init',[P],P),('query_free',[P],None),('pointquery',[P,P,I,P],None)]:func(rk,name,types,ret)
mc=ct.CDLL(str(_native / 'lide-mergedch.dylib'))
for name,types,ret in [('allocate',[I],P),('encode',[P,P,I],I),('finish',[P],None),('query',[P,P,P,I,P],None)]:func(mc,name,types,ret)
tm=ct.CDLL(str(_native / 'lide-clock12.dylib'))
bench=func(tm,'benchmark',[I]*4+[P]*9)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def merged(s):
 _,buf=chread(s.home)
 z=np.zeros(2*buf.nbytes,'u1');size=mc.encode(*args(buf,z),len(z));return z[:size].copy()
class Exact:
 def __init__(self,s):
    f=root/exp/s.name/'hubs.bin';self.f=f
    h=self.h=np.memmap(f,dtype='u4',mode='r')
    assert h[0]==0x4c424832 and h[1]==s.n and h[2] in (1,2)
    a=4+int(h[2])*(s.n+1)
    assert len(h)==a+2*int(h[3]) and h[4]==0 and h[a-1]==h[3]
    for i in range(int(h[2])):
       seq=h[4+i*(s.n+1):4+(i+1)*(s.n+1)]
       assert (seq[:-1]<seq[1:]).all()
    self.z=merged(s);self.s=s
    if s.name not in cities:assert digest(self.z) in (folder/s.name/'scores.csv').read_text()
    self.tmp=mc.allocate(s.n);self.path=s.home/'CH.bin'
    self.a=rk.init(bytes(self.path));self.buf=rk.query_init(self.a)
 def close(self):
    rk.query_free(self.buf);rk.release(self.a);mc.finish(self.tmp)
 def check(self,q,cc=False):
    pairs=np.ascontiguousarray(q[:,:2],'u4');y=np.empty(len(q),'u4')
    def verify():np.testing.assert_array_equal(y,q[:,2]);y.fill(0)
    hub(*args(self.h,pairs),len(q),y.ctypes.data);verify()
    rk.pointquery(self.buf,pairs.ctypes.data,len(q),y.ctypes.data);verify()
    mc.query(self.tmp,*args(self.z,pairs),len(q),y.ctypes.data);verify()
    if cc:
       c=rk.init(bytes(self.s.home/'CCH-perfect.bin'));b=rk.query_init(c)
       rk.pointquery(b,pairs.ctypes.data,len(q),y.ctypes.data);verify()
       rk.query_free(b);rk.release(c)
 def meta(self):
    return dict(hhl=[self.h.nbytes,sha(self.f)],rk=[self.path.stat().st_size,sha(self.path)],merged=[len(self.z),digest(self.z)])
def validate(g):
 s=make(g);ex=Exact(s)
 x=np.fromfile(s.home/'graph.bin','u4');u,v,w=x[2:].reshape(-1,3).T;G=csr_matrix((w,(u,v)),shape=(s.n,s.n))
 assert (G.nnz==int(x[1])) and (w.min()>0)
 meta=ex.meta();print(g,meta,flush=True)
 ex.check(s.V,True)
 # Check entire distance vectors on four independent forward/reverse Dijkstra searches.
 rng=np.random.default_rng(5548)
 for r in range(4):
    source=int(rng.integers(s.n))
    d=dijkstra(G if r%2==0 else G.T.tocsr(),indices=source)
    assert np.isfinite(d).all()
    od=np.empty((s.n,2),'u4');od[:,r%2]=source;od[:,1-r%2]=np.arange(s.n,dtype='u4')
    y=np.empty(s.n,'u4')
    hub(*args(ex.h,od),s.n,y.ctypes.data);np.testing.assert_array_equal(d,y)
    print('full Dijkstra',r,source,s.n,digest(y),flush=True)
 ex.close()
 save(exp/s.name/'exact.json',meta)
if __name__=='__main__':
 for g in sys.argv[1:]:validate(g)

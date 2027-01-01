from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from pathlib import Path
import sys,time,json,ctypes as ct,hashlib
import numpy as np
sys.path[:0]=['byte_fit']
from inputs import Graph,P,I,root
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
base=Path('outside')
tmp=Path('/private/tmp/lide-outside-8')
local=root/'outside'
def models():
 return local if (local/'manifest.json').exists() else tmp
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):path.write_text(json.dumps(data,indent=1))
def read(path):return json.loads(path.read_text())
def stamp(arr):return hashlib.sha256(memoryview(np.ascontiguousarray(arr))).hexdigest()
def err(y,d):return float(np.mean(np.abs(y/d-1))*100)
def points(s,mode):
 if mode=='random':
    nodes=np.unique(s.T[:,:2].astype('i8'))
    return np.sort(np.random.default_rng(20260914).choice(nodes,32,replace=False))
 assert mode=='cover'
 ids=np.load('block_learning/ids.npy' if s.name=='CT' else s.home/'ids.npy')
 return ids[np.load(s.dst/'base0.npy')[:32,0]]
class Table:
 def __init__(self,s,mode,check=False):
    t=time.perf_counter();self.s=s;self.mode=mode;ids=points(s,mode)
    assert len(np.unique(ids))==32
    self.scale=float(s.T[:,2].mean())
    self.coord=np.fromfile(s.home/'cch-coordinates.bin','f').reshape(2,s.n).T.copy()
    lib=ct.CDLL(str(_native / 'lide-transferscd.dylib'))
    for f,ins,ret in [(lib.init,[ct.c_char_p],P),(lib.release,[P],None),(lib.distances,[P,I,P],None)]:f.argtypes=ins;f.restype=ret
    ch=lib.init(bytes(s.home/'CH.bin'))
    z=np.empty((2,32,s.n),'u4');one=np.empty((2,s.n),'u4')
    for j,a in enumerate(ids):
       lib.distances(ch,int(a),one.ctypes.data);z[:,j]=one
    lib.release(ch)
    assert z.max()<2**26 and not z[:,np.arange(32),ids].any()
    self.node=z.reshape(64,s.n).T.astype('f',order='C')
    self.info=dict(ids=ids.tolist(),node=stamp(self.node),coord=stamp(self.coord),train=stamp(s.T),valid=stamp(s.V),seconds=time.perf_counter()-t)
    if check:
       from scipy.sparse import csr_matrix
       from scipy.sparse.csgraph import dijkstra
       a,b,w=np.fromfile(s.home/'graph.bin','u4')[2:].reshape(-1,3).T
       G=csr_matrix((w,(a,b)),shape=(s.n,s.n))
       for j in [0,31]:
          for k,H in enumerate([G,G.T.tocsr()]):np.testing.assert_array_equal(z[k,j],dijkstra(H,indices=int(ids[j])))
    self.mu=self.std=None
 def normalize(self):
    def stat(x):
       a=x.mean(0,dtype='d').astype('f')
       b=x.std(0,dtype='d').astype('f');b[b<1e-8]=1
       return a,b
    self.mn,self.sn=stat(self.node);self.mc,self.sc=stat(self.coord)
 def batch(self,q,kind,fit=False):
    u,v=q[:,:2].T
    a,b=self.node[u],self.node[v];c,d=self.coord[u],self.coord[v]
    if kind!='cat':
       a0,b0=a,b
       a=(a-self.mn)/self.sn;b=(b-self.mn)/self.sn
       c=(c-self.mc)/self.sc;d=(d-self.mc)/self.sc
    x,y=torch.from_numpy(a),torch.from_numpy(b)
    cos=F.cosine_similarity(x,y,dim=1).numpy()
    dist=np.abs(c-d).sum(1) if kind=='cat' else np.sqrt(np.square(c-d).sum(1))
    f=np.column_stack((a,b,c,d,cos,dist))
    if kind=='cat':a0,b0=a,b
    al=np.nextafter(a0,-np.inf);ah=np.nextafter(a0,np.inf)
    bl=np.nextafter(b0,-np.inf);bh=np.nextafter(b0,np.inf)
    l=np.maximum(0.,np.maximum((bl[:,:32].astype('d')-ah[:,:32]).max(1),(al[:,32:].astype('d')-bh[:,32:]).max(1)))
    h=(ah[:,32:].astype('d')+bh[:,:32]).min(1)
    if q.shape[1]==3:assert ((l<=q[:,2])&(q[:,2]<=h)).all()
    if kind=='lide':
       g=h-l;t=self.scale
       e=np.column_stack((np.log1p(l/t),np.log1p(h/t),np.log1p(g/t),l/h,g/h)).astype('f')
       if fit:self.mu=e.mean(0,dtype='d');self.std=np.maximum(e.std(0,dtype='d'),1e-8)
       f=np.column_stack((f,((e-self.mu)/self.std).astype('f')))
    return f,l,h

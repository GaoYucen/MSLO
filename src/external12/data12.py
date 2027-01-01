from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import sys,hashlib,subprocess,shutil,time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
root=Path.home().joinpath('research/distance/research_validation/multi_source/external12')
temp=Path('/tmp/distance-validation-20261209')
native=Path('/tmp/lide-directed-bench/native')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(g,home):
 avoid=[]
 if g=='FLA':
    p=temp/'FLA'
    assert sha(p/'graph.bin')=='ba44279d736651846d724bb53326c6d6ebb272baf7a292b4f90b414ff48cce76'
    for k in ['graph.bin','cch-coordinates.bin']:shutil.copyfile(p/k,home/k)
    old=temp/'original/FLA_native_directed_uniform500k.npz'
    assert sha(old)=='aa65f67331b17373df77ffbb625756201e8d46717120204e519bc195948d617b'
    with np.load(old) as f:avoid.extend(f[k][:,:2] for k in ('train','validation','test'))
    for k in ['transfer63/FLA/test.npy','transfer63/FLA/robust.npy','fast_pairs/FLA_test.npy']:
       avoid.append(np.load(k)[:,:2])
    print('historical',sum(map(len,avoid)))
 else:
    assert g=='SYD'
    src=native.parent/'input'
    for name,digest in [('net','7621406b432626faab928cee694363b138cd3a0c'),('node','8bc5225daab6caa2e65403ce5b8d364a48041762')]:
       p=src/f'Sydney_{name}.tntp';raw=p.read_bytes()
       assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==digest
       shutil.copyfile(p,home/p.name);print(p,sha(p))
    lines=[z.split() for z in (home/'Sydney_net.tntp').read_text().splitlines() if z.strip() and z.strip()[0].isdigit()]
    assert len(lines)==75379
    u,v,w=np.array([(int(a[0])-1,int(a[1])-1,round(float(a[4])*60000)) for a in lines],'i8').T
    assert min(w)>0
    ids=np.flatnonzero((u>=3264)&(v>=3264)&(u!=v))
    ids=ids[np.lexsort((w[ids],v[ids],u[ids]))]
    ix=ids[np.r_[True,np.diff(u[ids]*33113+v[ids])!=0]]
    G=csr_matrix((w[ix],(u[ix],v[ix])),shape=(33113,33113))
    _,cc=connected_components(G,connection='strong');keep=np.flatnonzero(cc==np.bincount(cc).argmax())
    G=G[keep][:,keep].tocoo();n=len(keep);assert n==29405
    with (home/'graph.bin').open('wb') as f:
       np.array([n,G.nnz],'u4').tofile(f);np.c_[G.row,G.col,G.data].astype('u4').tofile(f)
    xy=np.loadtxt(home/'Sydney_node.tntp',skiprows=1)
    np.testing.assert_array_equal(np.sort(xy[:,0]),np.arange(1,33114))
    xy=xy[np.argsort(xy[:,0])][keep,1:];xy[:,0]*=np.cos(np.radians(xy[:,1].mean()))
    (xy-xy.mean(0)).T.astype('f').tofile(home/'cch-coordinates.bin');np.save(home/'nodes.npy',keep)
 raw=np.fromfile(home/'graph.bin','u4');n,m=map(int,raw[:2]);s,t,w=raw[2:].reshape(-1,3).T
 G=csr_matrix((w,(s,t)),shape=(n,n));assert G.nnz==m and w.min()>0
 print(g,n,m,'asymmetric',(G!=G.T).nnz,sha(home/'graph.bin'))
 for k in ['CH','CCH']:
    t=time.perf_counter();subprocess.run([native,'build',home,k],check=True)
    print(k,time.perf_counter()-t,(home/('CH.bin' if k=='CH' else 'CCH-perfect.bin')).stat().st_size)
 return avoid
import ctypes as ct
sys.path.insert(0,'transfer63')
from partition import partition
from scipy.sparse.csgraph import dijkstra
P=ct.c_void_p;I=ct.c_uint
L=ct.CDLL(str(_native / 'lide-transferscd.dylib'))
for f,ins,ret in [(L.init,[ct.c_char_p],P),(L.release,[P],None),(L.distances,[P,I,P],None),(L.diverse,[P,P,I,I,P],None),(L.encode,[P,P,I,I,P],None),(L.query_init,[P],P),(L.query_free,[P],None),(L.pointquery,[P,P,I,P],None)]:
 f.argtypes=ins;f.restype=ret
def make(home,avoid):
 n=int(np.fromfile(home/'graph.bin','u4',1)[0]);N=(n+127)//128
 t=time.perf_counter()
 p=np.random.default_rng(561807).integers(n,size=(350000,2))
 p=p[p[:,0]!=p[:,1]]
 key=np.minimum(*p.T)*n+np.maximum(*p.T)
 if avoid:
    x,y=np.vstack(avoid).astype('i8').T
    past=np.minimum(x,y)*n+np.maximum(x,y)
    good=~np.isin(key,past);key=key[good];p=p[good]
 p=np.ascontiguousarray(p[np.sort(np.unique(key,return_index=True)[1])[:330000]],'u4')
 assert len(p)==330000
 def query(kind):
    ch=L.init(bytes(home/(kind+'.bin')));q=L.query_init(ch);d=np.empty(len(p),'u4')
    L.pointquery(q,p.ctypes.data,len(p),d.ctypes.data)
    L.query_free(q);L.release(ch)
    return d
 d=query('CH');np.testing.assert_array_equal(d,query('CCH-perfect'))
 assert d.min()>0 and d.max()<2**26
 for name,z in zip(['train','valid','test'],np.split(np.c_[p,d].astype('i8'),[200000,230000])):
    np.save(home/(name+'.npy'),z)
    print(name,len(z),hashlib.sha256(z.tobytes()).hexdigest(),flush=True)
 ch=L.init(bytes(home/'CH.bin'))
 first=np.empty((32,2,n),'u4')
 ids=np.zeros(640,'u4');best=np.full(n,2**30,'i4')
 for j in range(32):
    ids[j]=best.argmax();L.distances(ch,int(ids[j]),first[j].ctypes.data)
    best=np.minimum(best,first[j,0]+first[j,1])
 order=partition(np.ascontiguousarray(first.reshape(64,n).T,'i4'),128)[0].astype('u4')
 np.save(home/'order.npy',order)
 L.diverse(ch,ids.ctypes.data,640,65536,p.ctypes.data)
 assert len(np.unique(ids))==640
 np.save(home/'ids.npy',ids)
 data=np.empty((2,n),'u4');mx=0
 a,b,w=np.fromfile(home/'graph.bin','u4')[2:].reshape(-1,3).T
 G=csr_matrix((w,(a,b)),shape=(n,n))
 for i in np.arange(0,len(p),33000):assert dijkstra(G,indices=p[i,0])[p[i,1]]==d[i]
 for j,v in enumerate(ids):
    L.distances(ch,int(v),data.ctypes.data)
    if j in [0,32,223,400,639]:
       for r,g in enumerate([G,G.T.tocsr()]):np.testing.assert_array_equal(data[r],dijkstra(g,indices=int(v)))
    mx=max(mx,int(data.max()))
 h=mx//8192+1
 assert mx<2**26
 np.save(home/'step.npy',h)
 print('Dijkstra verified, max step',mx,h,time.perf_counter()-t,flush=True)
 codes=np.memmap(home/'codes.bin',mode='w+',dtype='u1',shape=(640,2,N,140))
 for j,v in enumerate(ids):
    L.distances(ch,int(v),data.ctypes.data)
    L.encode(data.ctypes.data,order.ctypes.data,n,h,codes[j].ctypes.data)
 codes.flush();L.release(ch)
 print('done',codes.nbytes,time.perf_counter()-t,flush=True)
if __name__=='__main__':
 g=sys.argv[1];home=root/g;home.mkdir(parents=True,exist_ok=False)
 avoid=prepare(g,home)
 make(home,avoid)

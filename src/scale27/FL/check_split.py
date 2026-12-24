"""Independent CH labels for the uniform split, plus Dijkstra spot checks."""
from variants import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
n,m=map(int,np.fromfile(folder/'graph.bin','u4',2))
def key(x):
 a,b=x[:,:2].astype('i8').T
 return np.minimum(a,b)*n+np.maximum(a,b)
used=set(key(np.vstack([np.load(folder/(k+'.npy')) for k in ('train','valid','test')])).tolist())
pairs=[]
for a,b in np.random.default_rng(704921).integers(n,size=(120000,2)):
 k=min(a,b)*n+max(a,b)
 if a==b or k in used:continue
 pairs.append((a,b));used.add(k)
 if len(pairs)==100000:break
p=np.array(pairs,'u4');y=np.empty(len(p),'u4')
L=data12.L;ch=L.init(bytes(folder/'CH.bin'));tmp=L.query_init(ch)
L.pointquery(tmp,p.ctypes.data,len(p),y.ctypes.data)
L.query_free(tmp);L.release(ch)
assert 0<y.min()<=y.max()<2**26
u,v,w=np.fromfile(folder/'graph.bin','u4')[2:].reshape(-1,3).T
a=csr_matrix((w,(u,v)),shape=(n,n));assert a.nnz==m
samples=[]
for j in (0,33333,66666,99999):
 val=dijkstra(a,indices=int(p[j,0]))[p[j,1]]
 assert val==y[j]
 samples.append([j,int(val)])
z=np.c_[p,y].astype('i8');np.save(folder/'independent.npy',z)
save(folder/'independent.json',dict(query=digest(z),samples=samples,minimum=int(y.min()),maximum=int(y.max())))

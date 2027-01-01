from pathlib import Path
import numpy as np,subprocess,hashlib,time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
folder=Path('new_roads/CT')
native=Path('/tmp/lide-directed-bench/native')
def graph(raw=Path("new_roads/raw/CT")):
 with open(raw.with_suffix('.arcs'),'rb') as f:
    n,m=np.fromfile(f,'u4',2).tolist()
    a,b,w=np.fromfile(f,'u4',3*m).reshape(-1,3).T
    latlon=np.fromfile(f,'d').reshape(n,2)
 G=csr_matrix((w,(a,b)),shape=(n,n));assert G.nnz==m and w.min()>0
 _,cc=connected_components(G,connection='strong')
 ids=np.flatnonzero(cc==np.bincount(cc).argmax())
 G=G[ids][:,ids];a,b=G.nonzero()
 with open(folder/'graph.bin','wb') as f:
    np.asarray([len(ids),len(a)],'u4').tofile(f)
    np.c_[a,b,G.data].astype('u4').tofile(f)
 latlon[ids].T.astype('f4').tofile(folder/'cch-coordinates.bin')
 np.save(folder/'component.npy',ids)
 print('scc',G.shape,G.nnz,'asymmetric entries',(G!=G.T).nnz,flush=True)
 for p in [raw.with_suffix('.osm.pbf'),folder/'graph.bin']:
    print(p,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
 graph()
 for kind in ['CH','CCH']:
    t=time.perf_counter()
    subprocess.run([native,'build',folder,kind],check=True)
    print(kind,time.perf_counter()-t,flush=True)

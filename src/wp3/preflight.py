from variants import *
from types import SimpleNamespace
import json
n=int(np.fromfile(folder/'graph.bin','u4',1)[0]);M=ct.CDLL('/tmp/wp3wide.dylib')
for name,types,ret in [('allocate',[I],P),('encode',[P,P,I],I),('finish',[P],None),('query',[P,P,P,I,P],None)]:exact12.func(M,name,types,ret)
exact12.mc=M;t=now();z=exact12.merged(SimpleNamespace(home=folder));dt=now()-t
v=np.load(folder/'valid.npy');od=np.ascontiguousarray(v[:,:2],'u4');y=np.empty(len(v),'u4')
tmp=M.allocate(n);M.query(tmp,*args(z,od),len(y),y.ctypes.data)
np.testing.assert_array_equal(y,v[:,2]);M.finish(tmp)
res=dict(seconds=dt,bytes=len(z),sha=digest(z),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
print(res);save(folder/'check.json',res)

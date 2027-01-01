from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import numpy as np
import ctypes as ct
P=ct.c_void_p;I=ct.c_int
def args(*xs):
 assert all(x.flags.c_contiguous for x in xs)
 return [x.ctypes.data for x in xs]
D=ct.CDLL(str(_native / 'lide-scd.dylib'))
for fn,ins,res in [(D.encode_table,[P,I,P,I,P],I),(D.verify_table,[P,P,I],None),(D.predict,[P,P,I,P,P],None)]:
 fn.argtypes=ins;fn.restype=res
def compress(a,k,verify=False):
 buf=np.empty(len(a)+1048576,'u1');counters=np.zeros(3,'u8')
 size=D.encode_table(a.ctypes.data,k,buf.ctypes.data,len(buf),counters.ctypes.data)
 assert 0<size<=len(buf)
 z=buf[:size].copy()
 if verify:D.verify_table(*args(a,z),len(z))
 return z,counters

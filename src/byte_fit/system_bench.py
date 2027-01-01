from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from eval_budget import *
def chread(home):
 a=ct.CDLL(str(_native / 'lide-chlite.dylib'))
 for fn,ins,ret in [(a.init,[ct.c_char_p],P),(a.release,[P],None),(a.serialize,[P,P],ct.c_size_t),(a.restore,[P],P),(a.query_init,[P],P),(a.query_free,[P],None),(a.pointquery,[P,P,I,P],None)]:
    fn.argtypes=ins;fn.restype=ret
 ch=a.init(bytes(home/'CH.bin'))
 buf=np.empty(a.serialize(ch,None),'u4');a.serialize(ch,buf.ctypes.data);a.release(ch)
 return a,buf
def bench(s,tables,q):
 n=s.n
 a,buf=chread(s.home);ch=a.restore(buf.ctypes.data);proxy=a.query_init(ch)
 c=ct.CDLL(str(_native / 'lide-smallch.dylib'))
 for fn,ins,ret in [(c.allocate,[I],P),(c.encode,[P,P,I],I),(c.finish,[P],None),(c.query,[P,P,P,I,P],None)]:
    fn.argtypes=ins;fn.restype=ret
 z=np.zeros(2*buf.nbytes,'u1');size=c.encode(*args(buf,z),len(z));z=z[:size].copy()
 print('raw bytes',buf.nbytes,flush=True)
 print('packed',size,size/n,hashlib.sha256(z).hexdigest(),flush=True)
 m=ct.CDLL(str(_native / 'lide-mergedch.dylib'))
 for fn,ins,ret in [(m.allocate,[I],P),(m.encode,[P,P,I],I),(m.finish,[P],None),(m.query,[P,P,P,I,P],None)]:
    fn.argtypes=ins;fn.restype=ret
 merged=np.zeros(2*buf.nbytes,'u1');size=m.encode(*args(buf,merged),len(merged));merged=merged[:size].copy()

 print('merged',size,size/n,hashlib.sha256(merged).hexdigest(),flush=True)
 del buf
 scratch=c.allocate(n);other=m.allocate(n)
 pairs=np.ascontiguousarray(q[:,:2],'u4');dist=np.empty(len(q),'u4');y=np.zeros(len(q),'d')
 def call(key,i,count):
    ptr=pairs.ctypes.data+8*i
    if key=='ch':a.pointquery(proxy,ptr,count,dist.ctypes.data+4*i)
    elif key=='compact':c.query(scratch,z.ctypes.data,ptr,count,dist.ctypes.data+4*i)
    elif key=='merged':m.query(other,merged.ctypes.data,ptr,count,dist.ctypes.data+4*i)
    else:D.predict(tables[key].ctypes.data,ptr,count,None,y.ctypes.data+8*i)
 names=list(tables)+['ch','compact','merged']
 refs={}
 for key in names:
    dist.fill(0);call(key,0,len(q))
    if key in tables:
       refs[key]=score(s,tables[key],q)
       np.testing.assert_array_equal(refs[key],y)
       print(key,len(tables[key]),100*np.mean(abs(y/q[:,2]-1)),flush=True)
    else:np.testing.assert_array_equal(dist,q[:,2]);print(key,'verified',flush=True)
 for bsz,lim in [(1024,65536),(1,4096)]:
    times={key:[] for key in names};rng=np.random.default_rng(6821)
    for rep in range(5):
       for i in range(0,lim,bsz):
          for key in rng.permutation(names):
             t=time.perf_counter_ns();call(key,i,bsz)
             elapsed=time.perf_counter_ns()-t
             times[key].append(elapsed/bsz)
             if bsz==1:
                if key in tables:assert refs[key][i]==y[i]
                else:assert dist[i]==q[i,2]
             elif key in tables:np.testing.assert_array_equal(refs[key][i:i+bsz],y[i:i+bsz])
             else:np.testing.assert_array_equal(dist[i:i+bsz],q[i:i+bsz,2])
    np.savetxt(s.dst/f'system_{bsz}.csv',np.stack(list(times.values()),1),fmt='%d' if bsz==1 else '%.4f',delimiter=',',header=','.join(times),comments='')
    for key,v in times.items():print(bsz,key,'ns',np.median(v),np.quantile(v,.95),flush=True)
 a.query_free(proxy);a.release(ch);c.finish(scratch);m.finish(other)
def run(city):
 s=Front(city);q=qry(s)
 assert hashlib.sha256(q.tobytes()).hexdigest() in (s.dst/'test.log').read_text()
 f=json.loads((s.dst/'frozen.json').read_text())['selected']
 tables={}
 for k in ['bound','flex','pair']:
    tables[k]=assemble(s,f[k]['file'])
    assert hashlib.sha256(tables[k]).hexdigest()==f[k]['sha']
 bench(s,tables,q)
if __name__=='__main__':run(sys.argv[1])

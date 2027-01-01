from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
"""Training-free diagnostic on validation only, including exact detour via the winning source."""
from calibrate9 import *
lib=ct.CDLL(str(_native / 'lide-transferscd.dylib'))
winners=ct.CDLL(str(_native / 'lide-winner.dylib')).winners
for fn,ins,ret in [(lib.init,[ct.c_char_p],P),(lib.release,[P],None),(lib.distances,[P,I,P],None),(winners,[P,P,I,P],None)]:
 fn.argtypes=ins;fn.restype=ret
def analyze(s,base=folder,methods=("legacy","aware")):
 f=base/s.name
 ids=np.load('block_learning/ids.npy' if s.name=='CT' else s.home/'ids.npy')
 q=s.V;od=np.ascontiguousarray(q[:,:2],'u4')
 src,dst,d=q.astype('i8').T;data={}
 for m in methods:
    r=min((read(p) for p in f.glob(m+'_*.json')),key=lambda x:(x['valid'],x['bytes']))
    a,t,b=load(s,r,base);x=tree.get(a,q);raw,_=tree.facts(s,a,q)
    z=np.zeros((len(q),6),'i4')
    winners(a.ctypes.data,od.ctypes.data,len(q),z.ctypes.data)
    j,h,u,w,c,alt=z.T
    np.testing.assert_array_equal(u,raw[:,1]);np.testing.assert_array_equal(w.astype('f'),x[:,11])
    g=np.load(f/r['file'])['g'];ix=g[j,h];assert ix.min()>=0
    data[m]=(ids[ix],z.astype('i8'),np.zeros(len(q),'i8'),r['file'],tree.check(a,t,x,raw,q))
 ch=lib.init(bytes(s.home/'CH.bin'));one=np.empty((2,s.n),'u4')
 for v in np.unique(np.concatenate([z[0] for z in data.values()])):
    lib.distances(ch,int(v),one.ctypes.data)
    for vs,z,path,_,_ in data.values():
       ix=vs==v;path[ix]=one[1,src[ix]].astype('i8')+one[0,dst[ix]]
 lib.release(ch)
 rows={}
 for m,(vs,z,path,name,pred) in data.items():
    j,h,u,w,c,alt=z.T
    assert ((d<=path)&(path<=u)&(u-path<=w)).all()
    def pct(t):return 100*t.mean()
    row=dict(file=name,n=len(d),sources=len(np.unique(vs)),exact_route=pct(path==d),upper=pct((u-d)/d),detour=pct((path-d)/d),quant=pct((u-path)/d),ties=pct(c>1),diff_width=pct(alt>0))
    loss=abs(pred/d-1);miss=path>d
    row.update(valid=pct(loss),miss_share=100*loss[miss].sum()/loss.sum(),miss_mre=pct(loss[miss]),hit_mre=pct(loss[~miss]))
    assert abs(row['valid']-read(f/'frozen.json')[m]['valid'])<1e-9
    assert abs(row['upper']-row['detour']-row['quant'])<1e-10
    print(s.name,m,row,flush=True);rows[m]=row
 save(f/'routes.json',rows)
if __name__=='__main__':
 for g in sys.argv[1:]:analyze(graph(g))

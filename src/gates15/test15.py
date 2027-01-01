from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from fit15 import *
lib15=ct.CDLL(str(_native / 'lide-replay15.dylib'))
replay=lib15.replay15;replay.argtypes=[P]*6+[I,P,I];replay.restype=None
comparisons=[('risk','base',10),('risk','proxy',10),('proxy','base',1),('risk_fixed','base',1),('proxy_fixed','base',1),('risk','risk_fixed',1)]
def lock15():
 assert lock14()==read(here/'lock.json')
 files=[here/'lock.json']+[out15/x for x in ['PLAN.md','local.cpp','fit15.py','test15.py','replay.cpp']]
 files+=[out15/g/x for g in graphs for x in ['moves.npz','frozen.json','proxy.npy','risk.npy']]
 return {str(p):sha(p) for p in files}
def rebuild15(s,verify):
 f=out15/s.name;rec=read(f/'frozen.json')
 v,t,g,b,z=setup(s)
 with np.load(f/'moves.npz') as nt:tr=nt['tr']
 assert digest(v)==rec['sha'] and digest(g.tobytes()+b.tobytes())==rec['groups']
 yield 'base',v,t,rec['base']
 order=np.ascontiguousarray(s.order,'u4')
 for i,m in enumerate(['proxy','risk']):
    o=v.copy()
    replay(*args(v,s.pool,g,b,order,tr),i,o.ctypes.data,int(verify))
    assert digest(o)==rec[m]['source']
    yield m+'_fixed',o,t,rec[m]['fixed']
    p=np.load(f/(m+'.npy'));new=pack(o,p)
    assert digest(new)==rec[m]['sha'] and len(new)==rec['size']
    yield m,new,p,rec[m]['calibrated']
def measure(s):
 f=out15/s.name;ex=Exact(s);assert ex.meta()==read(exp/s.name/'exact.json')
 p=points(s,ex,True,(1519201,100000))
 q=labels(ex,p);ex.check(q,True);ex.close()
 d=q[:,2];assert d.min()>0 and d.max()<2**26
 print(s.name,len(q),digest(q),'CH CCH HHL merged verified',flush=True)
 rows=[];loss={};size=set()
 for k,v,t,r in rebuild15(s,True):
    np.testing.assert_allclose(stats(s,v),r,rtol=1e-10)
    size.add(len(v));assert len(v)<=s.n*14
    x,raw,y=get(v,q);l,u=raw.T
    np.testing.assert_array_equal(y,l+np.minimum(u-l,l)*tree.apply(x,t).astype('d'))
    e=loss[k]=100*abs(y/d-1)
    row=[k,len(v),*r,e.mean(),np.median(e),np.quantile(e,.99),np.mean(e>5)*100,e.max(),100*np.mean((u-l)/d),100*np.mean((d-l)/d),100*np.mean((u-d)/d),digest(v),digest(y)]
    rows.append(row);print(*row[:10],flush=True)
 assert len(size)==1
 with (f/'scores.csv').open('w') as fp:
    w=csv.writer(fp);w.writerow('method bytes train_pct valid_pct mre_pct median_pct p99_pct above5_pct max_pct gap_pct lower_pct upper_pct model_sha pred_sha'.split());w.writerows(rows)
 compare(q,loss,comparisons,f/'deltas.csv')
if __name__=='__main__':
 if sys.argv[1]=='freeze':
    with (out15/'lock.json').open('x') as fp:json.dump(lock15(),fp,indent=1)
 else:
    assert lock15()==read(out15/'lock.json')
    measure(make(sys.argv[1]))

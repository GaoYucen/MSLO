from exact12 import *
from points11 import path
from score10 import compare
def queries(s):
 if s.name in cities:
    for g in cities:
       for m in ['legacy','dual']:assert (exp/g/(m+'_frozen.json')).exists()
    q=np.load(s.home/'test.npy')
    for t in [s.T,s.V,q]:assert digest(t) in (s.dst/'data.log').read_text()
    a,b=np.vstack([s.T,s.V,q])[:,:2].T;assert np.all(a!=b)
    assert len(np.unique(np.minimum(a,b)*s.n+np.maximum(a,b)))==330000
 else:
    q=np.load(path(s));assert digest(q) in (directory/s.name/'points.log').read_text()
 assert len(q)==100000
 return q
def timed(f,q,ex,tables,refs):
 keys=['hhl','rk','merged']+list(tables);m=len(keys)
 ctx=np.array([ex.h.ctypes.data,ex.buf,ex.z.ctypes.data]+[a.ctypes.data for a in tables.values()]+[ex.tmp],np.uintp)
 ref=np.array([0]*3+[refs[k].ctypes.data for k in tables],np.uintp)
 od=np.ascontiguousarray(q[:,:2],'u4');d=np.ascontiguousarray(q[:,2],'u4')
 with (f/'timing.csv').open('w') as fp:
    w=csv.writer(fp);w.writerow('method batch calls median_us p95_us mean_us'.split())
    for batch,n in [(1024,65536),(1,8192)]:
       times=np.empty((m,3,n//batch),'d')
       bench(n,batch,3,m,*args(od,d,ctx,ref),hub,rk.pointquery,mc.query,cx.queryprefix,times.ctypes.data)
       assert np.all(times>0)
       np.savez_compressed(f/f'times_{batch}.npz',**dict(zip(keys,times)))
       for key,v in zip(keys,times):
          row=[key,batch,v.size,*(np.quantile(v,[.5,.95])/1000),np.mean(v)/1000]
          w.writerow(row);print(*row,flush=True)
def test(g):
 s=make(g);q=queries(s);d=np.ascontiguousarray(q[:,2])
 ex=Exact(s);f=exp/g;ex.check(q,True)
 meta=read(f/'exact.json');assert meta==ex.meta()
 print(g,'test',digest(q),flush=True)
 errs={};rows=[];tabs={};refs={}
 def add(name,sz,h,y,valid=''):
    e=errs[name]=100*abs(y/d-1)
    assert e.max()<=100+1e-10 and y.shape==d.shape
    row=[name,sz,sz/s.n,valid,e.mean(),np.median(e),np.quantile(e,.99),np.mean(e>5)*100,e.max(),h,digest(y)]
    rows.append(row);print(*row[:7],flush=True)
 for m,(sz,h) in meta.items():add(m,sz,h,d)
 for method in (['legacy','dual'] if g in cities else ['legacy']):
    if g in cities:
       items=read(f/(method+'_frozen.json'));rec=items.pop('base')
       a,t,b=load(s,rec,exp);home=f;stem=method+'_'
       add(method+'_base',len(b),digest(b),tree.run(b,q),rec['valid'])
    else:
       items=read(directory/g/'frozen.json');b,rec=original(s)
       with (directory/g/'scores.csv').open() as fp:old={r['method']:r for r in csv.DictReader(fp)}
       home=directory/g;stem=''
    for k,r in items.items():
       key=method+'_'+k
       tmp,hist=compress11(s,b,r['mode'],r['budget'],False)
       t=np.load(home/(stem+k+'.npy'));v=pack(tmp,t)
       assert digest(v)==r['sha'] and r['hist']==hist and len(v)==r['size']<=r['budget']*s.n
       x,rt,y=get(v,q);l,u=rt.T
       np.testing.assert_array_equal(y,l+np.minimum(l,u-l)*tree.apply(x,t).astype('d'))
       if g not in cities:assert digest(y)==old[k]['predictions_sha']
       add(key,len(v),digest(v),y,r['valid'])
       if k in ('span14','active14'):tabs[key]=v;refs[key]=y
 with (f/'scores.csv').open('w') as fp:
    w=csv.writer(fp);w.writerow('method bytes bpn valid_pct mre_pct median_pct p99_pct above5_pct max_pct model_sha predictions_sha'.split());w.writerows(rows)
 if g in cities:
    pairs=[('legacy_span14','dual_span14',6),('legacy_span14','legacy_flat14',6),('legacy_active14','legacy_span14',6),('legacy_base','dual_base',1),('legacy_span18','dual_span18',1)]
    compare(q,errs,pairs,f/'deltas.csv')
 timed(f,q,ex,tabs,refs);ex.close()
if __name__=='__main__':
 for g in sys.argv[1:]:test(g)

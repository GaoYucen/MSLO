from share13 import *
from test12 import Exact,timed,compare,rk,csr_matrix,dijkstra,sha
def lock():
 files=[dst/v for v in ['PLAN.md','fit13.py','share13.py','trie.cpp','test13.py','check13.cpp']]
 for g in gs:
    for m in arms:
       for name in ['chosen','local','global']+[f'{r}_{i}' for r in [100,80] for i in range(7)]:
          files.append(dst/g/f'{m}_{name}.json')
          if name!='chosen':files.append(dst/g/f'{m}_{name}.npy')
 return {str(p):sha(p) for p in files}
def key(s,q):
 a,b=q[:,:2].astype('i8').T
 return np.minimum(a,b)*s.n+np.maximum(a,b)
def truth(s,p):
 a=rk.init(bytes(s.home/'CH.bin'));buf=rk.query_init(a)
 d=np.zeros(len(p),'u4');rk.pointquery(buf,p.ctypes.data,len(p),d.ctypes.data)
 rk.query_free(buf);rk.release(a)
 assert min(d)>0 and max(d)<2**26
 return np.c_[p,d].astype('i8')
def sample(s,checked=True):
 past=[s.T,s.V,np.load(s.home/'test.npy')]
 def draw(seed,n):
    avoid=np.concatenate([key(s,z) for z in past])
    a=np.random.default_rng(seed).integers(s.n,size=(n+10000,2))
    a=a[(a[:,0]!=a[:,1])&~np.isin(key(s,a),avoid)]
    p=np.ascontiguousarray(a[np.sort(np.unique(key(s,a),return_index=True)[1])[:n]],'u4')
    assert len(p)==len(np.unique(key(s,p)))==n and not np.isin(key(s,p),avoid).any()
    return p
 if s.name=='VT':
    for seed,n,log in [(1583961,100000,'detour/VT/test.log'),(83410952,1000000,'detour/VT/million.log'),(1098458,100000,'prefix/VT/points.log')]:
       p=draw(seed,n)
       if checked:assert digest(truth(s,p)) in Path(log).read_text()
       past.append(p)
 else:
    for q in past:assert digest(q) in (exp/s.name/'data.log').read_text()
    if s.name=='FLA':
       orig=s.home/'FLA_native_directed_uniform500k.npz'
       assert sha(orig)=='aa65f67331b17373df77ffbb625756201e8d46717120204e519bc195948d617b'
       with np.load(orig) as z:past.extend(z[k] for k in ['train','validation','test'])
       past.extend(np.load(p) for p in ['transfer63/FLA/test.npy','transfer63/FLA/robust.npy','fast_pairs/FLA_test.npy'])
 return draw(1310041,100000)
def makepoints(s):
 f=dst/s.name;p=sample(s);q=truth(s,p)
 raw=np.fromfile(s.home/'graph.bin','u4');u,v,w=raw[2:].reshape(-1,3).T
 G=csr_matrix((w,(u,v)),shape=(s.n,s.n))
 for a,b,d in q[::10000]:assert dijkstra(G,indices=int(a))[b]==d
 print(s.name,'fresh uniform',digest(q),'ten Dijkstra passed',flush=True)
 return q
def tables(s,m):
 f=dst/s.name;records=read(f/(m+'_chosen.json'))
 for name in ['old','chosen']:
    r=records[name];b,p,v=rebuild(s,r)
    yield m+'_'+name,r,v,p
 for name in ['local','global']:
    k=m+'_'+name;z=read(f/(k+'.json'));p=np.load(f/(k+'.npy'))
    assert z['source']==digest(v)
    o,h=encode(s,b,v,z['mode'],False);assert h==z['stats']
    yield k,z,pack(o,p),p
def test(s):
 f=dst/s.name;q=makepoints(s);d=q[:,2]
 ex=Exact(s);ex.check(q,True);assert ex.meta()==read(exp/s.name/'exact.json')
 rows=[];losses={};tabs={};refs={}
 for m in arms:
    for k,z,v,p in tables(s,m):
       assert digest(v)==z['sha'] and len(v)==z['size']<=14*s.n
       x,raw,y=get(v,q);l,u=raw.T
       np.testing.assert_array_equal(y,l+np.minimum(u-l,l)*tree.apply(x,p).astype('d'))
       e=losses[k]=100*abs(y/d-1);assert e.max()<=100
       row=[k,len(v),z['valid'],e.mean(),np.quantile(e,.99),np.mean(e>5)*100,e.max(),np.mean((u-l)/d)*100,z['sha'],digest(y)]
       print(*row[:8],flush=True);rows.append(row)
       if k.endswith(('_global','_chosen')):tabs[k]=v;refs[k]=y
 with (f/'scores.csv').open('w') as out:
    w=csv.writer(out);w.writerow('method bytes valid_pct mre_pct p99_pct above5_pct max_pct gap_pct model_sha pred_sha'.split());w.writerows(rows)
 pairs=[('legacy_chosen','legacy_old',6),('legacy_chosen','dual_chosen',6)]
 pairs+=[(m+'_global',m+'_chosen',6) for m in arms]
 pairs+=[('dual_chosen','dual_old',1),('legacy_global','dual_global',1)]
 pairs+=[(m+'_local',m+'_chosen',1) for m in arms]+[(m+'_global',m+'_local',1) for m in arms]
 compare(q,losses,pairs,f/'deltas.csv')
 timed(f,q,ex,tabs,refs);ex.close()
if __name__=='__main__':
 if sys.argv[1]=='freeze':
    with (dst/'lock.json').open('x') as fp:json.dump(lock(),fp,indent=1)
 else:
    assert read(dst/'lock.json')==lock()
    test(make(sys.argv[1]))

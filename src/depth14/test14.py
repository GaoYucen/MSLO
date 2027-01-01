from fit14 import *
def lock14():
 frozen13()
 files=[here/k for k in ['same.cpp','exact.h','fit14.py','test14.py','PLAN.md','check.cpp','crosscheck.cpp']]
 files+=[dst/'lock.json',dst/'extra_lock.json']
 for g in graphs:
    for m in methods14(g):
       files.extend(here/g/(m+x) for x in ('.npy','.json'))
 return {str(p):sha(p) for p in files}
def labels(ex,p):
 d=np.zeros(len(p),'u4');hub(*args(ex.h,p),len(p),d.ctypes.data)
 return np.c_[p,d].astype('i8')
def points(s,ex,verify=True,more=None):
 g=s.name;past=[s.T,s.V,np.load(s.home/'test.npy')]
 def draw(seed,n):
    avoid=np.concatenate([key(s,z) for z in past])
    a=np.random.default_rng(seed).integers(s.n,size=(n+10000,2))
    a=a[(a[:,0]!=a[:,1])&~np.isin(key(s,a),avoid)]
    p=np.ascontiguousarray(a[np.sort(np.unique(key(s,a),return_index=True)[1])[:n]],'u4')
    assert len(p)==len(np.unique(key(s,p)))==n and not np.isin(key(s,p),avoid).any()
    return p
 def add(seed,log,n=100000):
    p=draw(seed,n)
    if verify:assert digest(labels(ex,p)) in Path(log).read_text(),log
    past.append(p)
 if g=='CT':
    rng=np.random.default_rng(85273)
    past.append(np.vstack([np.c_[np.full(256,x),rng.choice(s.n,256,replace=False)] for x in rng.choice(s.n,96,replace=False)]))
    for seed,log in [(687137,'block_learning/test.log'),(278141,'block_learning/test32.log'),(876413,'shared_codes/test.log')]:add(seed,log)
 if g in extra:
    for seed,log in zip([903117,4301728,8724603,1627304,338027],['test','island_test','starts_test','low_test','hits_test']):add(seed,s.dst/(log+'.log'))
    for seed,path in zip([792031,679221,998173,620349],['exchange','renewal','outside','joint']):add(seed,Path(path)/g/'test.log')
 if g not in cities:
    add(1583961,Path('detour')/g/'test.log')
    add(83410952,Path('detour')/g/'million.log',1000000)
    add(1098458,directory/g/'points.log')
 else:
    for q in past:assert digest(q) in (exp/g/'data.log').read_text()
    if g=='FLA':
       orig=s.home/'FLA_native_directed_uniform500k.npz'
       assert sha(orig)=='aa65f67331b17373df77ffbb625756201e8d46717120204e519bc195948d617b'
       with np.load(orig) as z:past.extend(z[k] for k in ['train','validation','test'])
       past.extend(np.load(p) for p in ['transfer63/FLA/test.npy','transfer63/FLA/robust.npy','fast_pairs/FLA_test.npy'])
 add(1310041,dst/g/'test.log')
 if more is not None:
    add(1407263,here/g/'test.log',200000)
    return draw(*more)
 return draw(1407263,200000)
def models(s,m):
 b,v,p,r,k,z=inputs14(s,m)
 yield m+'_span',v,p,r
 a,h=equal14(s,b,v,False);u=read(here/s.name/(m+'.json'));t=np.load(here/s.name/(m+'.npy'))
 assert u['stats']==h and u['source']==r['sha'] and u['cross']==z['sha']
 yield m+'_same',pack(a,t),t,u
 a,h=encode(s,b,v,1,False);assert z['stats']==h
 t=np.load(dst/s.name/(k+'.npy'))
 yield m+'_cross',pack(a,t),t,z
def measure(s):
 f=here/s.name;ex=Exact(s);assert ex.meta()==read(exp/s.name/'exact.json')
 p=points(s,ex);q=truth(s,p);ex.check(q,True);d=q[:,2]
 raw=np.fromfile(s.home/'graph.bin','u4');a,b,w=raw[2:].reshape(-1,3).T
 G=csr_matrix((w,(a,b)),shape=(s.n,s.n))
 for x,y,val in q[::20000]:assert dijkstra(G,indices=int(x))[y]==val
 print(s.name,len(q),digest(q),'CH CCH HHL merged validated and 10 Dijkstra',flush=True)
 rows=[];loss={};tabs={};refs={};pairs=[]
 for m in methods14(s.name):
    for k,v,t,z in models(s,m):
       assert len(v)==z['size']<=14*s.n and digest(v)==z['sha']
       x,r,y=get(v,q);l,u=r.T
       np.testing.assert_array_equal(y,l+np.minimum(u-l,l)*tree.apply(x,t).astype('d'))
       e=loss[k]=100*abs(y/d-1)
       row=[k,len(v),z['valid'],e.mean(),np.median(e),np.quantile(e,.99),np.mean(e>5)*100,e.max(),100*np.mean((u-l)/d),100*np.mean((d-l)/d),100*np.mean((u-d)/d),z['sha'],digest(y)]
       rows.append(row);print(*row[:9],flush=True)
       if m=='legacy':tabs[k]=v;refs[k]=y
    pairs.extend([(m+'_cross',m+'_same',5 if m=='legacy' else 3),(m+'_same',m+'_span',1),(m+'_cross',m+'_span',1)])
 if s.name in gs:pairs.append(('legacy_cross','dual_cross',1))
 with (f/'scores.csv').open('w') as out:
    writer=csv.writer(out);writer.writerow('method bytes valid_pct mre_pct median_pct p99_pct above5_pct max_pct gap_pct lower_pct upper_pct model_sha pred_sha'.split());writer.writerows(rows)
 compare(q,loss,pairs,f/'deltas.csv')
 timed(f,q,ex,tabs,refs);ex.close()
if __name__=='__main__':
 if sys.argv[1]=='freeze':
    with (here/'lock.json').open('x') as fp:json.dump(lock14(),fp,indent=1)
 else:
    assert lock14()==read(here/'lock.json')
    measure(make(sys.argv[1]))

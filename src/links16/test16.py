from extra16 import *
def fresh(s,ex,verify=True):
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
 add(1407263,here/g/'test.log',200000)
 add(1519201,out15/g/'test.log')
 return draw(1619237,100000)
def lock16():
 assert lock15()==read(out15/'lock.json')
 files=[out15/'lock.json',Path('prefix/query.cpp'),Path('prefix/codec.cpp')]
 files+=[here16/p for p in 'PLAN.md links.cpp makefast.py fast.inc fit16.py extra16.py test16.py'.split()]
 files+=[here16/g/p for g in graphs for p in 'fit.json edges.npz extra.json width.npz'.split()]
 return {str(p):sha(p) for p in files}
def load16(s,ex):
 f=here16/s.name;v,t,groups,_,_=setup(s);D=matrix(s,groups,ex,False)
 rec=read(f/'fit.json');aux=read(f/'extra.json')
 assert digest(D)==rec['matrix'] and digest(v)==rec['base'] and len(v)<=s.n*14
 tables={'base':v}
 e=np.load(f/'edges.npz')['edges']
 for i in [16,64,128,340]:
    a=attach(v,D,e[:i]);assert digest(a)==rec['arms'][str(i)]['sha']
    tables['m'+str(i)]=a
 tables['width']=attach(v,D,np.load(f/'width.npz')['edges'])
 b=tables['extend']=tables['m340'].copy();b[18444:18448].view('u2')[:]=aux['extend']['alpha']
 for name in aux:assert digest(tables[name])==aux[name]['sha']
 return tables
def timing(f,q,tables,refs):
 od=np.ascontiguousarray(q[:,:2],'u4');p=np.empty(len(q),'d')
 names=['base','m16','m64','m128','m340','extend']
 rng=np.random.default_rng(16031);times={k:[] for k in names}
 for i in range(6):
    for name in rng.permutation(names):
       fn=cx.queryprefix if name=='base' else fast
       args16=(*args(tables[name],od),len(q),None,None,p.ctypes.data)
       tic=now();fn(*args16);dt=now()-tic
       np.testing.assert_array_equal(p,refs[name])
       if i:times[name].append(dt*1e6/len(q))
 with (f/'timing.csv').open('w') as file:
    w=csv.writer(file);w.writerow(['method','median_us','1','2','3','4','5'])
    for k,x in times.items():w.writerow([k,np.median(x),*x])
def measure16(g):
 s=make(g);ex=Exact(s);f=here16/g
 assert ex.meta()==read(exp/g/'exact.json')
 tables=load16(s,ex);q=labels(ex,fresh(s,ex));ex.check(q,True);ex.close()
 print(g,len(q),digest(q),'verified CH HHL merged CCH',flush=True)
 _,r,y=get(tables['base'],q);d=q[:,2];err={};refs={};results=[]
 for k,a in tables.items():
    p,w=calc(a,q)
    orig,limits=project(a,q,y,r)
    np.testing.assert_array_equal(w,limits)
    if k!='extend':np.testing.assert_array_equal(orig,p)
    else:
       c=a[18444:18448].view('u2')/16384.
       np.testing.assert_array_equal(p,np.clip(orig+(orig-y)*np.where(orig>=y,c[0],c[1]),*w.T))
    refs[k]=p;z=err[k]=100*abs(p/d-1);diff=abs(p-d)-abs(y-d)
    assert diff.max()<=0 and np.all((p>=w[:,0])&(p<=w[:,1]))
    if k.startswith('m'):assert (abs(p-d)<=abs(prev-d)).all()
    prev=p
    row=[k,len(a),z.mean(),np.percentile(z,99),100*np.mean(z>5),np.mean(100*(w[:,1]-w[:,0])/d),int((p!=y).sum()),int((p>y).sum()),int((p<y).sum()),int((diff>0).sum()),digest(a),digest(p)]
    results.append(row);print(*row[:10],flush=True)
 with (f/'scores.csv').open('w') as file:
    w=csv.writer(file);w.writerow('method bytes mre_pct p99_pct above5_pct gap_pct changed raised lowered worse model_sha pred_sha'.split());w.writerows(results)
 compare(q,err,[('m340','base',10),('m340','width',10),('extend','m340',1),('m16','base',1),('m64','base',1),('m128','base',1)],f/'deltas.csv')
 timing(f,q,tables,refs)
if __name__=='__main__':
 if sys.argv[1]=='freeze':
    info=lock16()
    with (here16/'lock.json').open('x') as f:json.dump(info,f,indent=1)
 else:
    assert lock16()==read(here16/'lock.json')
    for g in sys.argv[1:]:measure16(g)

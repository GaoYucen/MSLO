from test13 import *
from exact12 import hub
extra=['DE','CT']
def build(s,cap,verify=False):
 f=directory/s.name
 b,z=original(s);key='span'+str(cap);r=read(f/'frozen.json')[key]
 prior,h=compress11(s,b,'span',cap,False)
 assert digest(pack(prior,np.load(f/(key+'.npy'))))==r['sha']
 o=np.zeros(cap*s.n,'u1');stat=np.zeros(9,'d')
 n=trie.encode13(*args(b,prior),len(o),1,*args(o,stat),int(verify))
 assert 0<n<=len(o)
 z=dict(zip(fields,stat.tolist()))
 z.update(reduction=100*(stat[3]-stat[1])/(stat[0]-stat[1]),gap=100*(stat[4]-stat[3])/(stat[0]-stat[4]))
 return o[:n],z,r['sha']
def fitextra(s):
 f=dst/s.name
 for cap in [14,18]:
    k='global'+str(cap);start=now();o,h,prior=build(s,cap,True);elapsed=now()-start
    p,final,z=refit(s,o);np.save(f/(k+'.npy'),p)
    rec=dict(**z,size=len(final),stats=h,source=prior,compress=elapsed,sec=now()-start)
    save(f/(k+'.json'),rec);print(s.name,k,z['valid'],h,rec['sec'],flush=True)
def extra_lock():
 files=[dst/'REPLICATION.md',dst/'extend13.py',dst/'lock.json']
 for g in extra:
    for cap in [14,18]:
       for ext in ['.npy','.json']:files.append(dst/g/('global'+str(cap)+ext))
 return {str(p):sha(p) for p in files}
def morepoints(s,ex,check=True):
 past=[s.T,s.V,np.load(s.home/'test.npy')]
 def draw(seed,n):
    avoid=np.concatenate([key(s,z) for z in past])
    a=np.random.default_rng(seed).integers(s.n,size=(n+10000,2))
    a=a[(a[:,0]!=a[:,1])&~np.isin(key(s,a),avoid)]
    p=np.ascontiguousarray(a[np.sort(np.unique(key(s,a),return_index=True)[1])[:n]],'u4')
    assert len(p)==len(np.unique(key(s,p)))==n and not np.isin(key(s,p),avoid).any()
    return p
 def add(seed,log,n=100000):
    p=draw(seed,n)
    if check:
       d=np.zeros(len(p),'u4');hub(*args(ex.h,p),len(p),d.ctypes.data)
       assert digest(np.c_[p,d].astype('i8')) in Path(log).read_text(),log
    past.append(p)
 if s.name=='CT':
    rng=np.random.default_rng(85273)
    past.append(np.vstack([np.c_[np.full(256,x),rng.choice(s.n,256,replace=False)] for x in rng.choice(s.n,96,replace=False)]))
    for seed,log in [(687137,'block_learning/test.log'),(278141,'block_learning/test32.log'),(876413,'shared_codes/test.log')]:add(seed,log)
 for seed,log in zip([903117,4301728,8724603,1627304,338027],['test','island_test','starts_test','low_test','hits_test']):add(seed,s.dst/(log+'.log'))
 for seed,path in zip([792031,679221,998173,620349,1583961],['exchange','renewal','outside','joint','detour']):add(seed,Path(path)/s.name/'test.log')
 add(83410952,Path('detour')/s.name/'million.log',1000000);add(1098458,directory/s.name/'points.log')
 return draw(1310041,100000)
def extables(s):
 f=dst/s.name;b,r=original(s)
 for cap in [14,18]:
    for mode in ['span','active','global']:
       k=mode+str(cap)
       if mode=='global':
          o,h,src=build(s,cap);z=read(f/(k+'.json'));assert z['stats']==h and z['source']==src
          p=np.load(f/(k+'.npy'))
       else:
          o,h=compress11(s,b,mode,cap,False);z=read(directory/s.name/'frozen.json')[k]
          assert z['hist']==h;p=np.load(directory/s.name/(k+'.npy'))
       v=pack(o,p);assert len(v)==z['size']<=cap*s.n and digest(v)==z['sha']
       yield k,z,v,p
def extest(s):
 f=dst/s.name;ex=Exact(s);assert ex.meta()==read(exp/s.name/'exact.json')
 q=truth(s,morepoints(s,ex));ex.check(q,True);d=q[:,2];print(s.name,'fresh uniform',digest(q),flush=True)
 rows=[];losses={};tabs={};refs={}
 for k,z,v,p in extables(s):
    x,raw,y=get(v,q);l,u=raw.T
    np.testing.assert_array_equal(y,l+np.minimum(u-l,l)*tree.apply(x,p).astype('d'))
    e=losses[k]=100*abs(y/d-1);assert e.max()<=100
    row=[k,len(v),z['valid'],e.mean(),np.quantile(e,.99),np.mean(e>5)*100,e.max(),np.mean((u-l)/d)*100,z['sha'],digest(y)]
    print(*row[:8],flush=True);rows.append(row)
    if not k.startswith('active'):tabs[k]=v;refs[k]=y
 with (f/'scores.csv').open('w') as out:
    w=csv.writer(out);w.writerow('method bytes valid_pct mre_pct p99_pct above5_pct max_pct gap_pct model_sha pred_sha'.split());w.writerows(rows)
 compare(q,losses,[('global'+k,m+k,4 if m=='span' else 1) for m in ['span','active'] for k in ['14','18']],f/'deltas.csv')
 timed(f,q,ex,tabs,refs);ex.close()
if __name__=='__main__':
 assert read(dst/'lock.json')==lock()
 if sys.argv[1]=='fit':fitextra(make(sys.argv[2]))
 elif sys.argv[1]=='freeze':
    with (dst/'extra_lock.json').open('x') as fp:json.dump(extra_lock(),fp,indent=1)
 else:
    assert read(dst/'extra_lock.json')==extra_lock()
    extest(make(sys.argv[1]))

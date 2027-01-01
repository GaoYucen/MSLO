from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from frontier import *
from statistics import NormalDist
from collections import defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
def qry(s,extra=False,replication=False):
 a=ct.CDLL(str(_native / 'lide-transferscd.dylib'))
 for fn,ins,ret in [(a.init,[ct.c_char_p],P),(a.release,[P],None),(a.query_init,[P],P),(a.query_free,[P],None),(a.pointquery,[P,P,I,P],None)]:
    fn.argtypes=ins;fn.restype=ret
 def truth(p,kind):
    ch=a.init(bytes(s.home/(kind+'.bin')));q=a.query_init(ch);d=np.empty(len(p),'u4')
    a.pointquery(q,p.ctypes.data,len(p),d.ctypes.data)
    a.query_free(q);a.release(ch)
    return d
 def key(q):
    x,y=q[:,:2].astype('i8').T
    return np.minimum(x,y)*s.n+np.maximum(x,y)
 history=[s.T,s.V,np.load(s.home/'test.npy')]
 if s.name=='CT':
    rng=np.random.default_rng(85273)
    history.append(np.vstack([np.c_[np.full(256,x),rng.choice(s.n,256,replace=False)] for x in rng.choice(s.n,96,replace=False)]))
 def sample(seed,count=100000):
    avoid=np.concatenate([key(u) for u in history])
    p=np.random.default_rng(seed).integers(s.n,size=(count+10000,2))
    p=p[(p[:,0]!=p[:,1])&~np.isin(key(p),avoid)]
    p=np.ascontiguousarray(p[np.sort(np.unique(key(p),return_index=True)[1])[:count]],'u4')
    assert len(p)==len(np.unique(key(p)))==count and not np.isin(key(p),avoid).any()
    return p
 if s.name=='CT':
    for seed,log in [(687137,'block_learning/test.log'),(278141,'block_learning/test32.log'),(876413,'shared_codes/test.log')]:
       p=sample(seed)
       # Existing logs hash pairs together with distances.
       digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
       assert digest in Path(log).read_text()
       history.append(p)
 p=sample(903117) if s.name!='VT' else sample(1583961)
 if extra:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (s.dst/'test.log').read_text()
    history.append(p);p=sample(4301728)
 if extra>=2:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (s.dst/'island_test.log').read_text()
    history.append(p);p=sample(8724603)
 if extra>=3:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (s.dst/'starts_test.log').read_text()
    history.append(p);p=sample(1627304)
 if extra>=4:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (s.dst/'low_test.log').read_text()
    history.append(p);p=sample(338027)
 if extra>=5:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (s.dst/'hits_test.log').read_text()
    history.append(p);p=sample(792031)
 if extra>=6:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (Path('exchange')/s.name/'test.log').read_text()
    history.append(p);p=sample(679221)
 if extra>=7:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (Path('renewal')/s.name/'test.log').read_text()
    history.append(p);p=sample(998173)
 if extra>=8:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (Path('outside')/s.name/'test.log').read_text()
    history.append(p);p=sample(620349)
 if extra==9:
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (Path('joint')/s.name/'test.log').read_text()
    history.append(p);p=sample(1583961)
 if replication:
    assert (s.name=='VT' and not extra) or (s.name in ('CT','DE') and extra==9)
    digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
    assert digest in (Path('detour')/s.name/'test.log').read_text()
    history.append(p);p=sample(83410952,1000000)
    if replication=='prefix':
       digest=hashlib.sha256(np.c_[p,truth(p,'CH')].astype('i8').tobytes()).hexdigest()
       assert digest in (Path('detour')/s.name/'million.log').read_text()
       history.append(p);p=sample(1098458)
 d=truth(p,'CH');np.testing.assert_array_equal(d,truth(p,'CCH-perfect'))
 assert 0<d.min() and d.max()<2**26
 raw=np.fromfile(s.home/'graph.bin','u4')[2:].reshape(-1,3)
 u,v,w=raw.T;G=csr_matrix((w,(u,v)),shape=(s.n,s.n))
 for j in range(0,len(p),len(p)//10):assert dijkstra(G,indices=int(p[j,0]))[p[j,1]]==d[j]
 z=np.c_[p,d].astype('i8')
 print(s.name,'CH/CCH and ten Dijkstra checks',len(p),hashlib.sha256(z.tobytes()).hexdigest(),flush=True)
 return z
def score(s,table,q):
 od=np.ascontiguousarray(q[:,:2],'u4')
 x=np.empty((len(od),4),'i4');y=np.empty(len(od),'d')
 D.predict(*args(table,od),len(od),*args(x,y))
 np.testing.assert_array_equal(predict63(x.astype('i8'),table[16:18448].view('f'),s.h),y)
 assert np.all((x[:,0]<=q[:,2])&(q[:,2]<=x[:,1])&(x[:,0]<=y)&(y<=x[:,1]))
 return y
def assemble(s,file):
 with np.load(s.dst/file) as f:
    a=s.deploy(f['g'],f['b'],f['p'],True)
    assert len(a)==int(f['size'])<=s.cap
    val=100*np.mean(abs(score(s,a,s.V)/s.V[:,2]-1))
    assert abs(val-float(f['err']))<1e-10
    return a
def freeze(s):
 filenames=['base','old']+[a+b for a in ['bound','cut','dualcut','dualbound','reserve'] for b in ['upper','mre']]
 records=defaultdict(list)
 for name in filenames:
    for r in csv.DictReader(open(s.dst/(name+'.csv'))):
       records[(r['tag'],int(r['epoch']))].append(r)
 expected=[('single',0),('greedy',0)]+[(f'old{i}m{m}',7) for i in [4,8,16,24] for m in [1,2]]
 for goal in ['upper','mre']:
    for tag in ['bound','cut','reserve']:
       expected.extend([(tag+goal,j) for j in range(int(tag!='reserve'),7)])
    expected.extend([('dualcut'+goal,1),('dualbound'+goal,1)])
 assert set(records)==set(expected),set(expected)^set(records)
 best={}
 for tag,ep in expected:
    name=f'{tag}_{ep}.npz'
    with np.load(s.dst/name) as f:
       g,b=f['fullg'],f['fullb']
       size=s.sizes(g,b)
       limit=np.count_nonzero(size<=s.cap)
       rows=records[tag,ep]
       assert [int(z['k']) for z in rows]==list(range(8,limit+1))
       assert np.array_equal(size[7:limit],np.array([int(z['bytes']) for z in rows]))
       opt=min(rows,key=lambda r:float(r['valid_pct']))
       assert len(f['g'])==int(opt['k']) and abs(float(f['err'])-float(opt['valid_pct']))<1e-10
       if tag.startswith(('bound','dualbound')):assert limit==len(g)
       best[name]=dict(tag=tag,ep=ep,k=len(f['g']),valid=float(f['err']),size=int(f['size']),full_k=len(g),full_size=int(size[-1]),unique=len(np.unique(f['g'][f['g']>=0])),slots=int((f['g']>=0).sum()))
 prefixes={'single':('single',),'pair':('dual','greedy'),'cut':('cut','greedy'),'bound':('bound','greedy'),'old':('old',),'flex':('reserve','cut','greedy')}
 chosen={}
 for key,pref in prefixes.items():
    name=min([a for a,r in best.items() if r['tag'].startswith(pref)],key=lambda a:best[a]['valid'])
    a=assemble(s,name)
    chosen[key]=dict(file=name,sha=hashlib.sha256(a).hexdigest(),**best[name])
    print(s.name,key,name,best[name],flush=True)
 (s.dst/'frozen.json').write_text(json.dumps(dict(cap=s.cap,selected=chosen,all=best),indent=2))
def test(s):
 f=json.loads((s.dst/'frozen.json').read_text())
 q=qry(s);pairs=np.ascontiguousarray(q[:,:2],'u4')
 e={};tables={};times={};pred={}
 with open(s.dst/'scores.csv','w') as out:
    w=csv.writer(out);w.writerow('method file k unique slots bytes cap bytes_per_vertex valid_pct mre_pct mae_ms p99_pct'.split())
    for key,r in f['selected'].items():
       a=assemble(s,r['file']);assert hashlib.sha256(a).hexdigest()==r['sha']
       y=score(s,a,q);pred[key]=y;tables[key]=a;times[key]=[]
       e[key]=100*abs(y/q[:,2]-1)
       row=[key,r['file'],r['k'],r['unique'],r['slots'],len(a),s.cap,len(a)/s.n,r['valid'],e[key].mean(),np.mean(abs(y-q[:,2])),np.quantile(e[key],.99)]
       w.writerow(row);out.flush();print(*row,flush=True)
 _,idx=np.unique(q[:,0],return_inverse=True)
 with open(s.dst/'paired.csv','w') as out:
    w=csv.writer(out);w.writerow('first second delta_pp low_pp high_pp drop_pct comparisons'.split())
    for key in ['pair','single','cut','old','flex']:
       count=2 if key=='flex' else 8
       delta=e['bound']-e[key];avg=delta.mean();v=np.bincount(idx,weights=delta-avg)
       margin=NormalDist().inv_cdf(1-.025/count)*np.linalg.norm(v)*np.sqrt(len(v)/(len(v)-1))/len(q)
       row=['bound',key,avg,avg-margin,avg+margin,-100*avg/e[key].mean(),count]
       print(*row,flush=True);w.writerow(row)
 y=np.empty(len(q),'d');rng=np.random.default_rng(511)
 for a in tables:
    D.predict(*args(tables[a],pairs),len(q),None,y.ctypes.data)
    np.testing.assert_array_equal(y,pred[a])
 for rep in range(5):
    for i in range(0,65536,1024):
       for key in rng.permutation(list(tables)):
          a=tables[key];t=now()
          D.predict(a.ctypes.data,pairs.ctypes.data+8*i,1024,None,y.ctypes.data+8*i)
          times[key].append((now()-t)*1e9/1024)
          np.testing.assert_array_equal(y[i:i+1024],pred[key][i:i+1024])
 np.savetxt(s.dst/'times.csv',np.stack(list(times.values()),1),delimiter=',',header=','.join(times),comments='')
 for key,arr in times.items():print(key,'ns',np.median(arr),np.quantile(arr,.95))
def run(city):
 s=Front(city);{'freeze':freeze,'test':test}[sys.argv[1]](s)
if __name__=='__main__':run(sys.argv[2])

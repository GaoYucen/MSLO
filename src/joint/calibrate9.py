from trajectory import *
import zipfile
def digest(a):return hashlib.sha256(a).hexdigest()
def read(path):return json.loads(path.read_text())
def save(path,x):path.write_text(json.dumps(x,indent=1))
def dataset(s,g,b,verify=False):
 a=s.deploy(g,b,np.zeros(4608,'f'),verify)
 r,_=tree.facts(s,a,s.q);x=tree.get(a,s.q)
 np.testing.assert_array_equal(x[:,:2],r[:,:2].astype('f'))
 t=len(s.T)
 return a,r[:t],x[:t],r[t:],x[t:]
def fit(s,bundle,dim):
 a,r,x,v,y=bundle
 features=list(range(8))+[12] if dim==9 else list(range(dim))
 grid=[];best=np.inf
 for p in tree.train(x[:,features],r,s.T[:,2],dim):
    p['f']=np.asarray(features)[p['f']]
    alpha=tree.apply(y,p).astype('d')
    l,u=v[:,:2].T;z=l+alpha*np.minimum(l,u-l)
    loss=100*float(abs(z/s.V[:,2]-1).mean())
    grid.append([(len(p)+1)//2,loss])
    if loss<best:best=loss;keeper=p
 predicted=tree.check(a,keeper,y,v,s.V)
 assert abs(100*np.mean(abs(predicted/s.V[:,2]-1))-best)<1e-10
 return dict(grid=grid,dim=dim,leaves=(len(keeper)+1)//2,valid=best,sha=digest(tree.packed(a,keeper))),keeper
def calibrate(s,path):
 f=path.parent;method,rate,ep=path.stem.split('_')
 with np.load(path) as z:g=z['g'];b=z['b'];sz=int(z['size'])
 for j in range(8,len(g)):assert np.unique(g[j,g[j]>=0]).size==(g[j]>=0).sum()
 assert not (b[:,0]!=0).any() and ((g[:8,0]==np.arange(8))&(g[:8,1]==-1)).all()
 t=now();bundle=dataset(s,g,b)
 assert len(bundle[0])==sz<=s.cap
 info,p=fit(s,bundle,24)
 rec=dict(**info,k=len(g),bytes=sz,ep=int(ep),rate=int(rate),method=method,file=path.name,seconds=now()-t,groups=digest(g.tobytes()+b.tobytes()))
 np.save(f/(path.stem+'.npy'),p);save(f/(path.stem+'.json'),rec)
 print(s.name,path.stem,round(info['valid'],6),rec['leaves'],round(rec['seconds'],2),flush=True)
def methods(s):
 return ['aware','legacy']+(['dual','blind'] if s.name=='VT' else [])
def process(s,wait):
 f=folder/s.name
 paths=[f/f'{m}_{r}_{ep}.npz' for ep in range(7) for r in [100,80] for m in methods(s)]
 done=set();deadline=now()+1600
 while len(done)<len(paths):
    if now()>deadline:raise TimeoutError('check original training sessions')
    start=len(done)
    for path in paths:
       if path in done:continue
       if not path.exists() or not zipfile.is_zipfile(path):continue
       if not path.with_suffix('.json').exists():calibrate(s,path)
       done.add(path)
    if not wait:break
    if start==len(done):time.sleep(3)
 print('processed',len(done),'of',len(paths))
def load(s,row,base=folder):
 f=base/s.name
 with np.load(f/row['file']) as z:g,b=z['g'],z['b']
 a=raw(s,g,b)
 assert len(a)==row['bytes'] and digest(g.tobytes()+b.tobytes())==row['groups']
 p=np.load(f/row['file'].replace('.npz','.npy'))
 b=tree.packed(a,p)
 assert digest(b)==row['sha']
 return a,p,b
def freeze(s):
 f=folder/s.name;frozen={};rows=[]
 for m in methods(s):
    choices=[]
    for r in [100,80]:
       subset=[read(f/f'{m}_{r}_{ep}.json') for ep in range(7)]
       for rec in subset:
          assert rec['valid']==min(v[1] for v in rec['grid'])
       choices.extend(subset);rows.extend(subset)
       frozen[f'{m}_{r}']=min(subset,key=lambda v:(v['valid'],v['bytes']))
    frozen[m]=min(choices,key=lambda v:(v['valid'],v['bytes']))
    a,p,tab=load(s,frozen[m]);pred=tree.run(tab,s.V)
    assert abs(100*np.mean(abs(pred/s.V[:,2]-1))-frozen[m]['valid'])<1e-10
    print(s.name,m,frozen[m]['file'],frozen[m]['valid'],flush=True)
 for r in [100,80]:
    initial=[rec['sha'] for rec in rows if rec['ep']==0 and rec['rate']==r]
    assert len(set(initial))==1
 with (f/'choices.csv').open('w') as fp:
    fields='method rate ep k bytes leaves valid seconds file sha'.split()
    w=csv.DictWriter(fp,fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
 if s.name=='VT':
    r=frozen['legacy']
    with np.load(f/r['file']) as z:
       g,b=z['g'],z['b']
       bundle=dataset(s,g,b,True)
       expected=guard(bundle[1],s.T[:,2],s.h);np.testing.assert_array_equal(expected,z['p'])
       a=s.deploy(g,b,expected)
       frozen['old']=dict(sha=digest(a),valid=float(np.mean(abs(score(s,a,s.V)/s.V[:,2]-1))*100))
    for dim in [8,9]:
       info,p=fit(s,bundle,dim);frozen[f'features{dim}']=info
       np.save(f/f'features{dim}.npy',p)
    frozen['networks']=read(f/'lide.json')
 save(f/'frozen.json',frozen)
if __name__=='__main__':
 s=graph(sys.argv[1]);cmd=sys.argv[2]
 if cmd=='freeze':freeze(s)
 else:process(s,cmd=='follow')

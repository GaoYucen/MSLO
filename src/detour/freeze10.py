from train10 import *
from routes import analyze
controls=['legacy','aware']
new=['upper','protect']
def base_for(m):return folder if m in controls else out
def process10(s):
 f=out/s.name
 todo=[f/f'{m}_{r}_{ep}.npz' for ep in range(7) for r in [100,80] for m in new]
 deadline=now()+1200
 while todo:
    if now()>deadline:raise TimeoutError('training not finished')
    done=[]
    for path in todo:
       if not path.exists() or not zipfile.is_zipfile(path):continue
       if not path.with_suffix('.json').exists():calibrate(s,path)
       done.append(path)
    for path in done:todo.remove(path)
    if not done:time.sleep(2)
def freeze10(s):
 f=out/s.name; frozen={};init={};rows=[]
 for m in controls+new:
    base=base_for(m);choices=[]
    for rate in (100,80):
       subset=[read(base/s.name/f'{m}_{rate}_{ep}.json') for ep in range(7)]
       for rec in subset:
          assert rec['valid']==min(v[1] for v in rec['grid'])
          assert rec['bytes']<=s.cap and rec['dim']==24
       assert init.setdefault(rate,subset[0]['sha'])==subset[0]['sha']
       choices.extend(subset);rows.extend(subset)
    r=frozen[m]=min(choices,key=lambda z:(z['valid'],z['bytes']))
    if m in controls:assert r==read(folder/s.name/'frozen.json')[m]
    a,t,b=load(s,r,base)
    assert abs(100*np.mean(abs(tree.run(b,s.V)/s.V[:,2]-1))-r['valid'])<1e-10
    print(s.name,m,r['file'],r['valid'],flush=True)
 with (f/'choices.csv').open('w') as fp:
    w=csv.DictWriter(fp,'method rate ep k bytes leaves valid seconds file sha'.split(),extrasaction='ignore')
    w.writeheader();w.writerows(rows)
 save(f/'frozen.json',frozen)
if __name__=='__main__':
 s=graph(sys.argv[1]);process10(s);freeze10(s);analyze(s,out,new)

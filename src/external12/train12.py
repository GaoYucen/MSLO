import sys
sys.path.insert(0,'prefix')
from fit11 import *
from trajectory import learn
exp=Path('external12')
cities=['FLA','SYD']
def make(g):return VT(g,exp) if g in cities else graph(g)
def train(s,kind):
 if kind=='init':
    Pennsylvania.initial(s,96)
    assert len(s.maxbase(1))>=10
    return
 for r in (100,80):learn(s,kind,r,exp)
def freeze(s,m):
 f=exp/s.name;todo=[f/f'{m}_{rate}_{i}.npz' for i in range(7) for rate in (100,80)]
 end=now()+1200
 while todo:
    if now()>end:raise TimeoutError(todo)
    done=[]
    for p in todo:
       if not p.exists() or not zipfile.is_zipfile(p):continue
       if not p.with_suffix('.json').exists():calibrate(s,p)
       done.append(p)
    for p in done:todo.remove(p)
    if not done:time.sleep(2)
 rows=[read(f/f'{m}_{r}_{ep}.json') for r in (100,80) for ep in range(7)]
 item=min(rows,key=lambda z:(z['valid'],z['bytes']))
 a,t,b=load(s,item,exp)
 assert abs(100*abs(tree.run(b,s.V)/s.V[:,2]-1).mean()-item['valid'])<1e-9
 print(s.name,m,item['file'],item['valid'],flush=True)
 results={'base':item}
 for budget in (14,18):
    cost=18448+3*s.n+4*(s.N+1)+s.N*(2+12*item['k'])+8
    if cost>budget*s.n:
       print('header exceeds budget',s.name,m,cost,budget*s.n);continue
    for mode in modes:
       target=mode+str(budget);start=now()
       tab,hist=compress11(s,b,mode,budget,True)
       p,final,z=refit(s,tab);np.save(f/f'{m}_{target}.npy',p)
       results[target]=dict(**z,size=len(final),hist=hist,budget=budget,mode=mode,sec=now()-start)
       print(s.name,m,target,len(final),z['valid'],flush=True)
 save(f/f'{m}_frozen.json',results)
if __name__=='__main__':
 import resource
 start=now();s=make(sys.argv[1]);m=sys.argv[2]
 if len(sys.argv)>3:freeze(s,m)
 else:train(s,m)
 print("wall_s",now()-start,"maxrss_native",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

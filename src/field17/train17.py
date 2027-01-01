import sys
sys.path.insert(0,'links16')
from test16 import *
import exact12
here17=Path('field17')
def source(g):
 assert g in ('NH','LU')
 exact12.exp=here17
 if g not in exact12.cities:exact12.cities.append(g)
 return VT(g,here17)
def entry(s,path,cap,verify=False):
 with np.load(path) as z:
    g=z['g'];b=z['b']
 a=s.deploy(g,b,np.zeros(4608,'f'),verify)
 prior,_=compress11(s,a,'span',14,verify)
 o=np.zeros(cap,'u1');stats=np.zeros(9,'d')
 n=trie.encode13(*args(a,prior),cap,1,*args(o,stats),int(verify))
 assert 0<n<=cap
 return g,b,o[:n],stats
def select(s,rate):
 f=s.dst
 for i in range(7):
    src=f/f'legacy_{rate}_{i}.npz';name=src.stem
    if src.with_suffix('.json').exists():continue
    end=now()+1800
    while not (src.exists() and zipfile.is_zipfile(src)):
       if now()>end:raise TimeoutError(src)
       time.sleep(1)
    start=now();g,b,a,h=entry(s,src,s.n*14)
    t,v,z=refit(s,a)
    save(src.with_suffix('.json'),dict(**z,size=len(v),key=name,k=len(g),sources=int((g>=0).sum()),seconds=now()-start))
    print(s.name,name,len(g),z['valid'],z['leaves'],now()-start,flush=True)
def choose(s):
 rows=[read(s.dst/f'legacy_{r}_{i}.json') for r in (100,80) for i in range(7)]
 return min(rows,key=lambda x:(x['valid'],x['size']))
if __name__=='__main__':
 g,mode=sys.argv[1:3];s=source(g)
 if mode=='init':Pennsylvania.initial(s,96)
 if mode=='learn':learn(s,'legacy',int(sys.argv[3]),here17)
 if mode=='select':select(s,int(sys.argv[3]))

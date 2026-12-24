from build_cost import *
g=sys.argv[1]
s,ex,q=check(g);ex.close()
u=read(out/(g+'.json'));nodes=min(u['grid'])[-1]
home=Path('joint')/g if g in ['CT','DE'] else s.dst
with np.load(home/(u['chosen']+'.npz')) as z:raw=s.deploy(z['g'],z['b'],np.zeros(4608,'f'),False)
prior,_=compress11(s,raw,'span',10,False)
cap=10*s.n+18448-16-8*nodes;o=np.zeros(cap,'u1');stats=np.zeros(9,'d')
size=trie.encode13(*args(raw,prior),cap,1,*args(o,stats),0);assert 0<size<=cap
a=o[:size];x,r,_=get(a,s.T);idx=np.random.default_rng(42).integers(len(s.T),size=len(s.T))
t=next(t for t in tree.train(x[idx],r[idx],s.T[idx,2],24) if len(t)==nodes)
b=serialize(10,s,a,t);p,_=run17(b,q)
orig=next(v for v in read(dest/(g+'_caps.json')) if v['cap']==10)
v=np.fromfile(Path.home()/'research/distance/research_validation/multi_source/commute20/derived_20261214'/(g+'10.bin'),'u1')
assert digest(v)==orig['sha']
y,_=run17(v,q)
def score(y):return float(100*abs(y/q[:,2]-1).mean())
assert abs(score(y)-orig['mre'])<1e-8
save(dest/(g+'_tight.json'),dict(query=digest(q),Precision=score(p),MSLO=score(y),bytes=len(b)))

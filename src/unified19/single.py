from run import *
def single(g):
 s,ex,q=context(g);ex.close()
 group=s.maxbase(0)
 assert (group>=0).sum()==len(group)
 s.dst=out/g;s.dst.mkdir(exist_ok=True)
 grid=[]
 for k in sorted(set([i for i in (8,16,24,32) if i<len(group)]+[len(group)])):
  path=s.dst/f'single{k}.npz'
  np.savez(path,g=group[:k],b=np.zeros_like(group[:k]))
  _,_,a,_=entry(s,path,s.n*14)
  t,v,z=refit(s,a)
  grid.append((z['valid'],k,len(t)));print(g,grid[-1])
 val,k,nodes=min(grid)
 grp,a,h=origin(s,dict(key=f'single{k}',leaves=(nodes+1)//2),0,True)
 x,r,_=get(a,s.T);n=len(x);results=[]
 for seed in (42,99,1234):
  idx=np.random.default_rng(seed).integers(n,size=n)
  d=np.ascontiguousarray(s.T[idx,2],'i4')
  t=next(t for t in tree.train(x[idx],r[idx],d,24) if len(t)==nodes)
  b=compact(s,a,t);p,_=run17(b,q)
  error=100*abs(p/q[:,2]-1)
  results.append(dict(seed=seed,method='single',mre=error.mean(),p99=np.quantile(error,.99),bytes=len(b),sha=digest(b)))
 save(out/(g+'_single.json'),dict(query=digest(q),grid=grid,results=results));print(g,'done')
if __name__=='__main__':single(sys.argv[1])

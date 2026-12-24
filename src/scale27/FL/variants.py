from construct import *
folder=work/'FL'
def variants():
 s=VT('FL',work)
 r=read(folder/'replay.json');K=r['width']
 def clock():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 def search():
  group=s.maxbase(0);assert (group>=0).sum()==len(group)
  vals=[]
  for k in sorted(set([v for v in [8,16,24,32] if v<len(group)]+[len(group)])):
   path=folder/f'single{k}.npz';np.savez(path,g=group[:k],b=np.zeros_like(group[:k]))
   _,_,a,_=entry(s,path,s.n*14);t,_,z=refit(s,a)
   vals.append((z['valid'],path.stem,len(t)))
  return vals
 L=data12.L;ch=L.init(bytes(folder/'CH.bin'));tmp=L.query_init(ch)
 def dist(x):
  z=np.empty(len(x),'u4');a=np.ascontiguousarray(x,'u4')
  L.pointquery(tmp,a.ctypes.data,len(a),z.ctypes.data);return z
 ids=np.load(folder/'ids.npy');stats={}
 for name in ['Single','Precision','MSLO']:
  start=now()
  if name=='Single':
   grid=search();_,key,nodes=min(grid)
  else:key,nodes=r['key'],r['nodes']
  m=340 if name=='MSLO' else 0
  grp,a,_=origin(s,dict(key=key,leaves=(nodes+1)//2),m,False)
  if m:
   ix=np.flatnonzero(grp.ravel()>=0);u=ids[grp.ravel()[ix]]
   D=np.full((768,768),-1,'i4');D[np.ix_(ix,ix)]=dist(np.stack(np.meshgrid(u,u,indexing='ij'),-1).reshape(-1,2)).reshape(len(ix),-1)
  x,R,_=get(a,s.T);T=s.T
  for seed in (42,99,1234):
   idx=np.random.default_rng(seed).integers(len(T),size=len(T));d=np.ascontiguousarray(T[idx,2],'i4')
   t=next(t for t in tree.train(x[idx],R[idx],d,24) if len(t)==nodes)
   b=serialize(14,s,a,t)
   if m:
    p,w=run17(b,T[idx]);od=np.ascontiguousarray(T[idx,:2],'u4')
    data=np.empty((len(T),2,len(grp),3),'i4');info17(*args(b,od),len(T),data.ctypes.data)
    e=np.empty(m,'i4');gain=np.empty(m,'d')
    count=choose17(data.ctypes.data,len(grp),len(T),*args(D,d,w,p),0,m,*args(e,gain))
    b=serialize(14,s,a,t,D,e[:count])
    if seed==42:assert digest(b)==r['sha']
   if seed==42:stats[name]=dict(seconds=now()-start,rss=clock(),key=key,width=len(grp),size=len(b))
   print(name,seed,len(b),digest(b),flush=True)
   b.tofile(folder/f'{name}{seed}.bin')
  save(folder/'variants.json',stats)
 L.query_free(tmp);L.release(ch)
if __name__=='__main__':variants()

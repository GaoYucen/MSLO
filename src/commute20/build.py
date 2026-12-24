import sys
sys.path.insert(0,'unified19')
from run import *
work=Path('/private/tmp/commute20')
work.mkdir(exist_ok=True)
here20=Path('commute20')
def serialize(B,s,a,t,D=None,e=None):
 m=0 if e is None else len(e)
 head=16+t.nbytes+6*m
 assert head<=18448 and t.itemsize==8
 b=np.empty(len(a)-18448+head,'u1')
 b[:16]=a[:16];b[4:8].view('u2')[:]=[len(t),m]
 b[16:16+t.nbytes]=t.view('u1')
 if m:
    b[16+t.nbytes:head]=attach(a,D,e)[16404:16404+6*m]
 b[head:]=a[18448:]
 idx=head+3*s.n;offsets=b[idx:idx+4*(s.N+1)].view('u4');offsets-=18448-head
 assert offsets[0]==idx+4*(s.N+1) and offsets[-1]+8==len(b) and len(b)<=B*s.n
 return b
def build(g):
 s,ex,q=context(g)
 home=s.dst if g not in ['CT','DE'] else Path('joint')/g
 rec=read(out/(g+'.json'));nodes=min(rec['grid'])[-1]
 assert rec['query']==digest(q)
 with np.load(home/(rec['chosen']+'.npz')) as z:grp=z['g'];bias=z['b']
 raw=s.deploy(grp,bias,np.zeros(4608,'f'),False)
 D=matrix(s,grp,ex,False);ex.close()
 m=340;n=len(s.T);idx=np.random.default_rng(42).integers(n,size=n)
 d=np.ascontiguousarray(s.T[idx,2],'i4');od=np.ascontiguousarray(s.T[:,:2],'u4')
 rows=[]
 print(g,len(grp),nodes,flush=True)
 for B in (14,10,12,16,24):
  if B*s.n<18448+3*s.n+4*(s.N+1)+s.N*(2+12*len(grp))+8:continue
  cap=B*s.n+18448-(16+8*nodes+6*m)
  prior,_=compress11(s,raw,'span',B,False)
  o=np.zeros(cap,'u1');stats=np.zeros(9,'d')
  sz=trie.encode13(*args(raw,prior),cap,1,*args(o,stats),0)
  assert 0<sz<=cap
  a=o[:sz];x,r,_=get(a,s.T)
  t=next(t for t in tree.train(x[idx],r[idx],d,24) if len(t)==nodes)
  b=serialize(B,s,a,t)
  data=np.empty((n,2,len(grp),3),'i4')
  info17(*args(b,od),n,data.ctypes.data)
  p,w=run17(b,s.T[idx]);e=np.empty(m,'i4');gain=np.empty(m,'d')
  facts19=np.ascontiguousarray(data[idx])
  count=choose17(facts19.ctypes.data,len(grp),n,*args(D,d,w,p),0,m,*args(e,gain))
  b=serialize(B,s,a,t,D,e[:count]);pred,bd=run17(b,q)
  err=100*abs(pred/q[:,2]-1)
  row=dict(cap=B,bytes=len(b),bpn=len(b)/s.n,mre=err.mean(),p99=np.quantile(err,.99),sha=digest(b),relations=count)
  if "--retain" in sys.argv:b.tofile(work/(g+str(B)+".bin"))
  if B==14:
   assert row['sha']==rec['results'][3]['sha']
   b.tofile(work/(g+'.bin'))
  print(g,row,flush=True);rows.append(row)
  save(here20/(g+'_caps.json'),rows)
if __name__=='__main__':build(sys.argv[1])

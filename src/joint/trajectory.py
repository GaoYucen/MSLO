from model import *
def raw(s,g,b):
 return s.deploy(g,b,np.zeros(4608,'f'),verify=False)
def projected(s,x,q):
 return ((x[:,0]<=q[:,2])&(x[:,1]>=q[:,2])).all()
def bound(s,g,b):
 a=raw(s,g,b);r,_=tree.facts(s,a,s.T);features=tree.get(a,s.T)
 assert np.array_equal(features[:,:2],r[:,:2].astype('f'))
 return r,features
def small(x,r,d,dim):
 f=x[:,list(range(8))+([12] if dim==9 else [])]
 for t in tree.train(f,r,d,dim):
    if len(t)==127:break
 return t
def estimate(p,r,x,dim):
 f=x[:,list(range(8))+([12] if dim==9 else [])]
 a=tree.apply(f,p).astype('d');l,u=r[:,:2].T
 return l+a*np.minimum(u-l,l)
def learn(s,method,rate,base=folder):
 f=base/s.name
 joint=method in ('aware','blind')
 dim=9 if method=='aware' else 8
 g=s.maxbase(1);g=g[:len(g)*rate//100].copy()
 b=np.zeros_like(g);cursor=np.zeros(len(g),'i4')
 idx=np.random.default_rng(7541).choice(len(s.T),32768,replace=False)
 x,d=s.training();np.testing.assert_array_equal(d,s.T[idx,2])
 limit=2 if method=='dual' else 8
 assert (g>=0).sum(1).max()<=limit
 for ep in range(7):
    t0=now();gains=np.zeros(len(g));tr=np.zeros((len(g),10),'i4')
    if ep:
       tr,gains=(adapt if joint else renew)(s,g,b,x,d,p,limit,cursor)
       assert min(gains)>-1e-12 and tr[8:,1].max()<=s.cap
    dt=now()-t0
    n=int(s.sizes(g,b)[-1]);assert n<=s.cap and (ep==0 or n==tr[-1,1])
    if joint:
       r,feat=bound(s,g,b)
       def loss(p):return float(np.mean(abs(estimate(p,r[idx],feat[idx],dim)/d-1)))
    else:
       r,_=evaluate(s,g,b)
       def loss(p):return mre(r[idx],d,p,s.h)
    if ep:
       fixed=loss(p)
       assert abs(before-gains.sum()-fixed)<1e-10,(ep,before,gains.sum(),fixed)
    p=small(feat,r,s.T[:,2],dim) if joint else guard(r,s.T[:,2],s.h)
    cal=loss(p)
    if joint:
       candidate=p.copy();candidate['f'][p['f']==8]=12
       a=tree.packed(raw(s,g,b),candidate)
       pred=tree.run(a,s.T)
       np.testing.assert_array_equal(pred,estimate(p,r,feat,dim))
    if not ep:fixed=before=cal
    if not joint and s.name in ('CT','DE'):
       nn=('bound80mre' if rate==80 else 'boundmre')+f'_{ep}.npz'
       if rate==100 and ep==0:nn='greedy_0.npz'
       with np.load(s.dst/nn) as prior:
          for key,z in [('fullg',g),('fullb',b),('fullp',p)]:np.testing.assert_array_equal(z,prior[key][:len(z)])
    path=f'{method}_{rate}_{ep}.npz'
    np.savez_compressed(f/path,g=g,b=b,p=p,cursor=cursor,tr=tr,gains=gains,stats=[before,fixed,cal,dt,now()-t0],size=n)
    print(s.name,path,len(g),n,round(cal*100,5),int((gains>1e-12).sum()),round(dt,2),round(now()-t0,2),flush=True)
    before=cal
def replay(s,rate):
 # The existing bound search uses the same conditional maximization when groups are not full.
 g=s.maxbase(1);g=g[:len(g)*rate//100].copy()
 for ep in range(7):
    name=('bound80mre' if rate==80 else 'boundmre')+f'_{ep}.npz'
    if rate==100 and ep==0:name='greedy_0.npz'
    with np.load(s.dst/name) as z:
       a=z['fullg'][:len(g)].copy();b=z['fullb'][:len(g)].copy();p=z['fullp']
    if not ep:
       np.testing.assert_array_equal(a,g);assert not b.any()
    if ep:
       for j,row in enumerate(prev):
          n=(row>=0).sum()
          np.testing.assert_array_equal(a[j,:n],row[:n]);np.testing.assert_array_equal(b[j,:n],prevb[j,:n])
          assert n<=int((a[j]>=0).sum())<=n+1
    if rate==100:
       with np.load(Path('renewal')/s.name/f'B8_{ep}.npz') as z:
          for k,v in [('g',a),('b',b),('p',p)]:np.testing.assert_array_equal(v,z[k])
    r,_=evaluate(s,a,b)
    np.testing.assert_array_equal(p,guard(r,s.T[:,2],s.h))
    sz=int(s.sizes(a,b)[-1]);assert sz<=s.cap
    np.savez_compressed(folder/s.name/f'legacy_{rate}_{ep}.npz',g=a,b=b,p=p,size=sz,origin=name)
    print(s.name,'checked',name,sz,flush=True)
    prev=a;prevb=b
if __name__=='__main__':
 s=graph(sys.argv[1])
 for method in sys.argv[2:]:
    for rate in (100,80):
       if method=='replay':replay(s,rate)
       else:learn(s,method,rate)

import cProfile
from build import *
from baselines import nn19,torch,CatBoostRegressor
import budget14_ext
def longer(g):
 from build_cost import dest
 s,ex,q=context(g);u=read(out/(g+'.json'));assert u['query']==digest(q)==read(dest/(g+'_times.json'))['query']
 home=s.dst if g not in ['CT','DE'] else Path('joint')/g
 prev=s.dst;s.dst=home
 nodes=min(u['grid'])[-1];n=len(s.T);m=340
 grp,a,h=origin(s,dict(key=u['chosen'],leaves=(nodes+1)//2),m,False)
 s.dst=prev
 x,r,_=get(a,s.T);d=np.ascontiguousarray(s.T[:,2],'i4')
 t=next(t for t in tree.train(x,r,d,24) if len(t)==nodes)
 D=matrix(s,grp,ex,False);ex.close();del ex
 b=serialize(14,s,a,t)
 data=np.empty((n,2,len(grp),3),'i4');od=np.ascontiguousarray(s.T[:,:2],'u4')
 info17(*args(b,od),n,data.ctypes.data)
 p,w=run17(b,s.T);e=np.empty(m,'i4');gain=np.empty(m,'d')
 count=choose17(data.ctypes.data,len(grp),n,*args(D,d,w,p),0,m,*args(e,gain))
 b=serialize(14,s,a,t,D,e[:count])
 p,w=run17(b,q);err=abs(p/q[:,2]-1)*100
 results=dict(query=digest(q),oracle=dict(bytes=len(b),sha=digest(b),mre=err.mean(),p99=np.quantile(err,.99)))

 assert results['oracle']==read(dest/(g+'_long.json'))['oracle']
 y=np.empty(len(q),'d');od=np.ascontiguousarray(q[:,:2],'u4')
 times=[]
 for _ in range(6):
  start=now();native17.upper17(*args(b,od),len(q),None,None,y.ctypes.data);times.append((now()-start)*10)
  np.testing.assert_array_equal(y,p)
 del data,D,a,b,x
 budget14_ext.run(g,True,(s,q))
 path=dest/(g+'_budget14.json');r=read(path)
 r['mslo']=dict(results['oracle'],times=times[1:],us=float(np.median(times[1:])))
 save(path,r);print(g,r['mslo'])
if __name__=='__main__':longer(sys.argv[1])

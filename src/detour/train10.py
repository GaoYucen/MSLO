from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import sys
sys.path.insert(0,'joint')
import calibrate9 as cal
from calibrate9 import *
out=Path('detour')
lib10=ct.CDLL(str(_native / 'lide-detour.dylib'))
lib10.optimize.argtypes=J.adapt.argtypes;lib10.optimize.restype=None
win10=ct.CDLL(str(_native / 'lide-winner.dylib')).winners
win10.argtypes=[P,P,I,P];win10.restype=None
def limits(r,w,d):
 l,u=r[:,:2].astype('i8').T;w=w.astype('i8')
 z=np.clip(u-w*.5,l,2*l)
 assert np.all((l>=1)&(l<=d)&(d<=u)&(w>=0))
 upper=(u-d)/d
 protect=np.minimum(1,np.maximum(np.maximum(0,u-d-w)+.5*w,d-2*l)/d)
 e=abs(z/d-1)
 assert (e<=protect+1e-13).all()
 return [float(np.mean(a)) for a in [upper,protect,e,np.maximum(0,u-d-w)/d,w/d]]
def update(s,g,b,x,d,mode,limit,cursor,start=8):
 tr=np.zeros((len(g),10),'i4');gains=np.zeros(len(g))
 lib10.optimize(len(d),len(x),mode,*args(x,d),None,*args(g,b),start,len(g),s.keys.ctypes.data,s.n,s.cap,limit,*args(cursor,tr,gains))
 return tr,gains
def run(s,m,rate):
 mode=['upper','protect'].index(m)
 f=out/s.name
 g=s.maxbase(1);g=g[:len(g)*rate//100].copy()
 b=np.zeros_like(g);cursor=np.zeros(len(g),'i4')
 x,d=s.training();idx=np.random.default_rng(7541).choice(len(s.T),32768,replace=False)
 t=s.T[idx];np.testing.assert_array_equal(d,t[:,2])
 od=np.ascontiguousarray(t[:,:2],'u4')
 for ep in range(7):
    start=now();tr=np.zeros((len(g),10),'i4');gains=np.zeros(len(g))
    if ep:tr,gains=update(s,g,b,x,d,mode,8,cursor)
    dt=now()-start
    a=raw(s,g,b)
    assert len(a)<=s.cap and (not ep or tr[-1,1]==len(a))
    z=np.zeros((len(d),6),'i4')
    win10(*args(a,od),len(d),z.ctypes.data)
    r,_=tree.facts(s,a,t);np.testing.assert_array_equal(z[:,2],r[:,1])
    obj=limits(r,z[:,3],d);v=obj[mode]
    if not ep:old=v
    assert abs(old-gains.sum()-v)<1e-10 and min(gains)>-1e-12 and tr[:,1].max()<=s.cap
    if s.name!='VT' and m=='upper' and rate==100 and ep:
       with np.load(s.dst/f'boundupper_{ep}.npz') as prior:
          print('previous upper same groups',np.array_equal(prior['fullg'],g),np.array_equal(prior['fullb'],b))
    name=f'{m}_{rate}_{ep}.npz'
    np.savez_compressed(f/name,g=g,b=b,tr=tr,gains=gains,stats=[old,v,dt],objectives=obj,cursor=cursor,size=len(a))
    print(s.name,name,len(a),round(v*100,6),round(dt,2),flush=True)
    old=v
if __name__=='__main__':
 s=graph(sys.argv[1])
 for r in [100,80]:run(s,sys.argv[2],r)

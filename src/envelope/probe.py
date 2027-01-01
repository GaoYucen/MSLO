import sys
sys.path[:0]=['renewal','byte_fit']
from train_models import *
from eval_budget import assemble
from fit import keys,calibrate
out=Path('envelope')
def read(s,key):
 r=json.loads((dst(s)/'frozen.json').read_text())[key]
 a=assemble(s,r['file']) if key=='historical' else load_table(s,r)
 assert hashlib.sha256(a).hexdigest()==r['sha']
 return a
def facts(s,a,q):
 od=np.ascontiguousarray(q[:,:2],'u4')
 x=np.empty((len(q),4),'i4');p=np.empty(len(q),'d')
 D.predict(*args(a,od),len(q),*args(x,p))
 x=x.astype('i8')
 np.testing.assert_array_equal(p,predict63(x,a[16:18448].view('f'),s.h))
 d=q[:,2];l,u=x[:,:2].T
 assert ((l<=d)&(d<=u)&(l<=p)&(p<=u)&(p<=2*l)).all()
 return x,p
def decompose(x,p,d):
 l,u=x[:,:2].T
 err=100*abs(p/d-1)
 floor=100*np.maximum(0,1-2*l/d)
 rest=100*np.abs(p-np.minimum(d,2*l))/d
 np.testing.assert_allclose(err,floor+rest,atol=1e-10)
 return [err.mean(),floor.mean(),rest.mean(),100*np.mean(2*l<d),100*np.mean(abs(np.minimum(2*l,u)/d-1)),100*np.mean(u/d-1),100*np.mean(l/d)]
def explore(s):
 with (out/s.name/'probe.csv').open('w') as fp:
    w=csv.writer(fp);w.writerow('model set mre floor rest forced_pct top upper meanL'.split())
    for key in ('cap2','multi','historical'):
       a=read(s,key)
       for name,q in [('train',s.T),('valid',s.V)]:
          x,p=facts(s,a,q)
          row=[key,name,*decompose(x,p,q[:,2])]
          w.writerow(row);print(s.name,*row,flush=True)
if __name__=='__main__':
 for c in sys.argv[1:]:explore(Front(c))

from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import sys
sys.path[:0]=['byte_fit']
from frontier import *
from eval_budget import score,NormalDist,qry
R=ct.CDLL(str(_native / 'lide-renew.dylib'))
R.renew.argtypes=[I,I,I,P,P,P,P,P,I,I,P,I,I,I,P,P,P];R.renew.restype=None
def renew(s,g,b,x,d,p,limit,cursor,start=8):
 trace=np.zeros((len(g),10),'i4');gains=np.zeros(len(g))
 R.renew(len(d),len(x),s.h,*args(x,d,p,g,b),start,len(g),s.keys.ctypes.data,s.n,s.cap,limit,*args(cursor,trace,gains))
 return trace,gains
def dst(s):return getattr(s,'save_to',Path('renewal')/s.name)
def evaluate(s,g,b):
 vals=s.stats(g,b);state=np.tile(np.array([0,0,1<<27,1<<27],'i4'),(len(s.q),1))
 raw=np.empty_like(state)
 for a in vals:A.extend(*args(state,a),len(raw),s.h,raw.ctypes.data)
 assert ((raw[:,0]<=s.q[:,2])&(s.q[:,2]<=raw[:,1])).all()
 return np.split(raw.astype('i8'),[len(s.T)])
def mre(x,d,p,h):return float(np.mean(abs(predict63(x,p,h)/d-1)))
def run(s,limits=(1,2,4,8)):
 x,d=s.training();idx=np.random.default_rng(7541).choice(len(s.T),32768,replace=False)
 cache={}
 with (dst(s)/'epochs.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow('start limit ep k bytes single dual larger slots distinct eval_before eval_fixed eval_cal valid_pct adds swaps retune deletes sec reuse file'.split())
    for start in 'AB':
       for limit in limits:
          g=s.maxbase(0 if start=='A' else 1)
          if limit==1:g=s.maxbase(0)[:len(g)].copy()
          b=np.zeros_like(g);cursor=np.zeros(len(g),'i4')
          for ep in range(9):
             name=f'{start}{limit}_{ep}.npz'
             k=(g>=0).sum(1)
             # Never reuse a different full group action. All nonfull actions are identical.
             key=(g.tobytes(),b.tobytes(),cursor.tobytes(),0 if ep==0 else limit if k[8:].max()>=limit else 9)
             before=fixed=None;starttime=now();reuse=cache.get(key,'')
             if reuse:
                with np.load(dst(s)/reuse) as z:
                   g=z['g'];b=z['b'];cursor=z['cursor'];p=z['p'];trace=z['trace'];gains=z['gains']
                   before,fixed,cal,valid=z['stats'].tolist()
             else:
                trace=np.zeros((len(g),10),'i4');trace[:,3]=-1;gains=np.zeros(len(g))
                old=g.copy();oldbias=b.copy()
                if ep:
                   before=cal
                   trace,gains=renew(s,g,b,x,d,p,limit,cursor)
                   assert np.all(trace[8:,1]<=s.cap) and np.all(gains>=-1e-12)
                   assert int(s.sizes(g,b)[-1])==trace[-1,1]
                tr,v=evaluate(s,g,b)
                if ep:
                   fixed=mre(tr[idx],d,p,s.h)
                   assert abs(before-gains.sum()-fixed)<1e-10,(before,gains.sum(),fixed)
                p=guard(tr,s.T[:,2],s.h)
                cal=mre(tr[idx],d,p,s.h)
                valid=mre(v,s.V[:,2],p,s.h)*100
                if ep==0:before=fixed=cal
                cache[key]=name
             dt=now()-starttime
             sz=int(s.sizes(g,b)[-1]);assert sz<=s.cap
             k=(g>=0).sum(1);assert max(k)<=limit and not b[:,0].any()
             assert np.array_equal(g[:8,0],np.arange(8)) and (k[:8]==1).all()
             for row in g:assert len(np.unique(row[row>=0]))==(row>=0).sum()
             np.savez_compressed(dst(s)/name,g=g,b=b,p=p,cursor=cursor,trace=trace,gains=gains,stats=np.array([before,fixed,cal,valid]))
             adds=swaps=retune=deletes=0
             if ep:
                with np.load(dst(s)/f'{start}{limit}_{ep-1}.npz') as z:old=z['g']
                for j in range(8,len(g)):
                   _,_,remove,c=trace[j,:4]
                   if c==-1:continue
                   if c==-2:deletes+=1
                   elif remove<0:adds+=1
                   elif c==old[j,remove]:retune+=1
                   else:swaps+=1
             row=[start,limit,ep,len(g),sz,(k==1).sum(),(k==2).sum(),(k>2).sum(),k.sum(),np.unique(g[g>=0]).size,before*100,fixed*100,cal*100,valid,adds,swaps,retune,deletes,round(dt,3),reuse,name]
             writer.writerow(row);f.flush();print(name,sz,round(valid,6),adds,swaps,retune,deletes,round(dt,2),reuse,flush=True)
def load_table(s,r):
 with np.load(dst(s)/r['file']) as z:a=s.deploy(z['g'],z['b'],z['p'])
 assert len(a)==int(r['bytes'])<=s.cap
 return a
def freeze(s):
 rows=list(csv.DictReader((dst(s)/'epochs.csv').open()))
 assert len(rows)==72
 groups={f'cap{k}':[r for r in rows if int(r['limit'])==k] for k in (1,2,4,8)}
 groups['multi']=groups['cap4']+groups['cap8']
 for label,src in [('dualA','cap2'),('multiA','multi')]:groups[label]=[r for r in groups[src] if r['start']=='A']
 groups['short4']=[r for r in groups['cap4'] if int(r['ep'])<=(3 if r['start']=='A' else 2)]
 chosen={}
 for key,eligible in groups.items():
    r=min(eligible,key=lambda a:(float(a['valid_pct']),int(a['bytes'])))
    a=load_table(s,r)
    valid=100*np.mean(abs(score(s,a,s.V)/s.V[:,2]-1))
    assert abs(valid-float(r['valid_pct']))<1e-10
    chosen[key]=dict(**r,sha=hashlib.sha256(a).hexdigest())
    print(key,r['file'],valid,flush=True)
 if s.name!='PA':
    old=json.loads((s.dst/'starts.json').read_text())['bound']
    chosen['historical']=dict(file=old['file'],bytes=old['size'],sha=old['hash'],valid_pct=old['val'])
 (dst(s)/'frozen.json').write_text(json.dumps(chosen,indent=2))
if __name__=='__main__':
 s=Front(sys.argv[1])
 if len(sys.argv)==2:run(s)
 freeze(s)

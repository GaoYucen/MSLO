from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
import sys
sys.path.insert(0,'deploy13')
from extend13 import *
here=Path('depth14')
graphs=gs+extra
def methods14(g):return arms if g in gs else ['legacy']
same=ct.CDLL(str(_native / 'lide-same14.dylib'))
same.same14.argtypes=trie.encode13.argtypes;same.same14.restype=I
def frozen13():
 assert read(dst/'lock.json')==lock() and read(dst/'extra_lock.json')==extra_lock()
def inputs14(s,m):
 g=s.name
 if g in gs:
    r=read(dst/g/(m+'_chosen.json'))['chosen'];b,p,v=rebuild(s,r);key=m+'_global'
 else:
    r=read(directory/g/'frozen.json')['span14'];b,_=original(s);o,h=compress11(s,b,'span',14,False)
    p=np.load(directory/g/'span14.npy');v=pack(o,p);key='global14'
 z=read(dst/g/(key+'.json'))
 assert digest(v)==z['source']==r['sha'] and len(v)==r['size']<=s.n*14
 return b,v,p,r,key,z
def equal14(s,b,v,check):
 out=np.zeros(s.n*14,'u1');stat=np.zeros(16,'d')
 size=same.same14(*args(b,v),len(out),1,*args(out,stat),int(check))
 assert 0<size<=len(out)
 h=dict(zip(fields+'price denominator dual initial active width retained'.split(),stat.tolist()))
 assert stat[0]>stat[4]>=stat[3]>=stat[2]>=stat[1]
 assert h['dual']<2**53 and h['gain']>=h['initial']
 h['relaxation_gap_pct']=100*(stat[4]-stat[3])/(stat[0]-stat[4])
 return out[:size],h
def fit14(s,m):
 f=here/s.name
 b,v,p,r,key,z=inputs14(s,m);start=now();a,h=equal14(s,b,v,True);elapsed=now()-start
 print(s.name,m,'same',len(a),'cross',z['size'],h,elapsed,flush=True)
 assert h['total']==z['stats']['total'] and z['stats']['gain']>=h['gain']
 t,packed14,info=refit(s,a)
 np.save(f/(m+'.npy'),t)
 save(f/(m+'.json'),dict(**info,size=len(a),stats=h,source=digest(v),cross=z['sha'],encode_verify=elapsed,sec=now()-start))
 print(s.name,m,r['valid'],info['valid'],z['valid'],now()-start,flush=True)
if __name__=='__main__':
 frozen13()
 for g in sys.argv[1:]:
    s=make(g)
    for m in methods14(g):fit14(s,m)

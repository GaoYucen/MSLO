from pathlib import Path as _Path
_native = _Path(__file__).resolve().parents[1] / 'build'
from fit13 import *
trie=ct.CDLL(str(_native / 'lide-trie13.dylib'))
trie.encode13.argtypes=[P,P,I,I,P,P,I];trie.encode13.restype=I
fields='total old_gain local_gain gain upper stored logical changed blocks'.split()
def encode(s,b,v,mode,verify):
 out=np.zeros(14*s.n,'u1');stat=np.zeros(9,'d')
 n=trie.encode13(*args(b,v),len(out),mode,*args(out,stat),int(verify))
 assert n>0 and n<=len(out)
 z=dict(zip(fields,stat.tolist()))
 z.update(reduction=100*(stat[3]-stat[1])/(stat[0]-stat[1]),gap=100*(stat[4]-stat[3])/(stat[0]-stat[4]))
 return out[:n],z
def fit(s,m):
 f=dst/s.name;r=read(f/(m+'_chosen.json'))['chosen'];b,p,v=rebuild(s,r)
 for mode,label in enumerate(['local','global']):
    k=m+'_'+label;start=now();o,h=encode(s,b,v,mode,True);elapsed=now()-start
    print(k,len(o),h,elapsed,flush=True)
    p,final,z=refit(s,o);np.save(f/(k+'.npy'),p)
    rec=dict(**z,size=len(final),stats=h,mode=mode,source=r['sha'],compress=elapsed,sec=now()-start)
    save(f/(k+'.json'),rec)
    print(k,'valid',r['valid'],z['valid'],rec['sec'],flush=True)
if __name__=='__main__':
 s=make(sys.argv[1])
 for m in arms:fit(s,m)

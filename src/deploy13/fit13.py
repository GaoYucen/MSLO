import sys
sys.path.insert(0,'external12')
from train12 import *
gs=['SYD','FLA','VT']
arms=['legacy','dual']
dst=Path('deploy13')
def home(g):return exp if g in cities else folder
def prior(g,m):
 if g in cities:return read(exp/g/(m+'_frozen.json'))['base']
 return read(folder/g/'frozen.json')[m]
def select(s,m):
 f=dst/s.name;src=home(s.name);records=[];start=now()
 for r in (100,80):
    for i in range(7):
       k=f'{m}_{r}_{i}';path=f/(k+'.json')
       rec=read(src/s.name/path.name)
       if not path.exists():
          t=now();_,_,b=load(s,rec,src)
          o,h=compress11(s,b,'span',14,True)
          p,v,z=refit(s,o);np.save(f/(k+'.npy'),p)
          save(path,dict(**z,key=k,source=rec['sha'],size=len(v),k=rec['k'],original=rec['valid'],orgsize=rec['bytes'],hist=h,sec=now()-t))
       row=read(path);assert row['source']==rec['sha']
       print(s.name,k,row['k'],row['size'],round(row['original'],5),round(row['valid'],5),round(row['sec'],2),flush=True)
       records.append(row)
 old=min(records,key=lambda x:(x['original'],x['orgsize']))
 assert old['source']==prior(s.name,m)['sha']
 if s.name in cities:assert old['sha']==read(exp/s.name/(m+'_frozen.json'))['span14']['sha']
 elif m=='legacy':assert old['sha']==read(directory/s.name/'frozen.json')['span14']['sha']
 chosen=min(records,key=lambda x:(x['valid'],x['size'],x['orgsize']))
 print('chosen',old['key'],chosen['key'],old['valid'],chosen['valid'],now()-start,flush=True)
 save(f/(m+'_chosen.json'),dict(old=old,chosen=chosen))
def rebuild(s,row,verify=False):
 g=s.name;k=row['key'];src=home(g);rec=read(src/g/(k+'.json'))
 _,_,b=load(s,rec,src);assert digest(b)==row['source']
 o,h=compress11(s,b,'span',14,verify)
 p=np.load(dst/g/(k+'.npy'));v=pack(o,p)
 assert row['sha']==digest(v) and row['hist']==h and row['size']==len(v)<=14*s.n
 return b,p,v
if __name__=='__main__':
 s=make(sys.argv[1])
 for m in sys.argv[2:]:select(s,m)

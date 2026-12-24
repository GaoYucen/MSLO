from build_cost import *
from exact12 import mc,hub
def bench(g):
 exact12.exp=Path("external12")
 s,ex,q=check(g)
 tabs={str(r['cap']):np.fromfile(Path.home()/"research/distance/research_validation/multi_source/commute20/derived_20261214"/(g+str(r['cap'])+'.bin'),'u1') for r in read(here20/(g+'_caps.json'))}
 tabs["Precision"]=np.fromfile(work/(g+"Precision.bin"),"u1")
 od=np.ascontiguousarray(q[:,:2],'u4');y=np.empty(len(q),'d');d=np.empty(len(q),'u4')
 runners={};sizes={}
 for k,b in tabs.items():
  ref,_=run17(b,q)
  runners[k]=(native17.base17 if k=="Precision" else native17.upper17,(*args(b,od),len(q),None,None,y.ctypes.data),y,ref);sizes[k]=len(b)
 for k,fn,x in [('HHL',hub,args(ex.h)),('CH',mc.query,[ex.tmp,ex.z.ctypes.data])]:
  runners[k]=(fn,(*x,od.ctypes.data,len(q),d.ctypes.data),d,q[:,2])
 sizes.update(HHL=ex.h.nbytes,CH=len(ex.z))
 rng=np.random.default_rng(81700);values={k:[] for k in runners}
 for i in range(6):
  for k in rng.permutation(list(runners)):
   fn,x,output,ref=runners[k];tic=now();fn(*x);elapsed=now()-tic
   np.testing.assert_array_equal(output,ref)
   if i:values[k].append(elapsed*1e6/len(q))
 ex.close()
 res=dict(query=digest(q),bytes=sizes,times=values,median={k:np.median(v) for k,v in values.items()})
 target=dest/(g+'_times.json');prior=read(target);prior['native16']=res;prior['times']['Precision']=values['Precision'];prior['median']['Precision']=res['median']['Precision'];prior['bytes']['Precision']=sizes['Precision']
 save(dest/(g+'_times.json'),prior);print(g,res['median'],flush=True)
if __name__=='__main__':
 for g in sys.argv[1:]:bench(g)

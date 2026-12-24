from build_cost import *
def stratify(g):
 s,e,q=check(g);e.close()
 z=read(dest/(g+'_learned.json'));m=read(dest/(g+'_mech.json'))
 assert z['query']==m['query']==digest(q)
 t=dest/(g+'_times.json');r=read(t)
 for k in ['NN_batch','NN_1','Cat_1']:
  r['times'][k]=z[k];r['median'][k]=float(np.median(z[k]))
 save(t,r)
 d=q[:,2];ix=np.argsort(d,kind='stable')
 rows={'query':digest(q),'ranges':[[int(d[a[0]]),int(d[a[-1]])] for a in np.split(ix,5)]}
 for k in ['Single','Precision','Oracle','nn','cat']:
  pred=np.load(work/(g+k+'.npy'));err=100*abs(pred/d-1)
  assert abs(err.mean()-(z if k in z else m)['340' if k=='Oracle' else k]['mre'])<1e-8
  rows[{'Oracle':'MSLO','nn':'LandmarkNN','cat':'CatBoost'}.get(k,k)]=[[float(v.mean()),float(np.quantile(v,.99))] for v in np.split(err[ix],5)]
 save(dest/(g+'_stratified.json'),rows)
if __name__=='__main__':
 for g in sys.argv[1:]:stratify(g)

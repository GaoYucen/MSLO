from branch10 import *
def compare(q,errors,comparisons,path):
 _,idx=np.unique(q[:,0],return_inverse=True)
 with path.open('w') as fp:
    w=csv.writer(fp);w.writerow('first second diff_pp lo_pp hi_pp drop_pct wins ties losses tests'.split())
    for u,v,n in comparisons:
       z=errors[u]-errors[v];avg=z.mean();cluster=np.bincount(idx,weights=z-avg)
       margin=NormalDist().inv_cdf(1-.025/n)*np.linalg.norm(cluster)*np.sqrt(len(cluster)/(len(cluster)-1))/len(q)
       row=[u,v,avg,avg-margin,avg+margin,-100*avg/errors[v].mean(),(z<0).sum(),(z==0).sum(),(z>0).sum(),n]
       w.writerow(row);print(*row)
def test(s,replication=False):
 if replication:
    for path,h in read(out/'locked.json').items():
       assert digest(Path(path).read_bytes())==h
 for name in ['CT','DE','VT']:
    assert (out/name/'branches.json').exists() and (out/name/'frozen.json').exists()
 f=out/s.name;frozen=read(f/'frozen.json');branch=read(f/'branches.json')
 if s.name=='VT':
    old=np.load(s.home/'test.npy')
    assert digest(old) in (folder/s.name/'test.log').read_text()
 q=qry(s,9 if s.name!='VT' else 0,replication);d=q[:,2]
 prefix='million_' if replication else ''
 rows=[];err={}
 def record(name,y,r,sz,sha,valid):
    l,u=r[:,:2].T
    assert np.all((y>=l)&(y<=u)&(y<=2*l)&(l<=d)&(d<=u))
    e=err[name]=100*abs(y/d-1)
    floor=100*np.maximum(0,1-2*l/d)
    assert np.all(floor<=e+1e-12)
    row=[name,sz,sz/s.n,valid,e.mean(),np.median(e),np.quantile(e,.99),e.max(),100*np.mean(e>5),100*np.mean(y<.5*d),100*np.mean(d>2*l),floor.mean(),floor.sum()/e.sum()*100,100*np.mean(u/d-1),100*np.mean(1-l/d),sha,digest(y)]
    print(*row[:7],flush=True);rows.append(row)
 for m in controls+new:
    if replication and m=="aware":continue
    z=frozen[m];a,t,b=load(s,z,base_for(m))
    x,w=prep(a,q);r,_=tree.facts(s,a,q)
    np.testing.assert_array_equal(r[:,:2],w[:,:2])
    y=tree.check(a,t,x,r,q)
    record(m,y,r,len(b),z['sha'],z['valid'])
    if m in ['legacy','protect']:
       for typ in ['high','low','both']:
          if replication and (m!='legacy' or typ!='both'):continue
          name=m+'_'+typ
          p=np.load(f/(name+'.npy'));b=packed(a,p)
          assert branch[name]['sha']==digest(b) and branch[name]['table']==z['sha']
          record(name,verify(a,x,w,p,q),r,len(b),digest(b),branch[name]['valid'])
 with (f/(prefix+'scores.csv')).open('w') as fp:
    w=csv.writer(fp)
    w.writerow('method bytes bpn valid_pct mre_pct median_pct p99_pct max_pct above5_pct below_half_pct capped_pct floor_pct floor_share_pct upper_pct lower_pct model_sha predictions_sha'.split())
    w.writerows(rows)
 pairs=[('protect','upper',6),('protect','legacy',6),('legacy_both','legacy',3),('protect','aware',1),('upper','legacy',1)]
 pairs += [(m+'_'+a,m,1) for m in ['legacy','protect'] for a in ['high','low','both'] if m!='legacy' or a!='both']
 if replication:pairs=[('protect','legacy',3),('protect','upper',3),('legacy_both','legacy',3)]
 compare(q,err,pairs,f/(prefix+'deltas.csv'))
if __name__=='__main__':test(graph(sys.argv[1]),len(sys.argv)>2 and sys.argv[2]=="million")

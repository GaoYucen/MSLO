from build_cost import *
def bands(g):
 s,e,q=check(g)
 archive=Path.home()/'research/distance/research_validation/multi_source/commute20/derived_20261214'
 z=np.load(archive/(g+'.npz'));od=z['od'];w=z['wt'].astype('i8')
 d=np.empty(len(w),'u4');hub(*args(e.h,od),len(d),d.ctypes.data)
 b=np.fromfile(archive/(g+'.bin'),'u1');assert digest(b)==read(out/(g+'.json'))['results'][3]['sha']
 p,_=run17(b,np.c_[od,d]);e.close()
 T=1800000;wrong=(d>=T)!=(p>=T);near=abs(d.astype(float)-T)<=300000
 assert w[wrong].sum()==sum(read(dest/(g+'_task.json'))['tests']['30']['Oracle'][k] for k in ('fp','fn'))
 total=read(dest/(g+'_links.json'))['jobs']
 row=dict(query=digest(q),near=int(w[near].sum()),jobs=total,errors=int(w[wrong].sum()),within=int(w[near&wrong].sum()))
 print(row);save(dest/(g+'_band.json'),row)
if __name__=='__main__':bands(sys.argv[1])

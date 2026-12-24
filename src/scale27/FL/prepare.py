from pathlib import Path
import sys,subprocess,hashlib,time,json,resource
import numpy as np
sys.path[:0]=['new_roads','external12']
import graph,data12
base=Path.home()/'research/distance/wp3'
p=base/'FLverified.osm.pbf'
if not p.exists():p=base/'FL.osm.pbf'
assert hashlib.file_digest(p.open('rb'),'md5').hexdigest()==(base/'FL.md5').read_text().split()[0]
d=base/'FL';d.mkdir(exist_ok=True);graph.folder=d
if not (d/'graph.bin').exists():
 subprocess.run(['/tmp/wp3-ct-import',p,base/'FLverified.arcs'],check=True)
 if p.name=='FL.osm.pbf':(base/'FLverified.osm.pbf').hardlink_to(p)
 graph.graph(base/'FLverified')
n,m=map(int,np.fromfile(d/'graph.bin','u4',2));assert 9000000<=n<=15500000
if not (d/'CH.bin').exists():
 t=time.perf_counter()
 dt,rss=subprocess.check_output(['/tmp/ch16',d/'graph.bin',d/'CH.bin']).split()
 info=dict(md5=(base/'FL.md5').read_text().split()[0],snapshot='2026-12-14',ferries=False,n=n,arcs=m,ch_time=float(dt),ch_peak=int(rss),graph=hashlib.file_digest((d/'graph.bin').open('rb'),'sha256').hexdigest(),pbf=hashlib.file_digest(p.open('rb'),'sha256').hexdigest())
 (d/'source.json').write_text(json.dumps(info,indent=2));print(info)
L=data12.L;ch=L.init(bytes(d/'CH.bin'));tmp=L.query_init(ch)
def truth(p):
 y=np.empty(len(p),'u4');L.pointquery(tmp,p.ctypes.data,len(p),y.ctypes.data);print('range',y.min(),y.max(),p[y.argmax()],(y>=2**26).sum());assert 0<y.min()<=y.max()<2**26
 return np.c_[p,y].astype('i8')
p=np.random.default_rng(561807).integers(n,size=(350000,2));p=p[p[:,0]!=p[:,1]]
key=np.minimum(*p.T)*n+np.maximum(*p.T)
p=np.ascontiguousarray(p[np.sort(np.unique(key,return_index=True)[1])[:330000]],'u4')
start=time.perf_counter();points=truth(p)
info=json.loads((d/'source.json').read_text());info.update(minimum=int(points[:,2].min()),maximum=int(points[:,2].max()))
(d/'source.json').write_text(json.dumps(info,indent=2));print('labels',time.perf_counter()-start)
for name,x in zip(['train','valid','test'],np.split(points,[200000,230000])):np.save(d/(name+'.npy'),x)
L.query_free(tmp);L.release(ch)

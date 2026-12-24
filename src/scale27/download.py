import hashlib,subprocess,sys,concurrent.futures as cf,shutil
from pathlib import Path
base=Path.home()/'research/distance/wp3'
g,name=sys.argv[1:3]
url=f'https://download.geofabrik.de/north-america/us/{name}/{name}-261214.osm.pbf'
d=base/(g+'parts');d.mkdir(exist_ok=True)
def get(*args):return subprocess.check_output(['curl','--max-time','300','--retry','4','-fsSL',*args])
md5=get(url+'.md5');(base/(g+'.md5')).write_bytes(md5)
n=int(get('-r','0-0','-D','-','-o','/dev/null',url).decode().lower().split('content-range: bytes ')[1].split('/')[1].split()[0])
step=8<<20
def part(i):
 p=d/str(i);end=min(n,i+step)
 if not p.exists() or p.stat().st_size!=end-i:get('-r',f'{i}-{end-1}',url,'-o',p)
 assert p.stat().st_size==end-i
 print(i,n,flush=True);return p
with cf.ThreadPoolExecutor(12) as pool:parts=list(pool.map(part,range(0,n,step)))
f=base/(g+'verified.osm.pbf')
with open(f,'wb') as out:
 for p in parts:
  with p.open('rb') as fd:shutil.copyfileobj(fd,out)
assert hashlib.file_digest(f.open('rb'),'md5').hexdigest()==md5.decode().split()[0]
print('verified',url)

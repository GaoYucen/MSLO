import resource,subprocess,hashlib
from pathlib import Path
base=Path.home()/'research/distance/wp3'
h=base/'FL/hubs.bin';f=h if not h.exists() else base/'FL/hubs_repeat.bin'
log=subprocess.check_output(['/tmp/lide-hubs12',h.parent/'CH.bin',f],text=True)
rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
assert rss>0
(h.parent/'hubtime.log').write_text(log+str(rss)+' maximum resident set size\n')
if f!=h:
 assert hashlib.file_digest(f.open('rb'),'sha256').digest()==hashlib.file_digest(h.open('rb'),'sha256').digest()

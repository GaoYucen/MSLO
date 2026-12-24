from build_cost import *
import subprocess
for g in ['FLA','CT','LU','VT','NH','DE']:
 while not (work/(g+'cat.npy')).exists() or not (dest/(g+'_learned.json')).exists() or 'cat' not in read(dest/(g+'_learned.json')):time.sleep(10)
 subprocess.run([sys.executable,'commute20/stratify.py',g],check=True)

from fit11 import *
def path(s):return Path('/private/tmp')/f'lide-prefix-{s.name}-1098458.npy'
def generate(s):
 for g in ['CT','DE','VT']:
    assert (directory/g/'frozen.json').exists()
    if g!='VT':assert (directory/g/'native.json').exists()
 q=qry(s,9 if s.name!='VT' else 0,'prefix')
 assert len(q)==100000
 with path(s).open('xb') as f:np.save(f,q)
if __name__=='__main__':generate(graph(sys.argv[1]))

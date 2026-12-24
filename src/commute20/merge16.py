from build_cost import *
from types import SimpleNamespace
g=sys.argv[1]
src=Path.home()/'research/distance/research_validation/multi_source'/dict(CT='new_roads/CT',DE='shared_codes/DE',VT='joint/VT',FLA='external12/FLA',SYD='external12/SYD',LU='field17/LU',NH='field17/NH')[g]
t=now();z=exact12.merged(SimpleNamespace(home=src));elapsed=now()-t
assert len(z)==read(dest/(g+'_times.json'))['bytes']['CH']
save(dest/(g+'_merge.json'),dict(seconds=elapsed,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sha=digest(z)))

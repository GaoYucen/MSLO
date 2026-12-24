import csv,json,statistics as st
from pathlib import Path
rows=list(csv.DictReader(open('seed_results.csv')))
assert len(rows)==105
for g in 'CT DE VT FLA SYD LU NH'.split():
    a=[r for r in rows if r['graph']==g]
    n=int(a[0]['vertices'])
    def avg(m,key='MRE_pct'):
        group=[r for r in a if r['method']==m]
        assert sorted(int(r['seed']) for r in group)==[42,99,1234]
        return st.mean(float(r[key]) for r in group)
    s,p,o,nn,cat=map(avg,['Single','Precision','Oracle','LandmarkNN','CatBoost'])
    assert all(int(r['bytes'])<=14*n for r in a if r['method'] in ['Single','Precision','Oracle'])
    assert len({r['test_sha256'] for r in a}) == 1
    print(g,*(round(x,5) for x in (s,p,o,nn,cat)))

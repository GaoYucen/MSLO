import csv, json, statistics as st
from pathlib import Path

rows = list(csv.DictReader(open('seed_results.csv')))
assert len(rows) == 105
dev_digests = {}
print('=== 7-graph MRE summary (seeds 42/99/1234: Single, Precision, MSLO, LandmarkNN, CatBoost) ===')
for g in 'CT DE VT FLA SYD LU NH'.split():
    a = [r for r in rows if r['graph'] == g]
    n = int(a[0]['vertices'])
    def avg(m, key='MRE_pct'):
        group = [r for r in a if r['method'] == m]
        assert sorted(int(r['seed']) for r in group) == [42, 99, 1234]
        return st.mean(float(r[key]) for r in group)
    s, p, o, nn, cat = map(avg, ['Single', 'Precision', 'Oracle', 'LandmarkNN', 'CatBoost'])
    assert all(int(r['bytes']) <= 14 * n for r in a if r['method'] in ['Single', 'Precision', 'Oracle'])
    digests = {r['test_sha256'] for r in a}
    assert len(digests) == 1
    dev_digests[g] = next(iter(digests))
    print(f'{g:3s}', *(round(x, 5) for x in (s, p, o, nn, cat)))

hlc = json.loads(Path('hlc_paired_formal02.json').read_text())
graphs = 'CT DE VT FLA SYD LU NH MA FL'.split()
assert set(hlc) == set(graphs)
total_entries = 0
min_sr, max_sr = float('inf'), 0.0
min_sp, max_sp = float('inf'), 0.0
print('\n=== 9-graph paired HLC audit (HLC B/v, HLC us, paired MSLO us, speed ratio, space ratio) ===')
for g in graphs:
    rec = hlc[g]
    n = rec['n']
    assert rec['fallbacks'] == 0 and rec['num_q'] == 100000
    assert rec['mslo_bytes'] <= 14 * n
    if g in dev_digests:
        assert rec['query'] == dev_digests[g]
    med_hlc = rec['median']['HLC']
    med_mslo = rec['median']['MSLO']
    sr = med_hlc / med_mslo
    sp = rec['hlc_bytes'] / rec['mslo_bytes']
    assert abs(sr - rec['speed_ratio']) < 1e-9
    assert abs(sp - rec['space_ratio']) < 1e-9
    total_entries += rec['verified_entries']
    min_sr, max_sr = min(min_sr, sr), max(max_sr, sr)
    min_sp, max_sp = min(min_sp, sp), max(max_sp, sp)
    print(f"{g:3s} {rec['hlc_bpv']:5.2f} B/v  HLC={med_hlc:.3f} us  MSLO={med_mslo:.3f} us  {sr:.2f}x faster  {sp:.2f}x smaller")

assert total_entries == 3150526132
print(f'\nVerified {total_entries:,} exact HLC label entries across 9 graphs: '
      f'{min_sr:.2f}--{max_sr:.2f}x throughput, {min_sp:.2f}--{max_sp:.2f}x space.')

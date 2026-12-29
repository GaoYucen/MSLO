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

nine = list(csv.DictReader(open('nine_graphs_learned.csv')))
assert [r['graph'] for r in nine] == graphs
ma_fl = json.loads(Path('ma_fl_learned_baselines_20261229.json').read_text())
t1_wins = t3_wins = t4_wins = t3_cb20 = 0
best_ratios = []
all_ratios = []
print('\n=== 9-graph learned-baseline audit (Tables 1, 3, and 4) ===')
for r in nine:
    g = r['graph']
    n = int(r['vertices'])
    assert r['query_sha256'] == hlc[g]['query']
    if g in dev_digests:
        assert r['query_sha256'] == dev_digests[g]
    else:
        assert g in ma_fl['splits'] and g in ma_fl['bootstrap42_mslo_replay_sha256']
    for col in ('T4_MSLO_bytes', 'T4_LandmarkNN_bytes', 'T4_CatBoost_bytes', 'T4_Embed_bytes'):
        assert 0 < int(r[col]) <= 14 * n
    m1, nn1, cb1 = float(r['T1_MSLO_mean_pct']), float(r['T1_LandmarkNN_mean_pct']), float(r['T1_CatBoost_mean_pct'])
    m3, nn3, cb3 = float(r['T3_MSLO_pct']), float(r['T3_LandmarkNN_pct']), float(r['T3_CatBoost_pct'])
    m4, nn4, cb4, em4 = float(r['T4_MSLO_pct']), float(r['T4_LandmarkNN_pct']), float(r['T4_CatBoost_pct']), float(r['T4_Embed_pct'])
    t1_wins += int(m1 < min(nn1, cb1))
    t3_wins += int(m3 < min(nn3, cb3))
    t4_wins += int(m4 < min(nn4, cb4, em4))
    t3_cb20 += int(r['T3_CatBoost_sel_run'].startswith('20/20'))
    best_b = min(nn4, cb4, em4)
    best_ratios.append(best_b / m4)
    all_ratios.extend([nn4 / m4, cb4 / m4, em4 / m4])
    print(f'{g:3s} T1_MSLO={m1:.3f}%  T3_MSLO={m3:.3f}%  T4_MSLO={m4:.3f}%  best_compressed={best_b:.3f}% ({best_b/m4:.2f}x)')

assert t1_wins == 7 and t3_wins == 7 and t4_wins == 9 and t3_cb20 == 8
print(f'\nVerified 9-graph learned baselines: T1={t1_wins}/9, T3={t3_wins}/9 (CatBoost 20/20={t3_cb20}/9), '
      f'T4={t4_wins}/9 ({min(best_ratios):.2f}--{max(best_ratios):.2f}x vs strongest compressed baseline; up to {max(all_ratios):.2f}x across all three).')

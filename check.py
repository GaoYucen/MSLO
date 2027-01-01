import csv, json, statistics as st
from pathlib import Path

rows = list(csv.DictReader(open('seed_results.csv')))
assert len(rows) == 105
dev_digests = {}
print('=== 3-seed bootstrap MRE summary (7 networks: Single, Precision, MSLO, LandmarkNN, CatBoost) ===')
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

graphs_asc = 'SYD LU DE FLA VT NH CT MA FL'.split()
p4 = json.loads(Path('paired_4way_9graphs.json').read_text())
assert set(p4) == set(graphs_asc)
ch_speedups, hhl_ratios, hlc_space_ratios, hlc_speedups, mslo_times = [], [], [], [], []
print('\n=== Nine-graph 4-way same-process paired timing summary (Table 2) ===')
for g in graphs_asc:
    q = p4[g]
    assert q['verified_pairs'] == 100000
    assert all(v == 0 for v in q['mismatch'].values())
    assert q['mslo_bytes'] <= 14 * q['n']
    if g in dev_digests:
        assert q['query_sha256'] == dev_digests[g]
    ch_sr = q['ch_us'] / q['mslo_us']
    hhl_sp = q['hhl_bytes'] / q['mslo_bytes']
    hlc_sp = q['hlc_bytes'] / q['mslo_bytes']
    hlc_sr = q['hlc_us'] / q['mslo_us']
    ch_speedups.append(ch_sr)
    hhl_ratios.append(hhl_sp)
    hlc_space_ratios.append(hlc_sp)
    hlc_speedups.append(hlc_sr)
    mslo_times.append(q['mslo_us'])
    print(f"{g:3s} MSLO={q['mslo_us']:.2f} us  CH={q['ch_us']:5.2f} us ({ch_sr:4.1f}x)  "
          f"HHL={q['hhl_bpv']:6.1f} B/v ({hhl_sp:4.1f}x)  HLC={q['hlc_bpv']:4.1f} B/v / {q['hlc_us']:.2f} us ({hlc_sp:.1f}x, {hlc_sr:.1f}x)")

print(f'\nVerified 4-way paired benchmark across 900,000 test pairs (0 mismatches): '
      f'MSLO {min(mslo_times):.2f}--{max(mslo_times):.2f} us/pair, '
      f'{min(ch_speedups):.1f}--{max(ch_speedups):.1f}x faster than CH, '
      f'{min(hhl_ratios):.0f}--{max(hhl_ratios):.0f}x smaller than HHL, '
      f'{min(hlc_space_ratios):.1f}--{max(hlc_space_ratios):.1f}x smaller & '
      f'{min(hlc_speedups):.1f}--{max(hlc_speedups):.1f}x faster than HLC.')

hlc = json.loads(Path('hlc_paired_formal02.json').read_text())
graphs = 'CT DE VT FLA SYD LU NH MA FL'.split()
assert set(hlc) == set(graphs)
total_entries = 0
min_sr, max_sr = float('inf'), 0.0
min_sp, max_sp = float('inf'), 0.0
for g in graphs:
    rec = hlc[g]
    n = rec['n']
    assert rec['fallbacks'] == 0 and rec['num_q'] == 100000
    assert rec['mslo_bytes'] <= 14 * n
    assert rec['query'] == p4[g]['query_sha256']
    sr = rec['median']['HLC'] / rec['median']['MSLO']
    sp = rec['hlc_bytes'] / rec['mslo_bytes']
    assert abs(sr - rec['speed_ratio']) < 1e-9
    assert abs(sp - rec['space_ratio']) < 1e-9
    total_entries += rec['verified_entries']
    min_sr, max_sr = min(min_sr, sr), max(max_sr, sr)
    min_sp, max_sp = min(min_sp, sp), max(max_sp, sp)

assert total_entries == 3150526132
print(f'Verified {total_entries:,} exact HLC label entries (0 fallbacks; 2-way paired HLC: '
      f'{min_sr:.2f}--{max_sr:.2f}x throughput, {min_sp:.2f}--{max_sp:.2f}x space).')

nine = list(csv.DictReader(open('nine_graphs_learned.csv')))
assert [r['graph'] for r in nine] == graphs
ma_fl = json.loads(Path('ma_fl_learned_baselines_20261229.json').read_text())
t1_wins = t3_wins = t4_wins = t3_cb20 = 0
best_ratios, all_ratios, t3_win_ratios = [], [], []
print('\n=== Nine-graph learned-baseline summary (3-seed, 20-stage dense, and <=14 B/v) ===')
by_g = {r['graph']: r for r in nine}
for g in graphs_asc:
    r = by_g[g]
    n = int(r['vertices'])
    assert r['query_sha256'] == hlc[g]['query'] == p4[g]['query_sha256']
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
    best_t3 = min(nn3, cb3)
    if m3 < best_t3:
        t3_wins += 1
        t3_win_ratios.append(best_t3 / m3)
    t4_wins += int(m4 < min(nn4, cb4, em4))
    t3_cb20 += int(r['T3_CatBoost_sel_run'].startswith('20/20'))
    best_b = min(nn4, cb4, em4)
    best_ratios.append(best_b / m4)
    all_ratios.extend([nn4 / m4, cb4 / m4, em4 / m4])
    print(f'{g:3s} 3seed={m1:.3f}%  full={m4:.3f}%  best_<=14B={best_b:.3f}% ({best_b/m4:.2f}x)  '
          f'20stg_dense={best_t3:.3f}% ({best_t3/m3:.2f}x)')

assert t1_wins == 7 and t3_wins == 7 and t4_wins == 9 and t3_cb20 == 8
print(f'\nVerified 9-graph learned baselines: dense 4-stage wins={t1_wins}/9, '
      f'dense 20-stage wins={t3_wins}/9 ({min(t3_win_ratios):.2f}--{max(t3_win_ratios):.2f}x on winning graphs), '
      f'<=14 B/v wins={t4_wins}/9 ({min(best_ratios):.2f}--{max(best_ratios):.2f}x vs strongest compressed baseline; '
      f'up to {max(all_ratios):.2f}x across all three).')

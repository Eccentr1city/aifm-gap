#!/usr/bin/env python3
"""Summarize experiments/small_cluster_mc_<who>.json: chance of ASI within T years
of the cut, and the 10th-percentile time, by scenario and conditioning group.

    .venv/bin/python experiments/small_cluster_mc_summary.py daniel
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
who = sys.argv[1]
D = json.loads((ROOT / 'experiments' / f'small_cluster_mc_{who}.json').read_text())
rows = [r for r in D['rows'] if 'error' not in r]
# Drop parameter draws the present already rules out: those in which the unrestricted model
# has a Superhuman AI Researcher before the cut date of 1 Dec 2026.
rows = [r for r in rows if r['base']['SAR'] is None or r['base']['SAR'] > 2026.915]
inb = lambda v, b: b[0] <= v < b[1]
groups = {'all draws': [r for r in rows if r['unconditional']],
          '~1.7x in Nov 2026': [r for r in rows if inb(r['nov'], D['nov_bin'])],
          '~1.7x Nov and ~1.2x May': [r for r in rows if inb(r['nov'], D['nov_bin']) and inb(r['may'], D['may_bin'])]}
out = {}
for gname, grp in groups.items():
    print(f"\n=== {who}: {gname} ({len(grp)} draws; AC reached before 2100 in {sum(r['base']['AC'] is not None for r in grp)})")
    out[gname] = {}
    for at in ('AC', 'SAR'):
        for team in ('none', 'experts10'):
            print(f"  cut at {at}, {'no humans' if team == 'none' else '10 expert humans'}:   P(ASI within 5 / 10 / 20 / 50 yr)   10th pct   median")
            for n in D['sizes']:
                key = f'{at}|{int(n)}|{team}'
                ys = [r['cells'][key][0] for r in grp if key in r['cells'] and r['cells'][key] != 'error']
                y = np.array([np.inf if v is None else v for v in ys])
                if not len(y): continue
                p = [float((y <= T).mean()) for T in (5, 10, 20, 50)]
                q10, q50 = np.quantile(y, 0.1), np.quantile(y, 0.5)
                f = lambda v: '   >50' if not np.isfinite(v) else f"{v:6.1f}"
                print(f"    {int(n):>9,} H100e   " + '  '.join(f"{x:4.0%}" for x in p) + f"       {f(q10)}   {f(q50)}   (n={len(y)})")
                out[gname][key] = {'n': len(y), 'p': p, 'q10': None if not np.isfinite(q10) else float(q10), 'q50': None if not np.isfinite(q50) else float(q50)}
# what separates fast from slow draws
grp = groups['all draws']; key = 'AC|10000|none'
y = np.array([np.inf if r['cells'][key][0] is None else r['cells'][key][0] for r in grp if key in r['cells'] and r['cells'][key] != 'error'])
x = np.array([r['params']['inv_compute_anchor_exp_cap'] for r in grp if key in r['cells'] and r['cells'][key] != 'error'])
print(f"\n10k H100e at AC, no humans, all draws: P(ASI within 50 yr) by the experiment-compute parameter")
for lo, hi in [(1, 1.5), (1.5, 2), (2, 2.8), (2.8, 4), (4, 11)]:
    m = (x >= lo) & (x < hi)
    if m.sum(): print(f"   slowdown from 10x less compute in [{lo}, {hi}): {float((y[m] <= 50).mean()):4.0%} within 50 yr, {float((y[m] <= 20).mean()):4.0%} within 20 yr  (n={int(m.sum())})")
(ROOT / 'experiments' / f'small_cluster_mc_{who}_summary.json').write_text(json.dumps(out))

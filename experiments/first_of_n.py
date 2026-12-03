#!/usr/bin/env python3
"""If N identical, independent projects each draw their time-to-ASI from the
single-project distribution F, the first succeeds by t with probability
1 - (1 - F(t))^N. Report the time at which that reaches 10% and 50%.

    .venv/bin/python experiments/first_of_n.py daniel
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
groups = {'all draws': [r for r in rows if r['unconditional']], '~1.7x in Nov 2026': [r for r in rows if inb(r['nov'], D['nov_bin'])]}


def time_at(y, target, n):
    """Smallest t with 1-(1-F(t))^n >= target, from the empirical F. Returns (t, k) where k is
    the number of draws at or below t (k < 3 means the answer rests on the extreme tail)."""
    need = 1 - (1 - target) ** (1 / n)          # required single-project probability
    ys = np.sort(y); k = int(np.ceil(need * len(ys)))
    k = max(k, 1)
    return (float(ys[k - 1]) if np.isfinite(ys[k - 1]) else None), k, need


for gname, grp in groups.items():
    print(f"\n=== {who}: {gname}; cut at AC, no humans. Years until the chance that at least one of N projects has reached ASI passes 10% / 50%")
    for size in D['sizes']:
        key = f'AC|{int(size)}|none'
        y = np.array([np.inf if r['cells'][key][0] is None else r['cells'][key][0] for r in grp if key in r['cells'] and r['cells'][key] != 'error'])
        cells = []
        for n in (1, 10, 100):
            for target in (0.1, 0.5):
                t, k, need = time_at(y, target, n)
                s = '>50' if t is None else f"{t:.1f}"
                cells.append(f"{s}{'*' if k < 3 else ''}")
        print(f"   {int(size):>9,} H100e (n={len(y)})   N=1: {cells[0]:>6} / {cells[1]:>6}    N=10: {cells[2]:>6} / {cells[3]:>6}    N=100: {cells[4]:>6} / {cells[5]:>6}")
    print("   * rests on fewer than 3 draws, so it is only an upper bound on the true value")

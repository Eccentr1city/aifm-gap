#!/usr/bin/env python3
"""Condition the hidden-cluster Monte Carlo on worlds where a full frontier lab goes from AC to ASI
within a year (in the unrestricted model), and ask how long AIs alone take on a small fixed cluster.

    .venv/bin/python experiments/fast_takeoff_conditioning.py daniel [max_gap_years]
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
who = sys.argv[1]; GAP = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
D = json.loads((ROOT / 'experiments' / f'small_cluster_mc_big_{who}.json').read_text())
rows = [r for r in D['rows'] if 'error' not in r and r['first_n'] and (r['base']['SAR'] is None or r['base']['SAR'] > 2026.915)]
gap = lambda r: (r['base']['ASI'] - r['base']['AC']) if r['base']['AC'] is not None and r['base']['ASI'] is not None else np.inf
fast = [r for r in rows if gap(r) <= GAP]
g = np.array([gap(r) for r in fast])
print(f"{who}: {len(fast)} of {len(rows)} draws ({100 * len(fast) / len(rows):.1f}%) have AC->ASI within {GAP} yr at a full lab; "
      f"their median AC->ASI is {np.median(g):.2f} yr; median AC date {np.median([r['base']['AC'] for r in fast]):.1f}; "
      f"{sum(D['nov_bin'][0] <= r['nov'] < D['nov_bin'][1] for r in fast)} are also ~1.7x today")
q = lambda y, p: (lambda v: f"{v:.1f}" if np.isfinite(v) else '>50')(np.sort(y)[max(int(np.ceil(p * len(y))) - 1, 0)])
for team in ('none', 'experts10'):
    print(f"\n{team}: years from the cut to ASI")
    print(f"{'H100e':>10} | within 1 / 2 / 5 / 10 / 20 / 50 yr                 | 10th / 25th / 50th / 75th pct | median slowdown vs full lab")
    for i, size in enumerate(D['sizes']):
        y = np.array([np.inf if team not in r or r[team]['asi'][i] is None else r[team]['asi'][i] for r in fast])
        p = ' / '.join(f"{100 * np.mean(y <= h):4.0f}%" for h in (1, 2, 5, 10, 20, 50))
        ratio = np.median(np.where(np.isfinite(y), y, 1e9) / np.maximum(g, 1e-3))
        print(f"{int(size):>10,} | {p} | {q(y, .1):>5} / {q(y, .25):>5} / {q(y, .5):>5} / {q(y, .75):>5} | {'>' + format(50 / np.median(g), '.0f') if ratio > 1e6 else format(ratio, '.0f')}x")

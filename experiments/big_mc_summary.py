#!/usr/bin/env python3
"""Tails of the 10,000-draw hidden-cluster Monte Carlo (small_cluster_mc_big.py).

Times are years after the cut (at AC, or 1 Dec 2026 if AC is earlier). For N identical,
independent projects the first succeeds by t with probability 1 - (1 - F(t))^N.

    .venv/bin/python experiments/big_mc_summary.py eli
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
who = sys.argv[1]
D = json.loads((ROOT / 'experiments' / f'small_cluster_mc_big_{who}.json').read_text())
ok = [r for r in D['rows'] if 'error' not in r]
# Drop draws the present already rules out (unrestricted model has SAR before 1 Dec 2026).
rows = [r for r in ok if r['base']['SAR'] is None or r['base']['SAR'] > 2026.915]
print(f"{who}: {len(D['rows'])} draws, {len(D['rows']) - len(ok)} errors, {len(ok) - len(rows)} ruled out by the present"
      + (' (PARTIAL)' if D.get('partial') else ''))
inb = lambda v, b: b[0] <= v < b[1]
groups = {'all draws': [r for r in rows if r['first_n']], '~1.7x in Nov 2026': [r for r in rows if inb(r['nov'], D['nov_bin'])]}


def years(grp, team, ms, i):
    """inf when the milestone is missed within the horizon, or AC never arrives."""
    return np.array([np.inf if team not in r or r[team][ms][i] is None else r[team][ms][i] for r in grp])


def time_at(y, target, n):
    need = 1 - (1 - target) ** (1 / n)
    ys = np.sort(y); k = max(int(np.ceil(need * len(ys))), 1)
    return (f"{ys[k - 1]:.1f}" if np.isfinite(ys[k - 1]) else '>50') + ('*' if k < 5 else '')


for gname, grp in groups.items():
    for team in ('none', 'experts10'):
        for ms in ('asi', 'ted'):
            print(f"\n=== {who} | {gname} (n={len(grp)}) | {team} | {ms.upper()}")
            print(f"{'H100e':>10} | P within 5 / 10 / 20 / 50 yr      | yrs to 10% / 50%:  N=1          N=10          N=100")
            for i, size in enumerate(D['sizes']):
                y = years(grp, team, ms, i)
                p = ' / '.join(f"{100 * np.mean(y <= h):5.1f}%" for h in (5, 10, 20, 50))
                f = '   '.join(f"{time_at(y, .1, n):>5} / {time_at(y, .5, n):>5}" for n in (1, 10, 100))
                print(f"{int(size):>10,} | {p} | {f}")
print("\n* rests on fewer than 5 draws")

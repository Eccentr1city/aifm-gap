#!/usr/bin/env python3
"""Build the interactive page for the 10,000-draw hidden-cluster Monte Carlo.

Reads experiments/small_cluster_mc_big_{daniel,eli}.json and writes
experiments/hidden_cluster.html (page fragment) and docs/hidden-cluster.html (standalone).

    .venv/bin/python experiments/build_hidden_cluster_page.py
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRID = np.round(np.logspace(np.log10(0.02), np.log10(50), 220), 4)
HORIZONS = [5, 10, 20, 50]
PARAMS = {
    'inv_compute_anchor_exp_cap': 'Slowdown from 10x less experiment compute',
    'ai_research_taste_slope': 'AI research taste slope (SDs per progress-year)',
    'ai_research_taste_at_coding_automation_anchor_sd': 'AI research taste at AC (SDs)',
    'median_to_top_taste_multiplier': 'Median-to-top researcher taste multiplier',
    'inf_labor_asymptote': 'Speedup from unlimited coding labor',
    'inf_compute_asymptote': 'Speedup from unlimited experiment compute',
    'rho_coding_labor': 'Coding labor substitutability (rho)',
}
out = {'grid': GRID.tolist(), 'horizons': HORIZONS, 'params': PARAMS, 'who': {}}
for who in ('daniel', 'eli'):
    D = json.loads((ROOT / 'experiments' / f'small_cluster_mc_big_{who}.json').read_text())
    ok = [r for r in D['rows'] if 'error' not in r]
    rows = [r for r in ok if r['base']['SAR'] is None or r['base']['SAR'] > 2026.915]
    gap = lambda r: r['base']['ASI'] - r['base']['AC'] if r['base']['AC'] is not None and r['base']['ASI'] is not None else np.inf
    groups = {'all': [r for r in rows if r['first_n']], 'cond': [r for r in rows if D['nov_bin'][0] <= r['nov'] < D['nov_bin'][1]],
              'fast': [r for r in rows if r['first_n'] and gap(r) <= 1.0]}   # a full lab goes AC -> ASI within a year
    W = {'sizes': D['sizes'], 'total': len(D['rows']), 'errors': len(D['rows']) - len(ok), 'ruled_out': len(ok) - len(rows),
         'n': {g: len(v) for g, v in groups.items()}, 'cdf': {}, 'dec': {}}
    for g, grp in groups.items():
        for team in ('none', 'experts10'):
            for ms in ('asi', 'ted'):
                Y = np.array([[np.inf if team not in r or r[team][ms][i] is None else max(r[team][ms][i], 0.0)
                               for i in range(len(D['sizes']))] for r in grp])
                W['cdf'][f'{g}|{team}|{ms}'] = [[int((Y[:, i] <= t).sum()) for t in GRID] for i in range(len(D['sizes']))]
                if g != 'all':
                    continue
                for p in PARAMS:
                    x = np.array([r['params'][p] for r in grp], float)
                    order = np.argsort(x, kind='stable'); bins = np.array_split(order, 10)
                    W['dec'][f'{team}|{ms}|{p}'] = {
                        'x': [round(float(np.median(x[b])), 3) for b in bins], 'n': [len(b) for b in bins],
                        'k': [[[int((Y[b, i] <= h).sum()) for b in bins] for i in range(len(D['sizes']))] for h in HORIZONS]}
    out['who'][who] = W

INFERNO = ['#000004', '#1b0c41', '#4a0c6b', '#781c6d', '#a52c60', '#cf4446', '#ed6925', '#fb9b06', '#f7d13d', '#fcffa4']
def inferno(t):
    t = min(max(t, 0), 1) * (len(INFERNO) - 1); i = min(int(t), len(INFERNO) - 2); f = t - i
    a, b = INFERNO[i], INFERNO[i + 1]
    return '#' + ''.join(f"{round(int(a[j:j+2], 16) * (1 - f) + int(b[j:j+2], 16) * f):02x}" for j in (1, 3, 5))
light = ';'.join(f"--s{i}:{inferno(0.86 - 0.74 * i / 6)}" for i in range(7))   # s0 = largest cluster = brightest
dark = ';'.join(f"--s{i}:{inferno(0.97 - 0.67 * i / 6)}" for i in range(7))

page = (ROOT / 'experiments' / 'hidden_cluster_template.html').read_text()
page = page.replace('/*SERIES_LIGHT*/', light).replace('/*SERIES_DARK*/', dark).replace('/*DATA*/null', json.dumps(out, separators=(',', ':')))
(ROOT / 'experiments' / 'hidden_cluster.html').write_text(page)
(ROOT / 'docs' / 'hidden-cluster.html').write_text(
    '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
    '<style>body{margin:0;font:14px system-ui,sans-serif}[hidden]{display:none!important}</style></head><body>\n' + page + '\n</body></html>\n')
print('wrote', len(page) // 1024, 'KB')

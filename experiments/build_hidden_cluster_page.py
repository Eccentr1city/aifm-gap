#!/usr/bin/env python3
"""Build the interactive page for the 10,000-draw hidden-cluster Monte Carlo.

Reads experiments/small_cluster_mc_big_{daniel,eli}.json and writes
  experiments/hidden_cluster.html      the page (fragment, published as an artifact)
  docs/hidden-cluster.html             the same page, standalone, for GitHub Pages
  docs/hc-{daniel,eli}.json            per-run data the page fetches and filters in the browser

    .venv/bin/python experiments/build_hidden_cluster_page.py
"""
import base64, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRID = np.round(np.logspace(np.log10(0.02), np.log10(50), 220), 4)
PARAMS = {
    'inv_compute_anchor_exp_cap': 'Slowdown from 10x less experiment compute',
    'ai_research_taste_slope': 'AI research taste slope (SDs per progress-year)',
    'ai_research_taste_at_coding_automation_anchor_sd': 'AI research taste at AC (SDs)',
    'median_to_top_taste_multiplier': 'Median-to-top researcher taste multiplier',
    'inf_labor_asymptote': 'Speedup from unlimited coding labor',
    'inf_compute_asymptote': 'Speedup from unlimited experiment compute',
    'rho_coding_labor': 'Coding labor substitutability (rho)',
}
BIG = 999.0   # stands for "never" in the gap columns
for who in ('daniel', 'eli'):
    D = json.loads((ROOT / 'experiments' / f'small_cluster_mc_big_{who}.json').read_text())
    ok = [r for r in D['rows'] if 'error' not in r]
    rows = [r for r in ok if r['base']['SAR'] is None or r['base']['SAR'] > 2026.915]
    b = lambda r, k: r['base'][k]
    gap = lambda r, k: round(b(r, k) - b(r, 'AC'), 3) if b(r, 'AC') is not None and b(r, k) is not None else BIG
    cols = {'nov': [r['nov'] for r in rows], 'may': [r['may'] for r in rows],
            'ac': [b(r, 'AC') if b(r, 'AC') is not None else 2100.0 for r in rows],
            'gap': [gap(r, 'ASI') for r in rows], 'gted': [gap(r, 'TED-AI') for r in rows]}
    for p in PARAMS:
        cols['p_' + p] = [float(f"{r['params'][p]:.4g}") for r in rows]
    T = np.full((len(rows), 2, 2, len(D['sizes'])), 255, np.uint8)   # index into GRID of the first time >= t; 255 = missed
    for n, r in enumerate(rows):
        for a, team in enumerate(('none', 'experts10')):
            for m, ms in enumerate(('asi', 'ted')):
                for i, t in enumerate(r.get(team, {}).get(ms, [])):
                    if t is not None:
                        T[n, a, m, i] = min(int(np.searchsorted(GRID, max(t, 0.0) - 1e-9)), len(GRID) - 1)
    out = {'sizes': D['sizes'], 'total': len(D['rows']), 'errors': len(D['rows']) - len(ok), 'ruled_out': len(ok) - len(rows),
           'first': [int(r['first_n']) for r in rows], 'cols': cols, 'T': base64.b64encode(T.tobytes()).decode()}
    path = ROOT / 'docs' / f'hc-{who}.json'; path.write_text(json.dumps(out, separators=(',', ':')))
    print(who, len(rows), 'runs', path.stat().st_size // 1024, 'KB')

INFERNO = ['#000004', '#1b0c41', '#4a0c6b', '#781c6d', '#a52c60', '#cf4446', '#ed6925', '#fb9b06', '#f7d13d', '#fcffa4']
def inferno(t):
    t = min(max(t, 0), 1) * (len(INFERNO) - 1); i = min(int(t), len(INFERNO) - 2); f = t - i
    a, b = INFERNO[i], INFERNO[i + 1]
    return '#' + ''.join(f"{round(int(a[j:j+2], 16) * (1 - f) + int(b[j:j+2], 16) * f):02x}" for j in (1, 3, 5))
light = ';'.join(f"--s{i}:{inferno(0.86 - 0.74 * i / 6)}" for i in range(7))   # s0 = largest cluster = brightest
dark = ';'.join(f"--s{i}:{inferno(0.97 - 0.67 * i / 6)}" for i in range(7))

page = (ROOT / 'experiments' / 'hidden_cluster_template.html').read_text()
meta = {'grid': GRID.tolist(), 'params': PARAMS}
page = page.replace('/*SERIES_LIGHT*/', light).replace('/*SERIES_DARK*/', dark).replace('/*META*/null', json.dumps(meta, separators=(',', ':')))
(ROOT / 'experiments' / 'hidden_cluster.html').write_text(page)
(ROOT / 'docs' / 'hidden-cluster.html').write_text(
    '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
    '<style>body{margin:0;font:14px system-ui,sans-serif}[hidden]{display:none!important}</style></head><body>\n' + page + '\n</body></html>\n')
print('wrote page', len(page) // 1024, 'KB')

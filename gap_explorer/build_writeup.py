#!/usr/bin/env python3
"""Fill gap_explorer/writeup_template.html with numbers from results/report_data.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'results' / 'report_data.json').read_text())
r1 = lambda v: None if v is None else round(v, 1)

data = {
    'mc': {who: {'n_screen': m['n_screen'], 'share_nov': m['share_nov'], 'share_both': m['share_both'],
                 'tables': {g: {ms: {'date': t['median_date'], 'n': t['n'], 'delay': {k: [r1(x) for x in v] for k, v in t['delay'].items()}}
                                for ms, t in tab.items()} for g, tab in m['tables'].items()},
                 'fit': {k: {kk: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in vv.items()} for kk, vv in v.items() if kk != 'per_decade_by_speed'}
                         for k, v in m['fit'].items()},
                 'stages': {g: {k: {'n': v['n'], 'base': [round(x, 1) for x in v['base_months']], 'ratio': {gg: [round(x, 2) for x in r] for gg, r in v['ratio'].items()}} for k, v in st.items()} for g, st in m['stages'].items() if g in ('all', 'both')},
                 'speed': m['fit']['14:ASI']['per_decade_by_speed']}
           for who, m in D['mc'].items()},
    'points': [[p['actual'], p['rule'], p['reduced']] for who in D['mc'] for p in D['mc'][who]['points'] if p['g'] == '14' and p['m'] == 'ASI'],
    'single': {pid: {'name': {'q35-near-ac-coding': 'Fast example'}.get(pid, w['name']), 'sweep': [[s['gap']] + [r1(s['delay'][k]) for k in ('AC', 'SAR', 'TED-AI', 'ASI')] for s in w['sweep']],
                     'decomposition': {g: [[s['label'], r1(s['delay']['ASI'])] for s in steps] for g, steps in w['decomposition'].items()}}
               for pid, w in D['single'].items()},
    'sens': {pid: [[r['group'], r['label']] + [r1(r['delay'][k]) for k in ('AC', 'SAR', 'TED-AI', 'ASI')] for r in w['rows']] for pid, w in D['sensitivity'].items()},
}
html = (HERE / 'writeup_template.html').read_text().replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':')))
explorer = HERE / 'results' / 'explorer.json'
if explorer.exists():
    html = html.replace('/*__EXPLORER__*/null', explorer.read_text())
(HERE / 'writeup.html').write_text(html)
# A standalone copy for GitHub Pages (the artifact version is a fragment without a document skeleton).
docs = HERE.parent / 'docs'
(docs / 'index.html').write_text('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                                 '<meta name="viewport" content="width=device-width, initial-scale=1">\n' + html.split('\n', 1)[0]
                                 + '\n</head>\n<body style="margin:0">\n' + html.split('\n', 1)[1] + '\n</body>\n</html>\n')
(docs / '.nojekyll').write_text('')
print('wrote writeup.html', len(html) // 1024, 'KB;', len(data['points']), 'scatter points')

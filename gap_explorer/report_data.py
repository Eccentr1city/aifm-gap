#!/usr/bin/env python3
"""Assemble every number and chart series used in the write-up into one JSON.

    python gap_explorer/report_data.py     # writes gap_explorer/results/report_data.json
"""
import json, logging, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import server, reduced_model as rm  # noqa: E402
from progress_model import Parameters, ProgressModel  # noqa: E402
from progress_model.time_series import generate_time_series_from_dict  # noqa: E402

logging.disable(logging.CRITICAL)
START = 2026.915
MS = {'AC': 'AC', 'SAR': 'SAR-level-experiment-selection-skill', 'TED-AI': 'TED-AI', 'ASI': 'ASI'}
WORLDS = {'daniel-08-16-26': "Daniel's median", 'eli-08-16-26': "Eli's median", 'q35-near-ac-coding': "Q3.5 example"}
RES = HERE / 'results'


def run(pid, gap=0, **kw):
    P = server.PRESETS[pid]
    data = generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV)
    mp = {k: v for k, v in P.items() if k in server._KNOWN}
    mp.update(rnd_deployment_lag_years=gap / 365.25, rnd_deployment_lag_start=START, **kw)
    m = ProgressModel(Parameters(**mp), data)
    m.compute_progress_trajectory([2017.0, 2060.0], 0.0)
    return m


def dates(m):
    ms = m.results['milestones']
    return {k: (ms[v]['time'] if ms.get(v, {}).get('time') is not None else None) for k, v in MS.items()}


def single_runs():
    out = {}
    for pid, name in WORLDS.items():
        base = run(pid); bd = dates(base); r = base.results
        t = np.asarray(r['times']); U = np.asarray(r['ai_sw_progress_mult_ref_present_day']); lnU = np.log(U)
        ing = rm.ingredients(base)
        w = {'name': name, 'baseline': bd, 'U_start': float(np.interp(START, t, U)),
             'U': {k: float(np.exp(np.interp(v, t, lnU))) for k, v in bd.items()},
             'efold_days': {k: float(365.25 / np.interp(v, t, np.gradient(lnU, t))) for k, v in bd.items()},
             'a': {k: float(np.interp(v, ing['t'], ing['a'])) for k, v in bd.items()},
             'sweep': [], 'decomposition': {}, 'speed': []}
        ub = np.gradient(lnU, t)
        for gap in (7, 14, 30, 60, 90, 180, 270, 365):
            g = run(pid, gap); gd = dates(g)
            row = {'gap': gap, 'delay': {k: (gd[k] - bd[k]) * 365.25 for k in MS}}
            if gap in (14, 90, 270):
                tg = np.asarray(g.results['times']); ug = np.gradient(np.log(np.asarray(g.results['ai_sw_progress_mult_ref_present_day'])), tg)
                mb = (t > START) & (t < bd['ASI']); mg = (tg > START) & (tg < gd['ASI'])
                w['speed'].append({'gap': gap, 'no_gap_per_gap': float(ub[mb].max() * gap / 365.25), 'with_gap_per_gap': float(ug[mg].max() * gap / 365.25),
                                   'no_gap_per_year': float(ub[mb].max()), 'with_gap_per_year': float(ug[mg].max())})
                ts, p = rm.simulate(ing, gap / 365.25, START)
                row['reduced'] = {k: rm.delay_days(ing, ts, p, bd[k]) if bd[k] > START else None for k in MS}
            if gap in (14, 90):
                tau = gap / 365.25
                steps = [('One gap per e-folding of uplift (pure loop, no saturation)',
                          {k: float(tau * 365.25 * (np.interp(bd[k], ing['t'], ing['L']) - np.interp(START, ing['t'], ing['L']))) for k in MS})]
                for label, kw in [('Loop saturates: a gap-old model cannot be arbitrarily far behind', dict(exogenous_inputs=False, calendar_compute=False, cumulative_capability=False)),
                                  ('Experiment compute and staff keep growing on the calendar', dict(calendar_compute=False, cumulative_capability=False)),
                                  ('Training compute keeps arriving on the calendar', dict(cumulative_capability=False)),
                                  ('Capability is cumulative, so it responds to research slowly', dict())]:
                    ts, p = rm.simulate(ing, tau, START, **kw)
                    steps.append((label, {k: rm.delay_days(ing, ts, p, bd[k]) if bd[k] > START else None for k in MS}))
                steps.append(('Full model', row['delay']))
                w['decomposition'][str(gap)] = [{'label': l, 'delay': d} for l, d in steps]
            w['sweep'].append(row)
        # frozen inputs after AC (the model's software-only mode)
        fb = run(pid, sos_mode=True); fg = run(pid, 14, sos_mode=True)
        fbd, fgd = dates(fb), dates(fg)
        w['frozen_inputs_14'] = {k: (None if fbd[k] is None or fgd[k] is None else (fgd[k] - fbd[k]) * 365.25) for k in MS}
        # trajectories for one chart
        g90 = run(pid, 90); t2 = np.asarray(g90.results['times']); keep = (t >= 2026.5) & (t <= max(dates(g90)['ASI'], bd['ASI']) + 0.3)
        w['traj'] = {'t': t[keep][::3].round(3).tolist(), 'U0': U[keep][::3].tolist(),
                     'U90': np.asarray(g90.results['ai_sw_progress_mult_ref_present_day'])[keep][::3].tolist()}
        out[pid] = w
        print(pid, 'done', flush=True)
    return out


def monte_carlo():
    out = {}
    q = lambda x, p: float(np.quantile(x, p)) if len(x) else None
    for who in ('daniel', 'eli'):
        mc_path, dg_path = RES / f'mc_{who}.json', RES / f'diag_{who}.json'
        if not (mc_path.exists() and dg_path.exists()):
            continue
        D = json.loads(mc_path.read_text()); G = {r['id']: r for r in json.loads(dg_path.read_text())['rows'] if 'error' not in r}
        rows = [r for r in D['rows'] if 'error' not in r and r['id'] in G]
        inb = lambda v, b: b[0] <= v < b[1]
        groups = {'all': [r for r in rows if r['unconditional']],
                  'nov': [r for r in rows if inb(r['nov'], D['nov_bin'])],
                  'both': [r for r in rows if inb(r['nov'], D['nov_bin']) and inb(r['may'], D['may_bin'])]}
        nov = np.array(D['screen']['nov']); may = np.array(D['screen']['may'])
        res = {'n_screen': D['screen']['n'], 'share_nov': float(((nov >= D['nov_bin'][0]) & (nov < D['nov_bin'][1])).mean()),
               'share_both': float(((nov >= D['nov_bin'][0]) & (nov < D['nov_bin'][1]) & (may >= D['may_bin'][0]) & (may < D['may_bin'][1])).mean()),
               'tables': {}, 'points': [], 'fit': {}}
        for gname, grp in groups.items():
            tab = {}
            for m in MS:
                base = [r['arms']['0'][m] if r['arms']['0'][m] is not None else np.inf for r in grp]
                med = float(np.median(base)) if grp else None
                tab[m] = {'median_date': med if med is not None and np.isfinite(med) else None, 'n': len(grp), 'delay': {}}
                for g in ('14', '60', '90'):
                    d = [(r['arms'][g][m] - r['arms']['0'][m]) * 365.25 for r in grp if r['arms']['0'][m] is not None and r['arms'][g][m] is not None]
                    tab[m]['delay'][g] = [q(d, .1), q(d, .5), q(d, .9)]
            res['tables'][gname] = tab
            # How much longer each stage (the interval between two milestones) takes under the rule.
            stages = {}
            for m0, m1 in [('AC', 'SAR'), ('SAR', 'TED-AI'), ('TED-AI', 'ASI'), ('AC', 'ASI'), ('SAR', 'ASI')]:
                ok = [r for r in grp if all(r['arms'][g][m] is not None for g in ('0', '14', '60', '90') for m in (m0, m1))]
                base = np.array([r['arms']['0'][m1] - r['arms']['0'][m0] for r in ok])
                keep = base > 0.02            # skip draws where the two milestones coincide
                st = {'n': int(keep.sum()), 'base_months': [q(base[keep] * 12, .1), q(base[keep] * 12, .5), q(base[keep] * 12, .9)], 'ratio': {}}
                for g in ('14', '60', '90'):
                    dur = np.array([r['arms'][g][m1] - r['arms'][g][m0] for r in ok])
                    st['ratio'][g] = [q((dur / np.where(keep, base, 1))[keep], .1), q((dur / np.where(keep, base, 1))[keep], .5), q((dur / np.where(keep, base, 1))[keep], .9)]
                stages[m0 + ' to ' + m1] = st
            res.setdefault('stages', {})[gname] = stages
        # rule-of-thumb and reduced-model checks, draw by draw
        discount = {'14': 1.0, '60': 0.9, '90': 0.8}
        for g in ('14', '60', '90'):
            for m in MS:
                act, rule, red, naive, years = [], [], [], [], []
                for r in rows:
                    d = G[r['id']]; tb, tg = r['arms']['0'][m], r['arms'][g][m]
                    if tb is None or tg is None or tb <= D['gap_start'] + 0.05 or d['U'].get(m) is None: continue
                    a = (tg - tb) * 365.25
                    decades = np.log10(d['U'][m] / d['U_start'])
                    rr = d['reduced'].get(g, {}).get(m)
                    if decades <= 0.05 or a <= 0.5: continue
                    act.append(a); rule.append(float(g) * decades * discount[g]); naive.append(float(g) * d['L_gain'][m]); red.append(rr if rr is not None else np.nan); years.append(tb - D['gap_start'])
                act, rule, red, naive, years = map(np.array, (act, rule, red, naive, years))
                ok = np.isfinite(red) & (red > 0)
                stat = lambda pred, a: {'median_ratio': q(a / pred, .5), 'p10': q(a / pred, .1), 'p90': q(a / pred, .9),
                                        'within_30pct': float((np.abs(np.log(a / pred)) < np.log(1.3)).mean()), 'within_2x': float((np.abs(np.log(a / pred)) < np.log(2)).mean()),
                                        'r_log': float(np.corrcoef(np.log(a), np.log(pred))[0, 1]), 'n': int(len(a))}
                res['fit'][f'{g}:{m}'] = {'rule': stat(rule, act), 'reduced': stat(red[ok], act[ok]), 'naive': stat(naive, act),
                                         'per_decade_by_speed': [[q(years[(years >= lo) & (years < hi)], .5), q((act / (rule / discount[g]))[(years >= lo) & (years < hi)], .5), int(((years >= lo) & (years < hi)).sum())]
                                                                 for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 100)]]}
                if g in ('14', '90') and m in ('SAR', 'ASI'):
                    idx = np.arange(len(act))[:: max(1, len(act) // 350)]
                    res['points'] += [{'g': g, 'm': m, 'actual': round(float(act[i]), 1), 'rule': round(float(rule[i]), 1),
                                       'reduced': (round(float(red[i]), 1) if np.isfinite(red[i]) else None), 'years': round(float(years[i]), 2)} for i in idx]
        out[who] = res
    return out


if __name__ == '__main__':
    path = RES / 'report_data.json'
    data = json.loads(path.read_text()) if path.exists() else {}
    which = sys.argv[1:] or ['single', 'mc', 'sens']
    if 'single' in which: data['single'] = single_runs()
    if 'mc' in which: data['mc'] = monte_carlo()
    if 'sens' in which and (RES / 'sensitivity.json').exists(): data['sensitivity'] = json.loads((RES / 'sensitivity.json').read_text())
    path.write_text(json.dumps(data))
    print('wrote', path)

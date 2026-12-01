#!/usr/bin/env python3
"""How much the result depends on the exact definition of the rule, and how the
rule compares with adjacent pacing proposals. Runs on single parameter sets.

    python gap_explorer/sensitivity.py > gap_explorer/results/sensitivity.txt
"""
import json, logging, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import server  # noqa: E402  (sets the fine grid and the shared integrator)
from progress_model import Parameters, ProgressModel  # noqa: E402
from progress_model.types import TimeSeriesData  # noqa: E402
from progress_model.time_series import generate_time_series_from_dict  # noqa: E402

logging.disable(logging.CRITICAL)
START = 2026.915
MS = {'AC': 'AC', 'SAR': 'SAR-level-experiment-selection-skill', 'TED-AI': 'TED-AI', 'ASI': 'ASI'}
WORLDS = {'daniel-08-16-26': "Daniel median", 'eli-08-16-26': "Eli median", 'q35-near-ac-coding': "Q3.5 example"}


def cut_compute(data, start, rnd=1.0, training=1.0):
    """Divide R&D compute (experiment + inference) and/or training compute by a factor from `start` on."""
    t = np.asarray(data.time, dtype=float)
    def series(x, factor):
        x = np.asarray(x, dtype=float)
        at = float(np.exp(np.interp(start, t, np.log(x))))
        i = int(np.searchsorted(t, start))
        return np.concatenate([x[:i], [at, at / factor], x[i:] / factor])
    i = int(np.searchsorted(t, start))
    tt = np.concatenate([t[:i], [start, start + 1e-6], t[i:]])
    return TimeSeriesData(tt, series(data.L_HUMAN, 1.0), series(data.inference_H100e, rnd),
                          series(data.experiment_H100e, rnd), series(data.training_H100e, training))


def run(pid, compute=None, **policy):
    P = server.PRESETS[pid]
    data = generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV)
    if compute:
        data = cut_compute(data, START, **compute)
    mp = {k: v for k, v in P.items() if k in server._KNOWN}
    if 'gap' in policy:
        policy['rnd_deployment_lag_years'] = policy.pop('gap') / 365.25
        policy.setdefault('rnd_deployment_lag_start', START)
    mp.update(policy)
    m = ProgressModel(Parameters(**mp), data)
    m.compute_progress_trajectory([2017.0, 2060.0], 0.0)
    ms = m.results['milestones']
    return {k: (ms[v]['time'] if ms.get(v, {}).get('time') is not None else None) for k, v in MS.items()}


def main():
    out = {}
    for pid, world in WORLDS.items():
        base = run(pid)
        ac, sar = base['AC'], base['SAR']
        rows = []
        def add(group, label, ref=base, **kw):
            d = run(pid, **kw)
            rows.append({'group': group, 'label': label,
                         'delay': {k: (None if d[k] is None or ref[k] is None else (d[k] - ref[k]) * 365.25) for k in MS}})
        for g in (14, 90):
            G = f"{g}-day gap"
            add(G, 'as specified (all R&D, from 1 Dec 2026, airtight)', gap=g)
            add(G, 'starts 1 Jul 2027', gap=g, rnd_deployment_lag_start=2027.5)
            add(G, 'starts 1 Jan 2028', gap=g, rnd_deployment_lag_start=2028.0)
            if ac > START: add(G, 'starts when AC is reached', gap=g, rnd_deployment_lag_start=ac)
            add(G, 'starts when SAR is reached', gap=g, rnd_deployment_lag_start=max(sar, 2026.6))
            add(G, 'only coding is held back', gap=g, rnd_deployment_lag_scope='coding')
            add(G, 'only research taste is held back', gap=g, rnd_deployment_lag_scope='taste')
            for leak in (0.05, 0.2, 0.5):
                add(G, f'{int(leak*100)}% of research uses the newest model anyway', gap=g, rnd_deployment_lag_leakage=leak)
            for months in (1, 3, 6):
                ref = run(pid, rnd_deployment_release_interval_years=months / 12, rnd_deployment_lag_start=START)
                add(G, f'models released every {months} mo (vs same cadence, no gap)', ref=ref, gap=g, rnd_deployment_release_interval_years=months / 12)
        add('Ramping gap', '14 days rising to 90 over 2027', rnd_deployment_lag_schedule=[[START, 14], [START + 1.0, 90]])
        add('Ramping gap', '14 days rising to 270 over 2027-28', rnd_deployment_lag_schedule=[[START, 14], [START + 2.0, 270]])
        for months in (1, 3, 6):
            add('Release cadence alone', f'models released every {months} mo, no gap', rnd_deployment_release_interval_years=months / 12, rnd_deployment_lag_start=START)
        add('Adjacent proposals', '270-day gap ("trained at least 9 months ago")', gap=270)
        add('Adjacent proposals', 'R&D compute halved from 1 Dec 2026', compute=dict(rnd=2.0))
        add('Adjacent proposals', 'R&D compute cut 10x from 1 Dec 2026', compute=dict(rnd=10.0))
        add('Adjacent proposals', 'R&D and training compute halved', compute=dict(rnd=2.0, training=2.0))
        add('Adjacent proposals', 'R&D and training compute cut 10x', compute=dict(rnd=10.0, training=10.0))
        add('Adjacent proposals', 'no model above AC level may do R&D', rnd_deployment_progress_cap='AC', rnd_deployment_lag_start=START)
        out[pid] = {'world': world, 'baseline': base, 'rows': rows}
        print(f"\n=== {world}: no-rule AC {base['AC']:.2f}  SAR {base['SAR']:.2f}  TED-AI {base['TED-AI']:.2f}  ASI {base['ASI']:.2f}")
        last = None
        for r in rows:
            if r['group'] != last: print(f"  [{r['group']}]"); last = r['group']
            f = lambda v: '  never' if v is None else f"{v:7.0f}"
            print(f"    {r['label']:58s} AC{f(r['delay']['AC'])}  SAR{f(r['delay']['SAR'])}  TED{f(r['delay']['TED-AI'])}  ASI{f(r['delay']['ASI'])}", flush=True)
    (HERE / 'results' / 'sensitivity.json').write_text(json.dumps(out))


if __name__ == '__main__':
    main()

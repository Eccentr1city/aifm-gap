#!/usr/bin/env python3
"""A hidden cluster of AI researchers with no humans.

At date T every human researcher and engineer is removed and R&D compute is
cut to a fixed total of N H100-equivalents, which never grows again. N is split
between running the AIs (inference), experiments and training in the same
proportions the model's AI company uses (8% / 81% / 11%). How long until ASI?

    .venv/bin/python experiments/small_cluster.py      # writes experiments/small_cluster.json
"""
import json, logging, multiprocessing as mp, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'gap_explorer'))

END = 2200.0
SIZES = [10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]
MS = {'AC': 'AC', 'SAR': 'SAR-level-experiment-selection-skill', 'TED-AI': 'TED-AI', 'ASI': 'ASI'}
WORLDS = {'daniel-08-16-26': "Daniel's median", 'eli-08-16-26': "Eli's median", 'q35-near-ac-coding': 'Fast example'}
NOW = 2026.915


def _setup():
    logging.disable(logging.CRITICAL)
    import warnings; warnings.filterwarnings('ignore')
    import server, progress_model.config as cfg
    cfg.DENSE_OUTPUT_STEP_SIZE = 0.02
    return server


def shrink(data, when, total, shares=None):
    """Replace R&D compute by a fixed total from `when` on. By default the
    inference/experiment/training split stays as it was; `shares` = (inference,
    experiment, training) fractions overrides it."""
    from progress_model.types import TimeSeriesData
    t = np.asarray(data.time, dtype=float)
    at = lambda x: float(np.exp(np.interp(when, t, np.log(np.asarray(x, dtype=float)))))
    cur = {k: at(getattr(data, k)) for k in ('inference_H100e', 'experiment_H100e', 'training_H100e')}
    scale = total / sum(cur.values())
    target = None if shares is None else dict(zip(('inference_H100e', 'experiment_H100e', 'training_H100e'), [total * f for f in shares]))
    i = int(np.searchsorted(t, when))
    tt = np.concatenate([t[:i], [when, when + 1e-6], t[i:]])
    def series(k, shrink_it=True):
        x = np.asarray(getattr(data, k), dtype=float); v = at(x)
        after = (v * scale if target is None else target[k]) if shrink_it else v
        return np.concatenate([x[:i], [v, after], np.full(len(t) - i, after)])
    return TimeSeriesData(tt, series('L_HUMAN', False), series('inference_H100e'), series('experiment_H100e'), series('training_H100e'))


HUMANS = {'none': {}, 'experts10': {'remaining_humans': 10.0, 'remaining_humans_taste_sd': 3.090232306167813},
          'typical10': {'remaining_humans': 10.0}}
VARIANT = 'none'


def run(args):
    pid, when, total = args[:3]
    variant = args[3] if len(args) > 3 else 'none'
    server = _setup()
    from progress_model import Parameters, ProgressModel
    from progress_model.time_series import generate_time_series_from_dict
    P = server.PRESETS[pid]
    data = generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV)
    mp_ = {k: v for k, v in P.items() if k in server._KNOWN}
    if when is not None:
        data = shrink(data, when, total)
        mp_['humans_removed_from'] = when
        mp_.update(HUMANS[variant])
    try:
        m = ProgressModel(Parameters(**mp_), data)
        m.compute_progress_trajectory([2017.0, END], 0.0)
        r = m.results
        out = {k: (r['milestones'][v]['time'] if r['milestones'].get(v, {}).get('time') is not None else None) for k, v in MS.items()}
        if when is None:
            t = np.asarray(r['times'])
            out['_series'] = {'t': t.tolist(), 'sd': r['ai_research_taste_sd'], 'U': r['ai_sw_progress_mult_ref_present_day'],
                              'total': (np.exp(np.interp(t, data.time, np.log(data.inference_H100e))) + np.exp(np.interp(t, data.time, np.log(data.experiment_H100e))) + np.exp(np.interp(t, data.time, np.log(data.training_H100e)))).tolist()}
        return pid, when, total, out
    except Exception as e:
        return pid, when, total, {'error': f"{type(e).__name__}: {e}"[:200]}


def main():
    out = {}
    with mp.get_context('spawn').Pool(max(1, mp.cpu_count() - 2)) as pool:
        bases = dict((r[0], r[3]) for r in pool.map(run, [(pid, None, None) for pid in WORLDS]))
        jobs, cols = [], {}
        for pid in WORLDS:
            b = bases[pid]; ac, sar, ted = b['AC'], b['SAR'], b['TED-AI']
            c = []
            if ac - NOW > 0.15:
                c += [('now', NOW)] + [(f'{int(round(f * 100))}% of the way to AC', NOW + f * (ac - NOW)) for f in (0.33, 0.67, 0.9)]
            c += [('AC', max(ac + 2e-3, NOW))] + [(f'{int(f * 100)}% from AC to SAR', ac + f * (sar - ac)) for f in (0.2, 0.4, 0.6, 0.8)]
            c += [('SAR', sar + 2e-3), ('SAR to TED-AI midpoint', 0.5 * (sar + ted)), ('TED-AI', ted + 2e-3)]
            c = [(l, w) for l, w in c if w >= NOW - 1e-9]
            cols[pid] = c
            jobs += [(pid, w, n, VARIANT) for _, w in c for n in SIZES]
        results = {}
        for k, (pid, when, total, res) in enumerate(pool.imap_unordered(run, jobs, chunksize=2)):
            results[(pid, when, total)] = res
            if (k + 1) % 50 == 0: print(f"{k + 1}/{len(jobs)}", flush=True)
    for pid, name in WORLDS.items():
        b = bases[pid]; s = b.pop('_series'); t = np.array(s['t'])
        out[pid] = {'name': name, 'baseline': b, 'sizes': SIZES, 'columns': [
            {'label': l, 'when': w, 'ai_taste_sd': float(np.interp(w, t, s['sd'])), 'uplift': float(np.interp(w, t, s['U'])), 'compute_before': float(np.interp(w, t, s['total'])),
             'cells': [results[(pid, w, n)] for n in SIZES]} for l, w in cols[pid]]}
    (ROOT / 'experiments' / ('small_cluster.json' if VARIANT == 'none' else f'small_cluster_{VARIANT}.json')).write_text(json.dumps(out))
    for pid, w in out.items():
        print(f"\n=== {w['name']}  (baseline AC {w['baseline']['AC']:.2f}, ASI {w['baseline']['ASI']:.2f}); years from the cut to ASI")
        print(' ' * 10 + ''.join(f"{c['when']:9.2f}" for c in w['columns']))
        for j, n in reversed(list(enumerate(SIZES))):
            cells = []
            for c in w['columns']:
                r = c['cells'][j]
                cells.append('      err' if 'error' in r else ('    never' if r['ASI'] is None else f"{r['ASI'] - c['when']:9.1f}"))
            print(f"{n:>9,.0f} " + ''.join(cells))


if __name__ == '__main__':
    if len(sys.argv) > 1:
        VARIANT = sys.argv[1]
    main()

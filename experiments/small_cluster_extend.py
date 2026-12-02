#!/usr/bin/env python3
"""Second pass for experiments/small_cluster.py: cells that did not reach ASI by
2200 are rerun out to the year 4026 on a coarse grid, to tell 'centuries' from
'millennia'. Nothing about the model is meaningful that far out; this only
shows how the time scales.
"""
import json, logging, multiprocessing as mp, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments'))
import small_cluster as sc  # noqa: E402

FAR = 4026.0


def run_far(args):
    pid, when, total = args
    server = sc._setup()
    import progress_model.config as cfg
    cfg.DENSE_OUTPUT_STEP_SIZE = 0.25
    from progress_model import Parameters, ProgressModel
    from progress_model.time_series import generate_time_series_from_dict
    P = server.PRESETS[pid]
    data = sc.shrink(generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV), when, total)
    mp_ = {k: v for k, v in P.items() if k in server._KNOWN}; mp_['humans_removed_from'] = when
    try:
        m = ProgressModel(Parameters(**mp_), data)
        m.compute_progress_trajectory([2017.0, FAR], 0.0)
        ms = m.results['milestones']
        return pid, when, total, {k: (ms[v]['time'] if ms.get(v, {}).get('time') is not None else None) for k, v in sc.MS.items()}
    except Exception as e:
        return pid, when, total, {'error': f"{type(e).__name__}: {e}"[:200]}


if __name__ == '__main__':
    path = ROOT / 'experiments' / 'small_cluster.json'
    D = json.loads(path.read_text())
    jobs = [(pid, c['when'], n) for pid, w in D.items() for c in w['columns'] for n, cell in zip(w['sizes'], c['cells']) if cell.get('ASI') is None and 'error' not in cell]
    print(len(jobs), 'cells to extend', flush=True)
    with mp.get_context('spawn').Pool(max(1, mp.cpu_count() - 2)) as pool:
        res = {(p, w, n): r for p, w, n, r in pool.imap_unordered(run_far, jobs, chunksize=2)}
    n_ok = 0
    for pid, w in D.items():
        for c in w['columns']:
            for n, cell in zip(w['sizes'], c['cells']):
                r = res.get((pid, c['when'], n))
                if r is not None:
                    cell['far'] = r; n_ok += r.get('ASI') is not None
    path.write_text(json.dumps(D))
    print('reached ASI before', FAR, ':', n_ok, 'of', len(jobs), '; errors:', sum('error' in r for r in res.values()))
    for pid, w in D.items():
        print(f"\n=== {w['name']}: years from the cut to ASI")
        for j, n in reversed(list(enumerate(w['sizes']))):
            row = []
            for c in w['columns']:
                cell = c['cells'][j]; a = cell.get('ASI') or (cell.get('far') or {}).get('ASI')
                row.append('   >2000' if a is None else f"{a - c['when']:8.0f}" if a - c['when'] >= 10 else f"{a - c['when']:8.1f}")
            print(f"{n:>9,.0f} " + ''.join(row))

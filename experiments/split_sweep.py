#!/usr/bin/env python3
"""Does it matter how the hidden cluster divides its compute between running the
AIs (inference), experiments and training? Sweeps the split at a few cluster sizes.

    .venv/bin/python experiments/split_sweep.py
"""
import json, logging, multiprocessing as mp, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments'))
import small_cluster as sc  # noqa: E402

INF = [0.005, 0.02, 0.08, 0.25, 0.5]
TRAIN = [0.01, 0.04, 0.11, 0.3, 0.6]
CASES = [('daniel-08-16-26', 1e5), ('daniel-08-16-26', 1e6), ('q35-near-ac-coding', 1e4), ('q35-near-ac-coding', 1e6)]


def run(args):
    pid, when, total, shares = args
    server = sc._setup()
    from progress_model import Parameters, ProgressModel
    from progress_model.time_series import generate_time_series_from_dict
    P = server.PRESETS[pid]
    data = sc.shrink(generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV), when, total, shares)
    mp_ = {k: v for k, v in P.items() if k in server._KNOWN}; mp_['humans_removed_from'] = when
    m = ProgressModel(Parameters(**mp_), data); m.compute_progress_trajectory([2017.0, sc.END], 0.0)
    a = m.results['milestones']['ASI'].get('time')
    return pid, total, shares, (None if a is None else a - when)


if __name__ == '__main__':
    with mp.get_context('spawn').Pool(max(1, 4)) as pool:
        ac = {pid: pool.apply(sc.run, ((pid, None, None),))[3]['AC'] for pid in {c[0] for c in CASES}}
        jobs = [(pid, max(ac[pid] + 2e-3, sc.NOW), n, (i, 1 - i - tr, tr)) for pid, n in CASES for i in INF for tr in TRAIN if 1 - i - tr > 0.02]
        jobs += [(pid, max(ac[pid] + 2e-3, sc.NOW), n, None) for pid, n in CASES]
        res = pool.map(run, jobs, chunksize=2)
    out = [{'pid': p, 'total': n, 'shares': s, 'years': y} for p, n, s, y in res]
    (ROOT / 'experiments' / 'split_sweep.json').write_text(json.dumps(out))
    for pid, n in CASES:
        rows = {(r['shares'][0], r['shares'][2]): r['years'] for r in out if r['pid'] == pid and r['total'] == n and r['shares']}
        default = next(r['years'] for r in out if r['pid'] == pid and r['total'] == n and r['shares'] is None)
        best = min((v, k) for k, v in rows.items() if v is not None)
        print(f"\n{pid}  {n:,.0f} H100e: default split {default if default is None else round(default, 1)} yr; best {best[0]:.1f} yr at inference {best[1][0]:.1%}, training {best[1][1]:.0%}")
        print('   years to ASI; rows = inference share, columns = training share ' + ' '.join(f"{t:>6.0%}" for t in TRAIN))
        for i in INF:
            print(f"   {i:>6.1%}  " + ' '.join(('     -' if (i, t) not in rows else ' never' if rows[(i, t)] is None else f"{rows[(i, t)]:6.1f}") for t in TRAIN))

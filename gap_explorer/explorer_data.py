#!/usr/bin/env python3
"""Precompute the grid of runs behind the interactive panel in the write-up
(the hosted page is static, so it cannot call the model).

    python gap_explorer/explorer_data.py     # writes gap_explorer/results/explorer.json
"""
import json, logging, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import server  # noqa: E402
from progress_model import Parameters, ProgressModel  # noqa: E402
from progress_model.time_series import generate_time_series_from_dict  # noqa: E402

logging.disable(logging.CRITICAL)
START = 2026.915
GAPS = [7, 14, 30, 60, 90, 180, 270, 365]
MS = {'AC': 'AC', 'SAR': 'SAR-level-experiment-selection-skill', 'TED-AI': 'TED-AI', 'ASI': 'ASI'}
WORLDS = {'daniel-08-16-26': "Daniel's median", 'eli-08-16-26': "Eli's median",
          'brendan-08-16-26': "Brendan's median", 'q35-near-ac-coding': 'Fast example'}
N_POINTS = 130


def run(pid, gap):
    P = server.PRESETS[pid]
    data = generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV)
    mp = {k: v for k, v in P.items() if k in server._KNOWN}
    mp.update(rnd_deployment_lag_years=gap / 365.25, rnd_deployment_lag_start=START)
    m = ProgressModel(Parameters(**mp), data)
    m.compute_progress_trajectory([2017.0, 2060.0], 0.0)
    return m.results


def main():
    out = {'start': START, 'gaps': GAPS, 'worlds': {}}
    sig = lambda x: float(f"{x:.3g}")
    for pid, name in WORLDS.items():
        runs = {0: run(pid, 0)}
        runs.update({g: run(pid, g) for g in GAPS})
        dates = {g: {k: r['milestones'][v]['time'] for k, v in MS.items()} for g, r in runs.items()}
        t_end = max(d['ASI'] for d in dates.values()) + 0.25
        grid = np.linspace(2026.5, t_end, N_POINTS)
        w = {'name': name, 't': [round(float(x), 3) for x in grid], 'runs': {}}
        for g, r in runs.items():
            t = np.asarray(r['times']); lnU = np.log(np.asarray(r['ai_sw_progress_mult_ref_present_day']))
            p = np.asarray(r['progress']); dep = np.asarray(r['deployed_progress'])
            # How much less the model doing research helps than the newest model would:
            # uplift of the deployed model over uplift of the frontier model, same date.
            lnU_dep = np.interp(dep, p, lnU)
            loss = 100.0 * (1.0 - np.exp(lnU_dep - lnU))
            w['runs'][str(g)] = {'dates': {k: round(v, 4) for k, v in dates[g].items()},
                                 'uplift': [sig(float(np.exp(np.interp(x, t, lnU)))) for x in grid],
                                 'loss': [round(float(max(0.0, np.interp(x, t, loss))), 1) for x in grid]}
        out['worlds'][pid] = w
        print(pid, 'done', flush=True)
    path = HERE / 'results' / 'explorer.json'
    path.write_text(json.dumps(out, separators=(',', ':')))
    print('wrote', path, path.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()

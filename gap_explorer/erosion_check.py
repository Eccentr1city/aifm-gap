#!/usr/bin/env python3
"""Direct measurement of how fast an accumulated delay fades.

Apply a 90-day gap from 1 Dec 2026, lift it in mid-2027 (down to a residual
2-day gap, which the solver needs), and track how far behind the trajectory is
afterwards, compared with a run that had the 2-day gap all along.

    python gap_explorer/erosion_check.py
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
START, LIFT, LIFTED = 2026.915, 2027.4, 2027.6


def run(pid, schedule):
    P = server.PRESETS[pid]
    data = generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV)
    mp = {k: v for k, v in P.items() if k in server._KNOWN}
    mp['rnd_deployment_lag_schedule'] = schedule
    m = ProgressModel(Parameters(**mp), data)
    m.compute_progress_trajectory([2017.0, 2040.0], 0.0)
    return np.asarray(m.results['times']), np.asarray(m.results['progress']), m.results['milestones']


out = {}
for pid in ('daniel-08-16-26', 'eli-08-16-26'):
    t0, p0, ms0 = run(pid, [[START, 2]])
    t1, p1, _ = run(pid, [[START, 90], [LIFT, 90], [LIFTED, 2]])
    months = [0, 3, 6, 9, 12, 18, 24]
    delay = [float((LIFTED + mth / 12) - np.interp(np.interp(LIFTED + mth / 12, t1, p1), p0, t0)) * 365.25 for mth in months]
    half = None
    fine = np.arange(0, 36.01, 0.25)
    d = np.array([((LIFTED + x / 12) - np.interp(np.interp(LIFTED + x / 12, t1, p1), p0, t0)) * 365.25 for x in fine])
    below = np.where(d <= d[0] / 2)[0]
    half = float(fine[below[0]]) if below.size else None
    out[pid] = {'months': months, 'delay_days': [round(x, 1) for x in delay], 'half_life_months': half, 'AC': ms0['AC']['time']}
    print(pid, 'AC (no long gap):', round(ms0['AC']['time'], 2), 'delay after lifting, days:', dict(zip(months, [round(x) for x in delay])), 'half-life (months):', half, flush=True)
(HERE / 'results' / 'erosion.json').write_text(json.dumps(out))

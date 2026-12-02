#!/usr/bin/env python3
"""At what capability level can all human researchers and engineers be removed
and the model still reach ASI?

Removes humans (Parameters.humans_removed_from) at a range of dates, with
compute either continuing on its input path or frozen at the removal date.

    .venv/bin/python experiments/no_humans.py
"""
import json, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'gap_explorer'))
import server  # noqa: E402  (website presets; fine grid; shared integrator)
import progress_model.config as cfg  # noqa: E402
from progress_model import Parameters, ProgressModel  # noqa: E402
from progress_model.time_series import generate_time_series_from_dict  # noqa: E402

logging.disable(logging.CRITICAL)
cfg.DENSE_OUTPUT_STEP_SIZE = 0.02
END = 2200.0
MS = {'AC': 'AC', 'SAR': 'SAR-level-experiment-selection-skill', 'TED-AI': 'TED-AI', 'ASI': 'ASI'}
WORLDS = {'daniel-08-16-26': "Daniel's median", 'eli-08-16-26': "Eli's median", 'q35-near-ac-coding': 'Fast example'}


def run(pid, removed=None, freeze=False):
    P = server.PRESETS[pid]
    data = generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV)
    mp = {k: v for k, v in P.items() if k in server._KNOWN}
    mp['humans_removed_from'] = removed
    m = ProgressModel(Parameters(**mp), data)
    if freeze and removed is not None:
        m.freeze_time_series_at_time(removed)      # compute (and labor) held at their values on that date
    m.compute_progress_trajectory([2017.0, END], 0.0)
    r = m.results
    return m, {k: (r['milestones'][v]['time'] if r['milestones'].get(v, {}).get('time') is not None else None) for k, v in MS.items()}


def main():
    out = {}
    f = lambda v: 'never by 2200' if v is None else f"{v:8.2f}"
    for pid, name in WORLDS.items():
        base_m, base = run(pid)
        r = base_m.results; t = np.asarray(r['times']); sd = np.asarray(r['ai_research_taste_sd'])
        taste = np.asarray(r['ai_research_taste']); agg = np.asarray(r['aggregate_research_taste']); U = np.asarray(r['ai_sw_progress_mult_ref_present_day'])
        at = lambda arr, x: float(np.interp(x, t, arr))
        print(f"\n=== {name}: no-rule AC {base['AC']:.2f}  SAR {base['SAR']:.2f}  TED-AI {base['TED-AI']:.2f}  ASI {base['ASI']:.2f}")
        points = [('1 Dec 2026 (today)', 2026.915), ('6 months before AC', base['AC'] - 0.5), ('1 month before AC', base['AC'] - 1 / 12),
                  ('at AC', base['AC'] + 1e-3), ('halfway from AC to SAR', 0.5 * (base['AC'] + base['SAR'])), ('at SAR', base['SAR'] + 1e-3), ('at TED-AI', base['TED-AI'] + 1e-3)]
        rows = []
        for label, when in points:
            if when < 2026.6:
                continue
            _, grow = run(pid, when)
            _, froz = run(pid, when, freeze=True)
            _, froz_h = run_frozen_with_humans(pid, when)
            row = {'label': label, 'when': when, 'ai_taste_sd': at(sd, when), 'taste_ai_only_over_with_humans': at(taste, when) / at(agg, when), 'uplift': at(U, when),
                   'asi_compute_growing': grow['ASI'], 'asi_compute_frozen': froz['ASI'], 'asi_compute_frozen_with_humans': froz_h['ASI'], 'baseline_asi': base['ASI']}
            rows.append(row)
            print(f"  remove humans {label:24s} ({when:7.2f}; AI taste {row['ai_taste_sd']:+5.1f} SD; AI-only taste = {row['taste_ai_only_over_with_humans']:.2f} of the mixed workforce's)"
                  f"  ASI: compute growing {f(grow['ASI'])} | compute frozen {f(froz['ASI'])} | frozen, humans kept {f(froz_h['ASI'])}", flush=True)
        out[pid] = {'name': name, 'baseline': base, 'rows': rows}
    (ROOT / 'experiments' / 'no_humans.json').write_text(json.dumps(out))


def run_frozen_with_humans(pid, when):
    P = server.PRESETS[pid]
    data = generate_time_series_from_dict({k: P[k] for k in server.TS_KEYS}, server.INPUT_CSV)
    m = ProgressModel(Parameters(**{k: v for k, v in P.items() if k in server._KNOWN}), data)
    m.freeze_time_series_at_time(when)
    m.compute_progress_trajectory([2017.0, END], 0.0)
    r = m.results
    return m, {k: (r['milestones'][v]['time'] if r['milestones'].get(v, {}).get('time') is not None else None) for k, v in MS.items()}


if __name__ == '__main__':
    main()

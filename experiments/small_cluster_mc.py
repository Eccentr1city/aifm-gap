#!/usr/bin/env python3
"""Monte Carlo for the hidden-cluster scenario over the authors' parameter
distributions: for each sampled parameter set, cut compute to a fixed small
cluster at AC or at SAR, with no humans or with 10 expert humans, and record
the years until ASI (up to a 50-year horizon).

Reuses the draws of gap_explorer/results/mc_<who>.json: the first N
unconditional draws plus every draw near 1.7x acceleration in Nov 2026.

    PYTHONPATH=. .venv/bin/python experiments/small_cluster_mc.py daniel 400
"""
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'gap_explorer')); sys.path.insert(0, str(ROOT / 'experiments'))
import monte_carlo as mc  # noqa: E402

SIZES = [1e3, 1e4, 1e5, 1e6]
TEAMS = {'none': {}, 'experts10': {'remaining_humans': 10.0, 'remaining_humans_taste_sd': 3.090232306167813}}
HORIZON = 50.0
NOW = 2026.915
MS = mc.MILESTONES


def _one(args):
    sample_id, seed_seq = args
    import small_cluster as sc
    from progress_model import Parameters, ProgressModel, load_time_series_data
    from progress_model.time_series import generate_time_series_from_dict
    out = {'id': sample_id, 'cells': {}}
    try:
        with mc._G['br']._suppress_noise():
            cfg = mc._G['cfg']; cfg.PRECISE_NO_GAP_INTEGRATOR = False; cfg.DENSE_OUTPUT_STEP_SIZE = 0.05
            model_params, ts_params = mc._draw(seed_seq)
            def data0():
                base = load_time_series_data(mc._G['input_data'])
                return generate_time_series_from_dict(ts_params, mc._G['input_data'], base) if ts_params else base
            m = ProgressModel(Parameters(**model_params), data0()); m.compute_progress_trajectory([2017.0, 2100.0], 0.0)
            ms = m.results['milestones']; base = {k: (float(ms[v]['time']) if ms.get(v, {}).get('time') is not None else None) for k, v in MS.items()}
            out['base'] = base
            out['params'] = {k: (float(model_params[k]) if isinstance(model_params.get(k), (int, float)) else model_params.get(k))
                             for k in ('inv_compute_anchor_exp_cap', 'inf_labor_asymptote', 'inf_compute_asymptote', 'rho_coding_labor', 'ai_research_taste_slope',
                                       'ai_research_taste_at_coding_automation_anchor_sd', 'median_to_top_taste_multiplier', 'ac_anchor_mode')}
            for at in ('AC', 'SAR'):
                if base[at] is None:
                    continue
                when = max(base[at] + 2e-3, NOW)
                for n in SIZES:
                    for team, kw in TEAMS.items():
                        try:
                            mm = ProgressModel(Parameters(**{**model_params, 'humans_removed_from': when, **kw}), sc.shrink(data0(), when, n))
                            mm.compute_progress_trajectory([2017.0, when + HORIZON + 0.5], 0.0)
                            a = mm.results['milestones'].get('ASI', {}).get('time')
                            t = mm.results['milestones'].get('TED-AI', {}).get('time')
                            out['cells'][f'{at}|{int(n)}|{team}'] = [None if a is None else round(float(a) - when, 3), None if t is None else round(float(t) - when, 3)]
                        except Exception as e:
                            out['cells'][f'{at}|{int(n)}|{team}'] = 'error'
    except Exception as e:
        out['error'] = f"{type(e).__name__}: {e}"[:160]
    return out


def main():
    who = sys.argv[1]; n_unc = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    D = json.loads((ROOT / 'gap_explorer' / 'results' / f'mc_{who}.json').read_text())
    seeds = np.random.SeedSequence(D['seed']).spawn(len(D['screen']['nov']) + D['screen']['rejected'])
    rows = [r for r in D['rows'] if 'error' not in r]
    unc = [r['id'] for r in rows if r['unconditional']][:n_unc]
    nov = [r['id'] for r in rows if D['nov_bin'][0] <= r['nov'] < D['nov_bin'][1]]
    meta = {r['id']: {'nov': r['nov'], 'may': r['may']} for r in rows}
    ids = sorted(set(unc) | set(nov))
    t0 = time.time(); res = []
    with mp.get_context('spawn').Pool(max(1, mp.cpu_count() - 2), initializer=mc._init, initargs=(D['config'], [2017.0, 2100.0], 0.05)) as pool:
        for r in pool.imap_unordered(_one, [(i, seeds[i]) for i in ids], chunksize=2):
            r.update(meta[r['id']]); r['unconditional'] = r['id'] in set(unc); res.append(r)
            if len(res) % 50 == 0: print(f"{len(res)}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    res.sort(key=lambda r: r['id'])
    (ROOT / 'experiments' / f'small_cluster_mc_{who}.json').write_text(json.dumps({'who': who, 'sizes': SIZES, 'horizon': HORIZON, 'nov_bin': D['nov_bin'], 'may_bin': D['may_bin'], 'rows': res}))
    print('wrote', who, len(res), 'draws', sum('error' in r for r in res), 'errors', f"{time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()

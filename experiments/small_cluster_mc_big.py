#!/usr/bin/env python3
"""Large Monte Carlo for the hidden-cluster scenario, to resolve the fast tail.

For each of N parameter draws: cut compute at AC to a fixed cluster (seven sizes
from 1,000 to 1,000,000 H100e), with no humans or with 10 expert humans, and
record years to TED-AI and ASI up to a 50-year horizon. Sizes are run from the
largest down and stop at the first that misses TED-AI within the horizon, since
a smaller cluster cannot be faster.

    PYTHONPATH=. .venv/bin/python experiments/small_cluster_mc_big.py daniel 10000
"""
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'gap_explorer')); sys.path.insert(0, str(ROOT / 'experiments'))
import monte_carlo as mc  # noqa: E402

SIZES = [1e6, 3e5, 1e5, 3e4, 1e4, 3e3, 1e3]
TEAMS = {'none': {}, 'experts10': {'remaining_humans': 10.0, 'remaining_humans_taste_sd': 3.090232306167813}}
HORIZON = 50.0
NOW = 2026.915
KEEP = ('inv_compute_anchor_exp_cap', 'inf_labor_asymptote', 'inf_compute_asymptote', 'rho_coding_labor', 'ai_research_taste_slope',
        'ai_research_taste_at_coding_automation_anchor_sd', 'median_to_top_taste_multiplier', 'ac_anchor_mode')


def _one(args):
    sample_id, seed_seq = args
    import small_cluster as sc
    from progress_model import Parameters, ProgressModel, load_time_series_data
    from progress_model.time_series import generate_time_series_from_dict
    out = {'id': sample_id}
    try:
        with mc._G['br']._suppress_noise():
            cfg = mc._G['cfg']; cfg.PRECISE_NO_GAP_INTEGRATOR = False; cfg.DENSE_OUTPUT_STEP_SIZE = 0.05
            model_params, ts_params = mc._draw(seed_seq)
            def data0():
                base = load_time_series_data(mc._G['input_data'])
                return generate_time_series_from_dict(ts_params, mc._G['input_data'], base) if ts_params else base
            m = ProgressModel(Parameters(**model_params), data0()); m.compute_progress_trajectory([2017.0, 2100.0], 0.0)
            r = m.results; ms = r['milestones']
            out['base'] = {k: (round(float(ms[v]['time']), 3) if ms.get(v, {}).get('time') is not None else None) for k, v in mc.MILESTONES.items()}
            t = np.asarray(r['times'], float); p = np.asarray(r['progress'], float); rate = np.asarray(r['progress_rates'], float)
            b = (np.interp(2025.5, t, p) - np.interp(2024.0, t, p)) / 1.5
            out['nov'] = round(float(np.interp(mc.NOV_1, t, rate) / b), 4); out['may'] = round(float(np.interp(mc.MAY_1, t, rate) / b), 4)
            out['params'] = {k: (round(float(model_params[k]), 4) if isinstance(model_params.get(k), (int, float)) else model_params.get(k)) for k in KEEP}
            ac = out['base']['AC']
            if ac is not None:
                when = max(ac + 2e-3, NOW); out['when'] = round(when, 3)
                for team, kw in TEAMS.items():
                    ted, asi = [], []
                    for n in SIZES:
                        mm = ProgressModel(Parameters(**{**model_params, 'humans_removed_from': when, **kw}), sc.shrink(data0(), when, n))
                        mm.compute_progress_trajectory([2017.0, when + HORIZON + 0.5], 0.0)
                        a = mm.results['milestones'].get('ASI', {}).get('time'); d = mm.results['milestones'].get('TED-AI', {}).get('time')
                        a = None if a is None or a - when > HORIZON else round(float(a) - when, 3)
                        d = None if d is None or d - when > HORIZON else round(float(d) - when, 3)
                        ted.append(d); asi.append(a)
                        if d is None:
                            break                      # smaller clusters cannot be faster
                    pad = [None] * (len(SIZES) - len(ted))
                    out[team] = {'ted': ted + pad, 'asi': asi + pad}
    except Exception as e:
        out['error'] = f"{type(e).__name__}: {e}"[:160]
    return out


def main():
    who = sys.argv[1]; n = int(sys.argv[2])
    D = json.loads((ROOT / 'gap_explorer' / 'results' / f'mc_{who}.json').read_text())
    n_seeds = len(D['screen']['nov']) + D['screen']['rejected']
    seeds = np.random.SeedSequence(D['seed']).spawn(n_seeds)
    known_fast = [r['id'] for r in D['rows'] if 'error' not in r and D['nov_bin'][0] <= r['nov'] < D['nov_bin'][1]]
    ids = sorted(set(range(min(n, n_seeds))) | set(known_fast))   # the first n draws, plus every screened draw near 1.7x
    out_path = ROOT / 'experiments' / f'small_cluster_mc_big_{who}.json'
    t0 = time.time(); res = []
    with mp.get_context('spawn').Pool(max(1, mp.cpu_count() - 2), initializer=mc._init, initargs=(D['config'], [2017.0, 2100.0], 0.05)) as pool:
        for r in pool.imap_unordered(_one, [(i, seeds[i]) for i in ids], chunksize=4):
            r['first_n'] = r['id'] < n; res.append(r)
            if len(res) % 500 == 0:
                print(f"{len(res)}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
                out_path.write_text(json.dumps({'who': who, 'sizes': SIZES, 'horizon': HORIZON, 'n': n, 'partial': True, 'rows': res}))
    res.sort(key=lambda r: r['id'])
    out_path.write_text(json.dumps({'who': who, 'sizes': SIZES, 'horizon': HORIZON, 'n': n, 'nov_bin': D['nov_bin'], 'may_bin': D['may_bin'], 'rows': res}))
    print('wrote', out_path.name, len(res), 'draws', sum('error' in r for r in res), 'errors', f"{time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()

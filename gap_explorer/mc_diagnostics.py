#!/usr/bin/env python3
"""Per-draw diagnostics for the paired Monte Carlo: reruns each paired draw's
no-gap arm, records uplift at the rule start and at each milestone, and the
reduced model's predicted delay, so the rules of thumb can be tested draw by draw.

    python gap_explorer/mc_diagnostics.py --mc gap_explorer/results/mc_daniel.json
"""
import argparse, json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT)); sys.path.insert(0, str(REPO_ROOT / 'gap_explorer'))
import monte_carlo as mc  # noqa: E402


def _one(args):
    sample_id, seed_seq, gaps, start = args
    import reduced_model as rm
    out = {'id': sample_id}
    try:
        with mc._G['br']._suppress_noise():
            mc._G['cfg'].PRECISE_NO_GAP_INTEGRATOR = True
            mc._G['cfg'].DENSE_OUTPUT_STEP_SIZE = mc._G['grid_step']
            model_params, ts_params = mc._draw(seed_seq)
            model, dates = mc._run(model_params, ts_params, 0, None)
            r = model.results
            t = np.asarray(r['times']); U = np.asarray(r['ai_sw_progress_mult_ref_present_day'])
            ing = rm.ingredients(model)
            out['dates'] = dates
            out['U_start'] = float(np.interp(start, t, U))
            out['U'] = {k: (float(np.exp(np.interp(v, t, np.log(U)))) if v is not None else None) for k, v in dates.items()}
            out['L_gain'] = {k: (float(np.interp(v, t, ing['L']) - np.interp(start, t, ing['L'])) if v is not None else None) for k, v in dates.items()}
            out['reduced'] = {}
            last = max([v for v in dates.values() if v is not None], default=None)
            if last is not None:
                stop = float(np.interp(last, ing['t'], ing['p'])) + 0.5
                for g in gaps:
                    ts, p = rm.simulate(ing, g / 365.25, start, t_stop_progress=stop, dt=0.001)
                    out['reduced'][str(int(g))] = {k: (rm.delay_days(ing, ts, p, v) if v is not None and v > start else None) for k, v in dates.items()}
    except Exception as e:
        out['error'] = f"{type(e).__name__}: {e}"[:160]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mc', required=True); ap.add_argument('--workers', type=int, default=max(1, mp.cpu_count() - 2))
    a = ap.parse_args()
    D = json.loads(Path(a.mc).read_text())
    seeds = np.random.SeedSequence(D['seed']).spawn(len(D['screen']['nov']) + D['screen']['rejected'])
    jobs = [(r['id'], seeds[r['id']], D['gaps_days'], D['gap_start']) for r in D['rows'] if 'error' not in r]
    t0 = time.time(); rows = []
    with mp.get_context('spawn').Pool(a.workers, initializer=mc._init, initargs=(D['config'], D['time_range'], 0.02)) as pool:
        for r in pool.imap_unordered(_one, jobs, chunksize=2):
            rows.append(r)
            if len(rows) % 100 == 0: print(f"{len(rows)}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r['id'])
    out = Path(a.mc).with_name(Path(a.mc).name.replace('mc_', 'diag_'))
    out.write_text(json.dumps({'rows': rows})); print('wrote', out, sum('error' in r for r in rows), 'errors', f"{time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()

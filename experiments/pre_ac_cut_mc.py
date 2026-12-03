#!/usr/bin/env python3
"""Hidden-cluster scenario with the cut made BEFORE the automated coder (AC).

Same setup as small_cluster_mc_big.py, but compute is cut and humans removed
`lead` years before AC would have arrived (never earlier than 1 Dec 2026), so
the project starts with a weaker-than-AC model. Draws whose AC is already
before 1 Dec 2026 are skipped. Records years from the cut to
AC, TED-AI and ASI for each cluster size, with no humans and with ten experts.

By default runs the draws that are in the 1.5x-2x Nov 2026 speedup range and
whose full-lab AC->ASI gap is under a year. Pass a number to run the first N
draws of the forecaster's distribution instead.

    PYTHONPATH=. .venv/bin/python experiments/pre_ac_cut_mc.py daniel
    PYTHONPATH=. .venv/bin/python experiments/pre_ac_cut_mc.py daniel 2000
"""
import json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'gap_explorer')); sys.path.insert(0, str(ROOT / 'experiments'))
import monte_carlo as mc  # noqa: E402
from small_cluster_mc_big import SIZES, TEAMS, HORIZON, NOW  # noqa: E402

LEADS = [0.5, 1.0]
MS = {'ac': 'AC', 'ted': 'TED-AI', 'asi': 'ASI'}


def _one(args):
    sample_id, seed_seq, ac = args
    import small_cluster as sc
    from progress_model import Parameters, ProgressModel, load_time_series_data
    from progress_model.time_series import generate_time_series_from_dict
    out = {'id': sample_id, 'cuts': {}}
    try:
        with mc._G['br']._suppress_noise():
            cfg = mc._G['cfg']; cfg.PRECISE_NO_GAP_INTEGRATOR = False; cfg.DENSE_OUTPUT_STEP_SIZE = 0.05
            model_params, ts_params = mc._draw(seed_seq)
            def data0():
                base = load_time_series_data(mc._G['input_data'])
                return generate_time_series_from_dict(ts_params, mc._G['input_data'], base) if ts_params else base
            for lead in LEADS:
                when = max(ac - lead, NOW)
                same = [c for c in out['cuts'].values() if c['when'] == round(when, 3)]
                if same:                               # clipped to the same date as a shorter lead
                    out['cuts'][str(lead)] = same[0]; continue
                cell = {'when': round(when, 3), 'lead': round(ac - when, 3)}
                for team, kw in TEAMS.items():
                    res = {k: [] for k in MS}
                    for n in SIZES:
                        mm = ProgressModel(Parameters(**{**model_params, 'humans_removed_from': when, **kw}), sc.shrink(data0(), when, n))
                        mm.compute_progress_trajectory([2017.0, when + HORIZON + 0.5], 0.0)
                        for k, name in MS.items():
                            x = mm.results['milestones'].get(name, {}).get('time')
                            res[k].append(None if x is None or x - when > HORIZON else round(max(float(x) - when, 0.0), 3))
                        if res['ac'][-1] is None:
                            break                      # smaller clusters cannot be faster
                    for k in MS:
                        res[k] += [None] * (len(SIZES) - len(res[k]))
                    cell[team] = res
                out['cuts'][str(lead)] = cell
    except Exception as e:
        out['error'] = f"{type(e).__name__}: {e}"[:160]
    return out


def main():
    who = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    D = json.loads((ROOT / 'gap_explorer' / 'results' / f'mc_{who}.json').read_text())
    big = json.loads((ROOT / 'experiments' / f'small_cluster_mc_big_{who}.json').read_text())
    seeds = np.random.SeedSequence(D['seed']).spawn(len(D['screen']['nov']) + D['screen']['rejected'])
    ok = [r for r in big['rows'] if 'error' not in r and r['base'].get('AC') and r['base']['AC'] > NOW + 0.02 and not (r['base'].get('SAR') and r['base']['SAR'] < NOW)]
    if n:
        rows = [r for r in ok if r['id'] < n]; tag = f'first{n}'
    else:
        rows = [r for r in ok if 1.5 <= r['nov'] <= 2.0 and r['base'].get('ASI') and r['base']['ASI'] - r['base']['AC'] <= 1.0]; tag = 'fast'
    out_path = ROOT / 'experiments' / f'pre_ac_cut_{tag}_{who}.json'
    t0 = time.time(); res = []
    with mp.get_context('spawn').Pool(max(1, mp.cpu_count() - 2), initializer=mc._init, initargs=(D['config'], [2017.0, 2100.0], 0.05)) as pool:
        for r in pool.imap_unordered(_one, [(r['id'], seeds[r['id']], r['base']['AC']) for r in rows], chunksize=1):
            res.append(r)
            if len(res) % 100 == 0:
                print(f"{len(res)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
                out_path.write_text(json.dumps({'who': who, 'sizes': SIZES, 'horizon': HORIZON, 'leads': LEADS, 'selection': tag, 'partial': True, 'rows': res}))
    res.sort(key=lambda r: r['id'])
    out_path.write_text(json.dumps({'who': who, 'sizes': SIZES, 'horizon': HORIZON, 'leads': LEADS, 'selection': tag, 'rows': res}))
    print('wrote', out_path.name, len(res), 'draws', sum('error' in r for r in res), 'errors', f"{time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()

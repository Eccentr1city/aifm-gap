#!/usr/bin/env python3
"""Paired Monte Carlo for the R&D deployment gap.

Two phases, both drawing parameter sets with the upstream sampler from one of
the AI Futures sampling configs:

1. SCREEN. Run many draws of the unmodified model and record each draw's
   "pace of progress acceleration" on 1 May 2026 and 1 Nov 2026: d(logE)/dt on
   that date divided by its 2024.0-2025.5 average. This is the quantity the
   authors' Q3.5 2026 update conditions on (METR's ~1.7x estimate); with
   Daniel's median parameters it gives 1.24x at AC, matching the post's ~1.25x.

2. PAIRED. For a random subset of all draws, plus every draw whose Nov 2026
   acceleration is near 1.7x, rerun the draw with no gap and with each gap
   length. Every arm sees the SAME parameters, so the per-draw difference in
   milestone dates is the effect of the gap alone.

    python gap_explorer/monte_carlo.py --config config/sampling_config_q2_daniel.yaml \
        --screen 20000 --unconditional 600 --gaps 14 60 90 --out gap_explorer/results/mc_daniel.json
"""
import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

MILESTONES = {
    'AC': 'AC',
    'SAR': 'SAR-level-experiment-selection-skill',
    'TED-AI': 'TED-AI',
    'ASI': 'ASI',
}
MAY_1, NOV_1 = 2026.329, 2026.836
BASE_WINDOW = (2024.0, 2025.5)
NOV_BIN = (1.6, 1.84)   # "about 1.7x"; the post's next bin up is 1.84-3x
MAY_BIN = (1.1, 1.3)    # "about 1.2x"
_G = {}


def _init(config_path, time_range, grid_step):
    logging.disable(logging.CRITICAL)
    import warnings
    warnings.filterwarnings('ignore')
    import progress_model.config as cfg
    from scripts.pipelines import batch_rollout as br
    cfg.DENSE_OUTPUT_STEP_SIZE = grid_step
    user_cfg = br._load_config(config_path)
    param_dists = dict(user_cfg.get('parameters', {}))
    ts_dists = dict(user_cfg.get('time_series_parameters', {}))
    corr = user_cfg.get('correlation_matrix')
    if corr is not None and corr.get('parameters') and corr.get('correlation_matrix') is not None:
        latent = br._calibrate_gaussian_copula_latent_corr(
            param_dists, corr['parameters'], np.array(corr['correlation_matrix'], dtype=float),
            np.random.default_rng(12345),
            interpretation=str(corr.get('correlation_type', corr.get('interpretation', 'spearman'))),
            calibration_samples=int(corr.get('calibration_samples', 20000)))
        corr['latent_correlation_matrix'] = latent.tolist()
    _G.update(br=br, cfg=cfg, grid_step=grid_step, param_dists=param_dists, ts_dists=ts_dists, corr=corr,
              time_range=time_range, input_data=str(REPO_ROOT / user_cfg.get('input_data', 'inputs/input_data.csv')))


def _draw(seed_seq):
    br, cfg = _G['br'], _G['cfg']
    sampled = br._sample_parameter_dict({**_G['param_dists'], **_G['ts_dists']}, np.random.default_rng(seed_seq), _G['corr'])
    model_params = {k: v for k, v in sampled.items() if k in _G['param_dists']}
    ts_params = {k: v for k, v in sampled.items() if k in _G['ts_dists']}
    model_params.setdefault('horizon_extrapolation_type', cfg.DEFAULT_HORIZON_EXTRAPOLATION_TYPE)
    model_params.setdefault('taste_schedule_type', cfg.DEFAULT_TASTE_SCHEDULE_TYPE)
    return model_params, ts_params


def _run(model_params, ts_params, gap_days, gap_start, time_range=None):
    from progress_model import Parameters, ProgressModel, load_time_series_data
    from progress_model.time_series import generate_time_series_from_dict
    base = load_time_series_data(_G['input_data'])
    data = generate_time_series_from_dict(ts_params, _G['input_data'], base) if ts_params else base
    extra = {'rnd_deployment_lag_years': gap_days / 365.25, 'rnd_deployment_lag_start': gap_start} if gap_days > 0 else {}
    model = ProgressModel(Parameters(**{**model_params, **extra}), data)
    model.compute_progress_trajectory(time_range or _G['time_range'], 0.0)
    ms = model.results['milestones']
    dates = {short: (float(ms[key]['time']) if ms.get(key, {}).get('time') is not None else None)
             for short, key in MILESTONES.items()}
    return model, dates


def _screen_one(args):
    sample_id, seed_seq = args
    out = {'id': sample_id}
    try:
        with _G['br']._suppress_noise():
            _G['cfg'].PRECISE_NO_GAP_INTEGRATOR = False  # the upstream integrator, as published
            _G['cfg'].DENSE_OUTPUT_STEP_SIZE = 0.05
            model_params, ts_params = _draw(seed_seq)
            # Only the 2024-2026 rates are needed here, so stop early to keep the screen cheap.
            model, dates = _run(model_params, ts_params, 0, None, time_range=[_G['time_range'][0], 2030.0])
            t = np.asarray(model.results['times'], dtype=float)
            p = np.asarray(model.results['progress'], dtype=float)
            rate = np.asarray(model.results['progress_rates'], dtype=float)
            base = (np.interp(BASE_WINDOW[1], t, p) - np.interp(BASE_WINDOW[0], t, p)) / (BASE_WINDOW[1] - BASE_WINDOW[0])
            out.update(mode=model_params.get('ac_anchor_mode'),
                       may=float(np.interp(MAY_1, t, rate) / base), nov=float(np.interp(NOV_1, t, rate) / base))
    except Exception as e:  # rejected draw (e.g. unsolvable uplift schedule), as upstream
        out['error'] = f"{type(e).__name__}: {e}"[:160]
    return out


def _paired_one(args):
    sample_id, seed_seq, gaps_days, gap_start = args
    out = {'id': sample_id, 'arms': {}}
    try:
        with _G['br']._suppress_noise():
            _G['cfg'].PRECISE_NO_GAP_INTEGRATOR = True  # every arm through the same stepper
            _G['cfg'].DENSE_OUTPUT_STEP_SIZE = _G['grid_step']
            model_params, ts_params = _draw(seed_seq)
            for gap in [0] + list(gaps_days):
                out['arms'][str(int(gap))] = _run(model_params, ts_params, gap, gap_start)[1]
    except Exception as e:
        out['error'] = f"{type(e).__name__}: {e}"[:160]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--screen', type=int, default=20000, help='draws of the unmodified model to screen')
    ap.add_argument('--unconditional', type=int, default=600, help='random draws to run paired, regardless of acceleration')
    ap.add_argument('--gaps', type=float, nargs='+', default=[14, 60, 90], help='gap lengths in days')
    ap.add_argument('--gap-start', type=float, default=2026.915, help='date the rule takes effect (default 1 Dec 2026)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--time-range', type=float, nargs=2, default=[2017.0, 2100.0])
    ap.add_argument('--grid-step', type=float, default=0.02)
    ap.add_argument('--workers', type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    seeds = np.random.SeedSequence(a.seed).spawn(a.screen)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers, initializer=_init,
                                      initargs=(a.config, a.time_range, a.grid_step)) as pool:
        screen = []
        for r in pool.imap_unordered(_screen_one, list(enumerate(seeds)), chunksize=16):
            screen.append(r)
            if len(screen) % 2000 == 0:
                print(f"screen {len(screen)}/{a.screen}  {time.time() - t0:.0f}s", flush=True)
        screen.sort(key=lambda r: r['id'])
        ok = [r for r in screen if 'error' not in r]
        in_nov = [r['id'] for r in ok if NOV_BIN[0] <= r['nov'] < NOV_BIN[1]]
        chosen = sorted(set([r['id'] for r in ok][:a.unconditional]) | set(in_nov))
        print(f"screened {len(ok)} valid draws; {len(in_nov)} near 1.7x in Nov 2026; running {len(chosen)} paired", flush=True)
        jobs = [(i, seeds[i], a.gaps, a.gap_start) for i in chosen]
        paired = []
        for r in pool.imap_unordered(_paired_one, jobs, chunksize=2):
            paired.append(r)
            if len(paired) % 100 == 0:
                print(f"paired {len(paired)}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    paired.sort(key=lambda r: r['id'])
    by_id = {r['id']: r for r in ok}
    unconditional_ids = set([r['id'] for r in ok][:a.unconditional])
    for r in paired:
        r.update(may=by_id[r['id']]['may'], nov=by_id[r['id']]['nov'], mode=by_id[r['id']]['mode'],
                 unconditional=r['id'] in unconditional_ids)
    Path(a.out).write_text(json.dumps({
        'config': a.config, 'gaps_days': a.gaps, 'gap_start': a.gap_start, 'time_range': a.time_range, 'seed': a.seed,
        'nov_bin': NOV_BIN, 'may_bin': MAY_BIN,
        'screen': {'n': len(ok), 'rejected': len(screen) - len(ok),
                   'nov': [round(r['nov'], 4) for r in ok], 'may': [round(r['may'], 4) for r in ok]},
        'rows': paired}))
    print(f"wrote {a.out}  {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()

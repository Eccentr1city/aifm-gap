#!/usr/bin/env python3
"""Local explorer for the R&D deployment gap.

Runs the AI Futures Model twice for the same parameters, once as published and
once with a mandatory gap between a model finishing training and its first use
for AI R&D, and serves a page that compares the two.

    python gap_explorer/server.py          # http://127.0.0.1:5340

Binds to loopback only.
"""
import hashlib
import json
import logging
import os
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))

import progress_model.config as cfg  # noqa: E402
from progress_model import Parameters, ProgressModel  # noqa: E402
from progress_model.time_series import generate_time_series_from_dict  # noqa: E402

logging.disable(logging.CRITICAL)

# A finer output grid than the website's 0.1 yr, and one integrator for both
# arms, so that differences of a few days are model effects and not numerics.
cfg.DENSE_OUTPUT_STEP_SIZE = 0.01
cfg.PRECISE_NO_GAP_INTEGRATOR = True

TIME_RANGE = [2017.0, 2060.0]
INPUT_CSV = str(REPO_ROOT / 'inputs' / 'input_data.csv')
TS_KEYS = ['constant_training_system_performance_growth_rate', 'slowdown_year',
           'post_slowdown_training_system_performance_growth_rate']
PRESET_IDS = OrderedDict([
    ('daniel-08-16-26', "Daniel's median parameters (the website default)"),
    ('eli-08-16-26', "Eli's median parameters"),
    ('brendan-08-16-26', "Brendan's median parameters"),
])
MILESTONES = OrderedDict([
    ('AC', ('AC', 'Automated Coder')),
    ('SAR', ('SAR-level-experiment-selection-skill', 'Superhuman AI Researcher')),
    ('SIAR', ('SIAR-level-experiment-selection-skill', 'Superintelligent AI Researcher')),
    ('TED-AI', ('TED-AI', 'Top-Expert-Dominating AI')),
    ('ASI', ('ASI', 'Artificial Superintelligence')),
])
SERIES = {
    'uplift': 'ai_sw_progress_mult_ref_present_day',
    'software_rate': 'software_progress_rates',
    'progress': 'progress',
    'deployed_progress': 'deployed_progress',
    'taste_sd': 'ai_research_taste_sd',
    'automation': 'automation_fraction',
}


def _parse_ts_presets():
    """Read the frozen presets out of constants/parameters.ts (plain object literals)."""
    text = (REPO_ROOT / 'constants' / 'parameters.ts').read_text()
    presets = {}
    for preset_id in PRESET_IDS:
        m = re.search(r"'%s': \{(.*?)\n  \} as ParametersType" % re.escape(preset_id), text, re.S)
        if not m:
            continue
        params = {}
        for line in m.group(1).splitlines():
            line = line.split('//')[0].strip().rstrip(',')
            if ':' not in line:
                continue
            key, raw = [x.strip() for x in line.split(':', 1)]
            if raw in ('null', 'undefined'):
                value = None
            elif raw in ('true', 'false'):
                value = raw == 'true'
            elif raw[:1] in "'\"":
                value = raw[1:-1]
            else:
                value = float(raw)
            params[key] = value
        # Same conversions the website applies before calling the API
        # (utils/monteCarlo.ts: convertParametersToAPIFormat).
        if isinstance(params.get('ac_time_horizon_minutes'), float):
            params['ac_time_horizon_minutes'] = 10 ** params['ac_time_horizon_minutes']
        if params.get('serial_uplift_at_reference_date') is not None:
            params.pop('swe_multiplier_at_present_day', None)
        if 'benchmarks_and_gaps_mode' in params:
            params['include_gap'] = 'gap' if params.pop('benchmarks_and_gaps_mode') in (True, 'gap') else 'no gap'
        if 'coding_labor_exponent' in params:
            params['parallel_penalty'] = params.pop('coding_labor_exponent')
        presets[preset_id] = params
    return presets


PRESETS = _parse_ts_presets()

# The live website's presets have moved slightly since the public release
# (read from aifuturesmodel.com's bundle on 30 Nov 2026). Only Eli's differ.
LIVE_SITE_OVERRIDES = {
    'eli-08-16-26': {'ai_research_taste_slope': 2.3, 'median_to_top_taste_multiplier': 4.0},
}
for _id, _over in LIVE_SITE_OVERRIDES.items():
    if _id in PRESETS:
        PRESETS[_id].update(_over)

# Example trajectories from the authors' Q3.5 2026 update (10 Nov 2026), which
# re-tunes the August presets to METR's estimate that AI is already speeding
# up progress about 1.7x. Overrides are copied from the post's share links.
Q35 = OrderedDict([
    ('q35-near-ac-coding', ("Q3.5 update: more uplift from near-AC coding (Eli base)", 'eli-08-16-26', {
        'rho_coding_labor': -0.5, 'serial_uplift_at_reference_date': 7.052322627593112,
        'excess_uplift_doubling_time': 3.0130366136756046, 'inf_labor_asymptote': 60.0,
        'inv_compute_anchor_exp_cap': 1.5})),
    ('q35-ac-nov-2026', ("Q3.5 update: AC in late Nov 2026, uplift re-tuned only (Eli base)", 'eli-08-16-26', {
        'serial_uplift_at_reference_date': 7.052322627593112, 'excess_uplift_doubling_time': 3.3292040010918584})),
    ('q35-daniel-retuned', ("Q3.5 update: Daniel base with uplift and taste slope re-tuned", 'daniel-08-16-26', {
        'ai_research_taste_slope': 3.8370724549227884, 'serial_uplift_at_reference_date': 3.5281979680856033,
        'excess_uplift_doubling_time': 2.63548208408095})),
])
for _id, (_label, _base, _over) in Q35.items():
    if _base in PRESETS:
        # The website's Q3.5 edition also measures the taste slope in SDs per
        # 2025-year (taste_slope_reference_date); see progress_model/parameters.py.
        PRESETS[_id] = {**PRESETS[_base], **_over, 'taste_slope_reference_date': 2025.5}
        PRESET_IDS[_id] = _label
_KNOWN = {f for f in Parameters.__dataclass_fields__ if Parameters.__dataclass_fields__[f].init}
_cache = OrderedDict()
_lock = threading.Lock()  # the model mutates module-level caches; run one at a time


def run_model(params: dict, gap_days: float, gap_start):
    key = hashlib.sha1(json.dumps([params, gap_days, gap_start], sort_keys=True, default=str).encode()).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    with _lock:
        data = generate_time_series_from_dict({k: params[k] for k in TS_KEYS}, INPUT_CSV)
        model_params = {k: v for k, v in params.items() if k in _KNOWN}
        model_params['rnd_deployment_lag_years'] = float(gap_days) / 365.25
        model_params['rnd_deployment_lag_start'] = gap_start
        model = ProgressModel(Parameters(**model_params), data)
        model.compute_progress_trajectory(TIME_RANGE, 0.0)
    r = model.results
    times = np.asarray(r['times'], dtype=float)
    keep = times >= 2024.0
    ms = r['milestones']
    out = {
        'times': np.round(times[keep], 4).tolist(),
        'series': {name: [None if not np.isfinite(v) else float(v) for v in np.asarray(r[k], dtype=float)[keep]]
                   for name, k in SERIES.items()},
        'milestones': {short: (float(ms[key]['time']) if ms.get(key, {}).get('time') is not None else None)
                       for short, (key, _) in MILESTONES.items()},
        'present_day': float(model.params.present_day),
        'gap_start': float(r['rnd_deployment_lag_start']),
    }
    _cache[key] = out
    while len(_cache) > 64:
        _cache.popitem(last=False)
    return out


app = Flask(__name__, static_folder=None)


@app.errorhandler(ValueError)
def _bad_request(e):
    return jsonify({'error': str(e)}), 400


@app.get('/')
def index():
    return send_from_directory(HERE, 'index.html')


@app.get('/writeup')
def writeup():
    return send_from_directory(HERE, 'writeup.html')


@app.get('/api/presets')
def presets():
    return jsonify({
        'presets': [{'id': i, 'label': PRESET_IDS[i], 'params': PRESETS[i]} for i in PRESET_IDS if i in PRESETS],
        'milestones': [{'id': k, 'name': v[1]} for k, v in MILESTONES.items()],
        'time_range': TIME_RANGE,
    })


def _request_params(body):
    preset = PRESETS.get(body.get('preset'))
    if preset is None:
        raise ValueError(f"unknown preset {body.get('preset')!r}")
    params = dict(preset)
    for k, v in (body.get('overrides') or {}).items():
        if k in preset and isinstance(v, (int, float)):
            params[k] = float(v)
    return params


@app.post('/api/compare')
def compare():
    body = request.get_json(force=True)
    params = _request_params(body)
    gap_days = max(0.0, float(body.get('gap_days', 14)))
    if 0 < gap_days < 2:
        raise ValueError('gaps shorter than 2 days are too slow to integrate here; use 0 or >= 2')
    gap_start = body.get('gap_start')
    gap_start = None if gap_start is None else float(gap_start)
    return jsonify({
        'baseline': run_model(params, 0.0, None),
        'gap': run_model(params, gap_days, gap_start),
        'gap_days': gap_days,
    })


@app.post('/api/sweep')
def sweep():
    """Milestone delay as a function of gap length, for the current parameters."""
    body = request.get_json(force=True)
    params = _request_params(body)
    gap_start = body.get('gap_start')
    gap_start = None if gap_start is None else float(gap_start)
    base = run_model(params, 0.0, None)['milestones']
    rows = []
    for days in [7, 14, 30, 60, 90, 180, 270, 365]:
        ms = run_model(params, days, gap_start)['milestones']
        rows.append({'gap_days': days, 'delay_days': {
            k: (None if ms[k] is None or base[k] is None else (ms[k] - base[k]) * 365.25) for k in ms}})
    return jsonify({'rows': rows})


@app.get('/api/monte-carlo')
def monte_carlo():
    out = {}
    for who in ('daniel', 'eli', 'brendan'):
        path = HERE / 'results' / f'mc_{who}.json'
        if path.exists():
            out[who] = json.loads(path.read_text())
    return jsonify(out)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5340)), debug=False, threaded=True)

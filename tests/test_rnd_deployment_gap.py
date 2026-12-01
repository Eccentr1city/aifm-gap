"""Tests for the R&D deployment gap (Parameters.rnd_deployment_lag_years)."""
import numpy as np
import pytest

import progress_model.config as cfg
from progress_model import Parameters, ProgressModel, load_time_series_data

TIME_RANGE = [2017.0, 2035.0]
START = 2026.915


def _run(lag_days=0.0, start=START, **kw):
    data = load_time_series_data("inputs/input_data.csv")
    model = ProgressModel(Parameters(rnd_deployment_lag_years=lag_days / 365.25,
                                     rnd_deployment_lag_start=start, **kw), data)
    model.compute_progress_trajectory(TIME_RANGE, 0.0)
    return model.results


@pytest.fixture(autouse=True)
def _fine_grid(monkeypatch):
    monkeypatch.setattr(cfg, 'DENSE_OUTPUT_STEP_SIZE', 0.01)
    monkeypatch.setattr(cfg, 'PRECISE_NO_GAP_INTEGRATOR', True)


@pytest.fixture(scope='module')
def runs():
    return {}


def _cached(runs, days):
    if days not in runs:
        old = cfg.DENSE_OUTPUT_STEP_SIZE, cfg.PRECISE_NO_GAP_INTEGRATOR
        cfg.DENSE_OUTPUT_STEP_SIZE, cfg.PRECISE_NO_GAP_INTEGRATOR = 0.01, True
        try:
            runs[days] = _run(days)
        finally:
            cfg.DENSE_OUTPUT_STEP_SIZE, cfg.PRECISE_NO_GAP_INTEGRATOR = old
    return runs[days]


def test_zero_gap_is_the_original_model(monkeypatch):
    """lag = 0 takes the upstream code path and reproduces it exactly."""
    monkeypatch.setattr(cfg, 'PRECISE_NO_GAP_INTEGRATOR', False)
    data = load_time_series_data("inputs/input_data.csv")
    plain = ProgressModel(Parameters(), data)
    plain.compute_progress_trajectory(TIME_RANGE, 0.0)
    zero = _run(0.0)
    assert np.array_equal(plain.results['progress'], zero['progress'])
    assert np.array_equal(plain.results['research_stock'], zero['research_stock'])
    assert np.array_equal(zero['progress'], zero['deployed_progress'])


def test_history_before_the_rule_is_untouched(runs):
    base, gap = _cached(runs, 0), _cached(runs, 60)
    t = np.asarray(base['times'])
    before = t <= START
    np.testing.assert_allclose(np.asarray(gap['progress'])[before], np.asarray(base['progress'])[before], atol=2e-5)
    np.testing.assert_allclose(np.asarray(gap['research_stock'])[before], np.asarray(base['research_stock'])[before], rtol=2e-5)


def test_deployed_model_is_the_frontier_one_gap_ago(runs):
    gap = _cached(runs, 60)
    t, p, d = (np.asarray(gap[k]) for k in ('times', 'progress', 'deployed_progress'))
    lag = 60 / 365.25
    np.testing.assert_allclose(d[t <= START], p[t <= START])
    frozen = (t > START) & (t <= START + lag)
    np.testing.assert_allclose(d[frozen], np.interp(START, t, p), atol=1e-3)
    later = t > START + lag + 0.02
    np.testing.assert_allclose(d[later], np.interp(t[later] - lag, t, p), atol=2e-3)
    assert np.all(d <= p + 1e-9)


def test_longer_gaps_delay_milestones_more(runs):
    dates = {days: _cached(runs, days)['milestones'] for days in (0, 14, 60, 180)}
    for name in ('AC', 'SAR-level-experiment-selection-skill', 'TED-AI', 'ASI'):
        seq = [dates[days][name]['time'] for days in (0, 14, 60, 180)]
        assert all(b > a for a, b in zip(seq, seq[1:])), (name, seq)


def test_delay_vanishes_as_the_gap_shrinks(runs):
    """The delayed system converges to the original as lag -> 0 (roughly linearly)."""
    base, small, big = _cached(runs, 0), _cached(runs, 3), _cached(runs, 30)
    d_small = small['milestones']['ASI']['time'] - base['milestones']['ASI']['time']
    d_big = big['milestones']['ASI']['time'] - base['milestones']['ASI']['time']
    assert 0 < d_small < 0.2 * d_big


def test_rule_cannot_start_before_present_day():
    with pytest.raises(ValueError):
        Parameters(rnd_deployment_lag_years=0.1, rnd_deployment_lag_start=2025.0)
    with pytest.raises(ValueError):
        Parameters(rnd_deployment_lag_years=-1.0)

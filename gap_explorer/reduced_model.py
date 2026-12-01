#!/usr/bin/env python3
"""A reduced model of what an R&D deployment gap does, built from a no-gap run.

It needs four things from the baseline trajectory and nothing else:

  L(p)   log of the research-effort multiplier AI provides at capability p
         ("uplift"), measured at the resources of the time
  a(t)   growth rate of research effort from exogenous inputs (experiment
         compute, people), e-folds/yr
  TC(t)  log10 training compute, which arrives on the calendar regardless
  EC(t)  log10 of the rate at which effective compute is being added

The gap world's research stock is assumed to follow the baseline's path at a
shifted time theta(t) <= t. Then

  theta' = exp( a*(t - theta) + L(p(t - gap)) - L(p_base(theta)) )
  EC(t)  = EC_base(theta) + TC(t) - TC(theta)
  p'     = 10^(EC - p) / ln 10

Line 1: research runs at the speed of the baseline at theta, times the uplift
lost by using a gap-old model, times the head start from exogenous inputs
having kept growing. Line 2: software efficiency is the baseline's at theta,
training compute is today's. Line 3: capability is CUMULATIVE effective
compute, so it responds to a research shortfall only gradually.

Each ingredient can be switched off to see how much of the delay it explains.
"""
import numpy as np

from progress_model.progress_rate import progress_rate_at_time

LN10 = np.log(10.0)


def ingredients(model, stride=1):
    """Measure L, a, TC, EC on a finished no-gap ProgressModel run."""
    r = model.results
    t = np.asarray(r['times'], dtype=float)[::stride]
    p = np.asarray(r['progress'], dtype=float)[::stride]
    rs = np.asarray(r['research_stock'], dtype=float)[::stride]
    h = 0.02
    re0 = np.array([progress_rate_at_time(ti, [pi, si], model.data, model.params, RS_0=1.0)[1] for ti, pi, si in zip(t, p, rs)])
    re1 = np.array([progress_rate_at_time(ti + h, [pi, si], model.data, model.params, RS_0=1.0)[1] for ti, pi, si in zip(t, p, rs)])
    a = np.log(re1 / re0) / h                       # exogenous growth of research effort
    u = np.gradient(np.log(re0), t) - a             # capability-driven growth of research effort
    L = np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(t))])
    tc = np.asarray(r['training_system_performance'], dtype=float)[::stride]
    ec = p + np.log10(np.maximum(np.gradient(p, t), 1e-12) * LN10)
    return dict(t=t, p=p, a=a, u=u, L=L, tc=tc, ec=ec)


def simulate(ing, gap_years, start, t_stop_progress=None, dt=0.001, t_end=None,
             exogenous_inputs=True, calendar_compute=True, cumulative_capability=True):
    """Integrate the reduced model from `start`. Returns (times, capability p)."""
    t, a, L, p_b, tc, ec = (ing[k] for k in ('t', 'a', 'L', 'p', 'tc', 'ec'))
    t_end = (t[-1] - 0.5) if t_end is None else t_end
    n = int((t_end - start) / dt)
    ts = start + dt * np.arange(n)
    th = np.empty(n); p = np.empty(n)
    th[0] = start; p[0] = np.interp(start, t, p_b)
    lag = max(1, int(round(gap_years / dt)))
    last = n
    for i in range(1, n):
        j = i - 1 - lag
        p_dep = p[j] if j >= 0 else p[0]            # nothing newer than the start-date model has cleared yet
        thp = th[i - 1]
        gain = np.interp(p_dep, p_b, L) - np.interp(thp, t, L)
        if exogenous_inputs:
            gain += np.interp(thp, t, a) * (ts[i - 1] - thp)
        th[i] = thp + dt * np.exp(gain)
        extra_tc = (np.interp(ts[i], t, tc) - np.interp(th[i], t, tc)) if calendar_compute else 0.0
        if cumulative_capability:
            rate = 10.0 ** (np.interp(th[i], t, ec) + extra_tc - p[i - 1]) / LN10
            p[i] = p[i - 1] + dt * rate if rate * dt < 0.5 else np.interp(th[i], t, ec) + extra_tc - np.log10(max(rate, 1e-12) * LN10)
        else:
            p[i] = np.interp(th[i], t, p_b) + extra_tc
        if th[i] > t[-1] - 0.2 or (t_stop_progress is not None and p[i] > t_stop_progress):
            last = i + 1
            break
    return ts[:last], p[:last]


def delay_days(ing, ts, p, baseline_time):
    """Delay (days) in reaching the capability the baseline has at `baseline_time`."""
    target = np.interp(baseline_time, ing['t'], ing['p'])
    if p[-1] < target:
        return None
    return float((np.interp(target, p, ts) - baseline_time) * 365.25)

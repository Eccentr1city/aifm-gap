# R&D deployment gap: a modification of the AI Futures Model

This fork of [aifm-public](https://github.com/AI-Futures-Project/aifm-public)
adds one policy lever to the model: a mandatory waiting period between the
moment a model finishes training and the first moment it may be used for AI
R&D. Everything is on the branch `rnd-deployment-gap`.

## Run the explorer

```bash
.venv/bin/python gap_explorer/server.py
```

Then open http://127.0.0.1:5340. It runs the model twice per setting (no gap,
gap) and compares them. The server binds to loopback only.

To redo the Monte Carlo tables:

```bash
PYTHONPATH=. .venv/bin/python gap_explorer/monte_carlo.py --config config/sampling_config_q2_daniel.yaml --out gap_explorer/results/mc_daniel.json
```

## What the original model does

The model integrates two quantities over time:

- `logE`, log10 of cumulative effective compute. Every AI capability in the
  model (how much coding is automated, how good the AI's research taste is) is
  a function of `logE`.
- `RS`, the stock of accumulated software research.

```text
d(logE)/dt = 10^(TC(t) + SE(RS) - logE) / ln 10
d(RS)/dt   = RE(t, logE, RS)
```

The feedback loop is the second line: research effort `RE` depends on the
capability `logE` of the AI doing the research, and research raises software
efficiency `SE`, which raises `logE`. In the original, the AI doing the
research at time `t` is the frontier model at time `t`, with no delay.

## The change

Research effort now reads the capability of the newest model that has cleared
the waiting period, `D(t)`, instead of the frontier:

```text
d(logE)/dt = 10^(TC(t) + SE(RS) - logE) / ln 10        (unchanged)
d(RS)/dt   = RE(t, D(t), RS)

D(t) = logE(t)             before the rule starts at T0
     = logE(T0)            for T0 < t <= T0 + gap   (nothing new has cleared yet)
     = logE(t - gap)       afterwards
```

Two parameters: `rnd_deployment_lag_years` (the gap; 0 reproduces the original
bit for bit) and `rnd_deployment_lag_start` (`T0`; defaults to the model's
present day and may not be earlier).

Why these choices:

- **Only the use of a model for R&D is delayed.** Training keeps going and
  keeps absorbing every software improvement found so far, so the first
  equation is untouched. This matches the proposals this is modelled on, which
  block internal use of a checkpoint but not continued training.
- **A delay in time, not in capability.** The policy is stated in days, so the
  delay is in days. How much capability that costs is an output: it is small
  when progress is slow and large during a fast takeoff.
- **Continuous, not per release.** The model has no discrete releases; `logE`
  rises continuously. Delaying every instant's model by the gap is the direct
  analogue of delaying every checkpoint by the gap.
- **Everything the AI contributes to research is delayed together**: the
  coding automation fraction, coding automation efficiency, and research
  taste. These are the only three places the model lets AI capability enter
  research effort.
- **The rule has a start date.** Everything before the model's present day is
  calibrated to observed history (uplift, time horizons, revenue, ECI). A rule
  that had always existed would contradict that calibration, so the rule starts
  at `T0` and history is left alone. Whatever internal-deployment lag labs
  already have is baked into that calibration; the gap is extra delay on top.
- **Milestone dates keep their original meaning**: the date a model with that
  capability has been trained. Under the rule it first does R&D one gap later.
  Realized quantities (research effort, software progress rate, automation in
  use) are reported for the deployed model, because it is the one working.

## Where the code changed

| File | Change |
|---|---|
| `progress_model/parameters.py` | The two gap parameters and their validation. Also `taste_slope_reference_date` (see below). |
| `progress_model/progress_rate.py` | `progress_rate_at_time` takes `deployed_progress`; automation, coding labor and taste read it. `d(logE)/dt` still uses the frontier. |
| `progress_model/integration.py` | `integrate_progress_with_deployment_lag`: a delay-differential-equation solver (method of steps). |
| `progress_model/_impl.py` | Routes the main integration through the new solver when the gap is non-zero; passes the deployed series to the metrics. |
| `progress_model/metrics_computation.py` | Splits metrics into realized (deployed model) and capability (frontier model). Adds `deployed_progress` and friends. |
| `progress_model/config.py` | `PRECISE_NO_GAP_INTEGRATOR` flag for like-for-like comparisons. |
| `tests/test_rnd_deployment_gap.py` | Tests for the above. |
| `gap_explorer/` | The explorer, the Monte Carlo script and its results. |

### The solver

A gap turns the ODE into a delay differential equation: the right-hand side at
`t` needs the solution at `t - gap`. The solver steps forward with step size at
most one gap and keeps each accepted step's interpolant, so the delayed value
always comes from an already-accepted step. It restarts at `T0` and `T0 + gap`,
where `D` has a kink. Its tolerances (rtol 1e-7) are tighter than upstream's
(1e-3) because the effects being measured are days to weeks.

For comparisons, the no-gap arm is run through the same solver
(`PRECISE_NO_GAP_INTEGRATOR`) on a 0.01-year output grid instead of the
website's 0.1, so differences are not numerical artefacts. With that flag off
and the gap at zero, the upstream code path runs unchanged.

## Parameters used

- The three `08-16-26` presets (Daniel, Eli, Brendan), which are the newest on
  the website. The live site's Eli preset has moved slightly since the public
  release (taste slope 2.3, top-to-median multiplier 4.0); the explorer uses the
  live values.
- Three example trajectories from the authors' Q3.5 2026 update (10 Nov 2026),
  taken from that post's share links. The live site runs these in a "Q3.5
  edition" whose backend is newer than the public repo. The one piece needed to
  reproduce them, `taste_slope_reference_date`, is reimplemented here and
  checked against the live API (dates agree to within a day).
  The post's fourth example, which changes how fast ideas get harder to find
  (`software_returns_shift_*`), needs backend code that is not public and is
  not included.
- Monte Carlo over Daniel's and Eli's published parameter distributions
  (`config/sampling_config_q2_*.yaml`), unconditioned and conditioned on METR's
  ~1.7x acceleration estimate the way the Q3.5 update does.

## Limits

- The gap is a clean, perfectly enforced delay. No exemptions for safety work,
  no gaming, no regulator extending the wait.
- One company. The model has no competitors, so it cannot say anything about a
  rule that binds some labs and not others.
- Gaps shorter than about two days are slow to integrate and the explorer
  refuses them.
- The Q3.5 conditioning uses bins of 1.6-1.84x (Nov) and 1.1-1.3x (May); the
  post does not state its exact bin edges.

## Analysis and write-up

- `writeup.html` and the standalone `docs/index.html` (built by `build_writeup.py` from `writeup_template.html` and
  `results/report_data.json`) is the short write-up. The explorer serves it at
  http://127.0.0.1:5340/writeup.
- `reduced_model.py`: a three-line model, driven only by a no-gap run, that
  reproduces the full model's delay to within 30% on 84-100% of sampled
  parameter sets. It is the explanation of where the delay comes from.
- `mc_diagnostics.py`: per-draw test of the rule of thumb and the reduced model.
- `sensitivity.py`: variants of the rule and adjacent proposals.
- `report_data.py`: gathers every number the write-up uses.

Variants of the rule are model parameters too: `rnd_deployment_lag_scope`
(`all`/`coding`/`taste`), `rnd_deployment_lag_schedule` (a gap that changes
over time), `rnd_deployment_release_interval_years` (discrete releases),
`rnd_deployment_lag_leakage` (share of research that ignores the rule) and
`rnd_deployment_progress_cap` (a ceiling on which models may do R&D).

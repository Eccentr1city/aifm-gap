# Guide to this repository

This is a fork of [AI-Futures-Project/aifm-public](https://github.com/AI-Futures-Project/aifm-public),
the code behind aifuturesmodel.com. The fork adds one policy lever to the model
and an analysis of it: **a mandatory waiting period between a model finishing
training and its first use for AI R&D** (an "R&D deployment gap").

Start here:

- The write-up of the results: `docs/index.html` (published at
  https://eccentr1city.github.io/aifm-gap/). Its source is
  `gap_explorer/writeup_template.html`.
- What was changed and why: `gap_explorer/README.md`.
- How the original model works: `progress_model/README.md` (upstream's guide).

## Where things are

| Path | What it is |
|---|---|
| `progress_model/` | The model. Upstream code plus the gap. |
| `progress_model/parameters.py` | All `rnd_deployment_*` parameters, with comments, near the end of the `Parameters` dataclass. Also `taste_slope_reference_date`. |
| `progress_model/progress_rate.py` | `progress_rate_at_time`, the ODE right-hand side. `deployed_progress` is the capability of the model allowed to do R&D. |
| `progress_model/integration.py` | `DeploymentPolicy` (which model may do R&D at time t, for every variant) and `integrate_progress_with_deployment_lag` (the delay-differential solver). Both at the bottom of the file. |
| `progress_model/metrics_computation.py` | Output series. Realized quantities use the deployed model; capability measures and all milestones use the frontier model. |
| `tests/test_rnd_deployment_gap.py` | Tests for the gap. |
| `gap_explorer/server.py`, `index.html` | Local interactive explorer (no-gap vs gap). |
| `gap_explorer/monte_carlo.py` | Paired Monte Carlo over the authors' parameter distributions, including the Q3.5-style conditioning on ~1.7x acceleration. |
| `gap_explorer/reduced_model.py` | Three-line model that explains where the delay comes from. Read its docstring first if asked "why is the delay this size". |
| `gap_explorer/mc_diagnostics.py` | Tests the rule of thumb and the reduced model on every Monte Carlo draw. |
| `gap_explorer/sensitivity.py` | Variants of the rule and adjacent proposals (compute cuts, capability ceiling). |
| `gap_explorer/report_data.py`, `build_writeup.py` | Gather the numbers and build the write-up. |
| `gap_explorer/erosion_check.py` | Measures how fast an accumulated delay fades after the rule is lifted (`results/erosion.json`). |
| `gap_explorer/explorer_data.py` | Precomputes the grid of runs behind the interactive "Try it" panel in the write-up (`results/explorer.json`). |
| `gap_explorer/results/` | Saved outputs of the scripts above. Every number in the write-up comes from `report_data.json`. |
| `app/`, `components/`, `api/`, `scripts/`, `config/`, `inputs/` | Upstream website, API, pipelines, sampling configs and input data. Unchanged. |

To see exactly what the fork changed: `git diff main rnd-deployment-gap`
(`main` is the unmodified upstream release).

## The change in one paragraph

The model integrates `logE` (log10 cumulative effective compute, which sets
every AI capability) and `RS` (research stock). Upstream, research effort at
time t uses the capability `logE(t)`. Here it uses `logE(t - gap)` once the rule
has started: the newest model that has cleared the waiting period. Training
(`d logE/dt`) is not delayed. `rnd_deployment_lag_years = 0` runs the upstream
code path unchanged. Milestone dates always mean "a model of this capability
has been trained".

## Running things

Python 3.14, managed with `uv`:

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt pytest
```

```bash
.venv/bin/python gap_explorer/server.py                      # explorer at http://127.0.0.1:5340, write-up at /writeup
PYTHONPATH=. .venv/bin/python -m pytest tests/test_rnd_deployment_gap.py
PYTHONPATH=. .venv/bin/python gap_explorer/monte_carlo.py --config config/sampling_config_q2_daniel.yaml --out gap_explorer/results/mc_daniel.json
PYTHONPATH=. .venv/bin/python gap_explorer/mc_diagnostics.py --mc gap_explorer/results/mc_daniel.json
.venv/bin/python gap_explorer/sensitivity.py
.venv/bin/python gap_explorer/report_data.py && .venv/bin/python gap_explorer/build_writeup.py
```

A single run from Python:

```python
from progress_model import Parameters, ProgressModel, load_time_series_data
data = load_time_series_data("inputs/input_data.csv")
model = ProgressModel(Parameters(rnd_deployment_lag_years=14/365.25, rnd_deployment_lag_start=2026.915), data)
model.compute_progress_trajectory([2017.0, 2060.0])
model.results["milestones"]["ASI"]["time"]
```

## Things that are easy to get wrong

- **Website defaults are not `Parameters()` defaults.** The site's presets live
  in `constants/parameters.ts`; `gap_explorer/server.py` parses them (and adds
  the Q3.5 example trajectories). Use `server.PRESETS` to match the site.
- **Compare like with like.** Gap runs use a tighter solver than upstream. Set
  `progress_model.config.PRECISE_NO_GAP_INTEGRATOR = True` and
  `DENSE_OUTPUT_STEP_SIZE = 0.01` for the no-gap arm too, as the scripts do.
  Upstream's default 0.1-year output grid is too coarse to measure delays of days.
- **The rule cannot start before `present_day`** (2026.578), because the model
  is calibrated to history up to then. The analysis starts it on 1 Dec 2026
  (2026.915).
- **Gaps under about two days are slow** to integrate (the solver steps at most
  one gap at a time).
- **`taste_slope_reference_date` is a reimplementation.** The live site's "Q3.5
  edition" sends this parameter but the public upstream repo does not contain
  it. It was checked against the live API. The Q3.5 software-returns-shift
  parameters are not reimplemented.
- **Monte Carlo draws are reproducible** from `seed` and the draw `id` stored in
  the result files; `mc_diagnostics.py` relies on this.
- **Conditioning bins** for "about 1.7x in Nov 2026" (1.6-1.84) and "about 1.2x
  in May 2026" (1.1-1.3) are this fork's reading of the authors' Q3.5 post.

## Scope and limits

One actor, perfect enforcement (apart from the leakage variant), delay is the
only outcome measured. The variants and adjacent proposals in
`sensitivity.py` were run on three single parameter sets, not across the Monte
Carlo. See the write-up's last section.

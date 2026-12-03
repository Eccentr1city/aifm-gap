# Hidden-cluster experiments: data guide

Everything needed to explore these results is in the repository; nothing has to
be rerun. The interactive page is at
https://eccentr1city.github.io/aifm-gap/hidden-cluster.html.

The scenario: when the automated coder (AC) arrives, all humans are removed (or
ten top experts stay), compute is cut to one fixed cluster, and the rest of the
world stops doing AI research. How long until TED-AI and ASI?

## The main dataset

`small_cluster_mc_big_daniel.json` and `small_cluster_mc_big_eli.json` (about
7 MB each, roughly 10,000 parameter draws from each forecaster's distribution).

Top level: `who`, `sizes` (the seven cluster sizes in H100e, largest first),
`horizon` (50 years), `n`, `nov_bin`, `may_bin`, `rows`.

Each entry of `rows` is one parameter draw:

| Field | Meaning |
|---|---|
| `id` | Draw number. With the seed in `gap_explorer/results/mc_<who>.json` it reproduces the draw exactly. |
| `base` | Milestone dates (AC, SAR, TED-AI, ASI) of the ordinary run with no cut. `null` means not reached. |
| `nov`, `may` | AI R&D speedup in Nov 2026 and May 2026 in the ordinary run. |
| `params` | The sampled parameters that matter most for this scenario. |
| `when` | Date of the cut (AC, or 1 Dec 2026 if AC is earlier). |
| `none`, `experts10` | Results with no humans and with ten experts. Each has `ted` and `asi`: years from the cut to that milestone for each entry of `sizes`, `null` if not reached within 50 years. |
| `first_n` | `true` for the first 10,000 draws, an unbiased sample. `false` for extra draws added because their Nov 2026 speedup is in `nov_bin` (1.6x to 1.84x). |
| `error` | Present instead of results when the draw could not be run (about 4%). |

Two things to handle when computing probabilities:

- Use only rows with `first_n` true, or else down-weight rows inside `nov_bin`
  by (first-10,000 rows in the bin) / (all rows in the bin). The extra rows
  oversample that bin.
- Drop error rows, and rows whose `base` SAR date is before 2026.915 (ruled out
  by the present day). The published numbers do both.

Only outcomes are stored, not full time series. To get the full trajectory for
a draw, rerun it from its `id` (see `_one` in `small_cluster_mc_big.py`).

`docs/hc-daniel.json` and `docs/hc-eli.json` are the same runs in a compact
column layout for the web page (`build_hidden_cluster_page.py` documents it).

## Scripts that read the main dataset

| Script | What it prints |
|---|---|
| `big_mc_summary.py` | Chance of each milestone within 5/10/20/50 years, for one project and for the first of 10 or 100 independent projects. |
| `fast_takeoff_conditioning.py` | The same, restricted to draws where a full lab gets from AC to ASI within a year. |
| `build_hidden_cluster_page.py` | Rebuilds the interactive page. |

Run them as `PYTHONPATH=. .venv/bin/python experiments/<script>`.

## Other files

| File | What it is |
|---|---|
| `small_cluster_mc_big.py` | Generates the main dataset (hours on a many-core machine). |
| `small_cluster_mc_{daniel,eli}.json` | Earlier, smaller Monte Carlo (about 600 draws, four sizes, cuts at AC and SAR). |
| `small_cluster*.json`, `no_humans.json`, `split_sweep.json` | Single-parameter-set runs from the scripts of the same name. |
| `plan_a/` | Saved output of upstream's Plan A covert-project model, with and without software leakage. |

## Cutting before AC

`pre_ac_cut_mc.py` makes the same cut `lead` years before AC (6 and 12 months,
never earlier than 1 Dec 2026), so the project starts with a weaker model.
`pre_ac_cut_fast_{daniel,eli}.json` hold the results for the draws with a 1.5x
to 2x speedup in Nov 2026 and a full-lab AC-to-ASI gap under a year, skipping
draws whose AC is already past. In almost all of those draws AC is under six
months away, so both leads collapse to "cut on 1 Dec 2026". Each row has
`cuts[lead]` with `when`, the actual `lead`, and for each team the years from
the cut to `ac`, `ted` and `asi` per cluster size.

`pre_ac_cut_first5000_{daniel,eli}.json` are the same experiment on the first
5,000 draws of each distribution (about 4,200 usable). A draw has a true
12-month lead only when `cuts["1.0"]["lead"]` is 1.0.

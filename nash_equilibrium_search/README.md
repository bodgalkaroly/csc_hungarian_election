# Nomination game: equilibria in a two-tier electoral system

Exact brute-force search for instances of the party-nomination game (3 parties, mixed
constituency/list system with compensation votes) that have no pure Nash equilibrium (PNE).

The results in the paper are reproduced by `reproduce_paper.py`. The model, the expected
numbers and the link to each item in the paper are in Part 2 of the
[top-level README](../README.md). This file adds the details of the other scripts.

This folder is self-contained and belongs to the game-theoretic part of the paper. It does
not use or change the election data and simulation code elsewhere in this repository
(`simulate_final.py`, `hungarian_election_preprocess.py`, `election_data/`).

## Setup

Run all commands from inside this folder (`nash_equilibrium_search`):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

(On macOS / Linux use `.venv/bin/python` instead of `.venv\Scripts\python`.)

## The paper's results

```
python reproduce_paper.py          # Propositions 1, 4, 5; saved results of the search
python reproduce_paper.py --full   # also re-runs the 120,000-instance search (seed 2026)
```

`search_tiefree.py` runs the same search in one process and also writes one row per instance
and all counterexamples to `results/channels_run/` (needed by `scaling.py` and `channels.py`).

## Modules

| File | Role |
|---|---|
| `model.py` | Reference rules: sincere voting, plurality, compensation, largest remainder (exact fractions), payoffs. |
| `strategies.py` | Strategy sets (all S with \|S\| <= k) and one-candidate neighbours. |
| `generate.py` | Seeded random instances (uniform / Dirichlet) and exhaustive enumeration of tiny ones. |
| `fast_checker.py` | Vectorised numpy checker: full payoff table U[p, s_a, s_b, s_c], equilibrium masks. |
| `simple_checker.py` | Slow loop-based checker built on `model.py`, used only for validation. |
| `crosscheck.py` | Compares the two checkers (payoff tables and equilibrium *sets*). |
| `witness.py` | Improvement cycles, certificates, reference re-checks, shrinking of counterexamples. |
| `plots.py` | Figures. |
| `experiments.py` | Command line: `benchmark`, `run`, `exhaustive`, `plot`, `report`. |
| `tiefree.py`, `search_tiefree.py` | Tie-free random instances and the search reported in the paper. |
| `reproduce_paper.py` | Checks the numbers in the paper (PASS / FAIL). |
| `tests/` | Unit tests (`python -m pytest`). |

## Validation

```
python -m pytest
python crosscheck.py --instances 500 --d-min 2 --d-max 3
python crosscheck.py --instances 60 --d-min 4 --d-max 4 --vmin 1 --vmax 10
```

## Additional analyses (not in the paper)

### Earlier random and exhaustive runs

```
python experiments.py benchmark --d-min 3 --d-max 7
python experiments.py run --d-min 3 --d-max 7 --instances 200 --seed 1 --out results/run_uniform
python experiments.py run --d-min 3 --d-max 6 --instances 1000 --vmin 1 --vmax 6 --dist dirichlet --alpha 0.5 --seed 2 --out results/run_small
python experiments.py exhaustive --d 3 --max-voters 3 --out results/exhaustive_d3_v3
python experiments.py report results/run_uniform/counterexamples.json --index 0 --shrink --certificate cert.txt
```

Each `run` / `exhaustive` writes into its `--out` folder:

* `results.csv`: one row per (instance, variant). `n_pne` / `n_dev1` are equilibrium counts under
  a>b>c, `min_*` / `max_*` / `orders_*` are taken over the 6 tie orders, `*_status` is
  all / some / none, and `out_*` counts distinct payoff vectors among the equilibria;
* `counterexamples.json`: no equilibrium under any of the 6 tie orders;
* `partial_counterexamples.json`: an equilibrium under some orders only;
* `summary.txt`, `share_without_eq_pne.png`, `share_without_eq_dev1.png`, `equilibrium_counts.png`;
* `smallest_counterexamples.txt` and `certificate_<variant>_<notion>.txt`, when any counterexample exists.

Instance `i` with `d` constituencies under seed `s` is always regenerated identically
(`generate.generate(s, d, i, ...)`).

Results included in this folder:

| Folder | What was run |
|---|---|
| `results/run_uniform` | 200 random instances per d = 3..7, 3-15 voters per constituency, uniform rankings, seed 1 |
| `results/run_small_dirichlet` | 1000 random instances per d = 3..6, 1-6 voters, Dirichlet(0.5) rankings, seed 2 |
| `results/exhaustive_d3_v2` | every instance with d = 3 and 1-2 voters per constituency (axis a-b-c) |

The smallest counterexample in these runs (no PNE under any of the 6 tie orders, for the
`loser` and `full` variants) has d = 3 and 6 voters; see
`results/exhaustive_d3_v2/smallest_counterexamples.txt` and the certificate files next to it.
`results/benchmark.txt` and `results/crosscheck_*.log` record the runtime benchmark and the
fast-vs-simple validation runs.

### Why compensation destroys equilibria

Uses only tie-free single-peaked instances (in every constituency, every set of at least
two running parties has a unique plurality winner); voter counts per allowed ranking are
uniform in 0..vmax with vmax in {2, 4, 6, 9}. All results go to
`results/channels_run/`, whose `summary.md` collects the tables of all four tasks. The large
per-instance files are not in git; the commands below re-create them.

| Module | Role |
|---|---|
| `tiefree.py` | Tie-free instance generator (random or equal budgets) and the tie-free filter. |
| `known_examples.py` | Verified counterexamples (loser7, loser11_equal, full11_equal, full14_equal) used as regression tests. |
| `profile_outcomes.py` | Exact outcome of every profile (winners, seats, loser votes, winner surplus, totals) via `model.py`. |
| `search_tiefree.py` | Task 1: counterexample search, rates, paired check across variants. |
| `scaling.py` | Task 2: multiplying all voter counts by t (invariance under none / loser, survival under full). |
| `channels.py` | Task 3: channel decomposition of every profitable deviation and of best-response cycles. |
| `eq_properties.py` | Task 4: properties of all PNE and paired comparisons across variants. |
| `plots_channels.py`, `report_utils.py` | Figures and table / summary helpers. |

Run the tasks in this order (Tasks 2 and 3 read Task 1's counterexamples); seeds are fixed:

```
python search_tiefree.py      # Task 1: d = 3, 4; random and equal budgets; 30,000 instances each (seed 2026)
python scaling.py             # Task 2: t = 2, 3, 5, 10, 100
python channels.py            # Task 3: tie order a>b>c (add --orders all for all 6 orders)
python eq_properties.py       # Task 4: 5,000 instances per d = 3, 4 (seed 3030)
```

Smaller trial runs: `python search_tiefree.py --instances 1000 --out some/folder`, then the
other tasks with the same `--out`.

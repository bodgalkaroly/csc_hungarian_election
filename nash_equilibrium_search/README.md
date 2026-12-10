# Searching for games without equilibria in a two-tier nomination game

Exact brute-force search for instances of the party-nomination game (3 parties,
single-peaked voters, mixed constituency/list system with compensation votes) that have no
pure Nash equilibrium (PNE) or no one-candidate-deviation equilibrium.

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
| `tests/` | Unit tests (`python -m unittest -v`). |

## Validation

```
python -m unittest -v
python crosscheck.py --instances 500 --d-min 2 --d-max 3
python crosscheck.py --instances 60 --d-min 4 --d-max 4 --vmin 1 --vmax 10
```

## Experiments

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

## Results included in this folder

| Folder | What was run |
|---|---|
| `results/run_uniform` | 200 random instances per d = 3..7, 3-15 voters per constituency, uniform rankings, seed 1 |
| `results/run_small_dirichlet` | 1000 random instances per d = 3..6, 1-6 voters, Dirichlet(0.5) rankings, seed 2 |
| `results/exhaustive_d3_v2` | every instance with d = 3 and 1-2 voters per constituency (axis a-b-c) |

The smallest counterexample found so far (no PNE under any of the 6 tie orders, for the
`loser` and `full` variants) has d = 3 and 6 voters; see
`results/exhaustive_d3_v2/smallest_counterexamples.txt` and the certificate files next to it.
`results/benchmark.txt` and `results/crosscheck_*.log` record the runtime benchmark and the
fast-vs-simple validation runs.

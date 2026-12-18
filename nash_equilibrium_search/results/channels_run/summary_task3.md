## Task 3: channel decomposition of profitable deviations

993 distinct counterexamples from Task 1 (loser: 179, full: 814), tie order(s): a>b>c. Every strictly profitable unilateral deviation from every profile is counted once ('all'); 'best responses' keeps only deviations to a payoff-maximising strategy; 'cycle moves' are the moves of one best-response cycle per counterexample. Driven: constituency if Δls ≤ 0, list if Δcs ≤ 0 (includes sacrifices, Δcs < 0 and Δls > 0), mixed if both > 0. The channel columns are shares of the deviations with Δls > 0. Farming = p's new total with the rivals' old totals gives p a list seat more; suppression = p's old total with the rivals' new totals does. Instance-weighted rows average the shares per counterexample.

| variant / deviations | N | constituency-driven | mixed | list-driven | sacrifice | N with Δls>0 | farming-only | suppression-only | both | joint-only |
|---|---|---|---|---|---|---|---|---|---|---|
| loser / all | 579,641 | 87.9% | 3.0% | 9.0% | 0.0% | 69,941 | 61.4% | 38.0% | 0.4% | 0.3% |
| loser / best responses | 364,420 | 86.0% | 4.2% | 9.8% | 0.0% | 51,024 | 59.6% | 39.7% | 0.3% | 0.3% |
| loser / cycle moves | 1,014 | 46.3% | 0.0% | 53.7% | 0.0% | 545 | 33.6% | 66.4% | 0.0% | 0.0% |
| full / all | 215,286 | 43.2% | 42.0% | 14.7% | 0.0% | 122,189 | 64.7% | 16.3% | 9.3% | 9.7% |
| full / best responses | 175,493 | 38.9% | 49.5% | 11.7% | 0.0% | 107,267 | 67.2% | 17.1% | 7.4% | 8.3% |
| full / cycle moves | 3,276 | 0.2% | 49.9% | 49.9% | 0.0% | 3,269 | 49.9% | 49.9% | 0.1% | 0.1% |
| loser / all (instance-weighted) | 179 inst. | 82.8% | 3.9% | 13.3% | 0.0% | 179 inst. | 58.2% | 41.1% | 0.4% | 0.3% |
| loser / br (instance-weighted) | 179 inst. | 81.3% | 5.0% | 13.7% | 0.0% | 179 inst. | 55.2% | 44.1% | 0.4% | 0.3% |
| full / all (instance-weighted) | 814 inst. | 42.3% | 42.8% | 14.9% | 0.0% | 814 inst. | 66.3% | 14.9% | 9.4% | 9.4% |
| full / br (instance-weighted) | 814 inst. | 38.4% | 50.0% | 11.6% | 0.0% | 814 inst. | 69.8% | 15.6% | 7.0% | 7.6% |

**Cycles.** Every counterexample has a best-response cycle (no PNE).

| variant | cycles | mean length | with ≥1 list-driven move | with ≥1 move gaining list seats |
|---|---|---|---|---|
| loser | 179 | 5.7 | 100.0% | 100.0% |
| full | 814 | 4.0 | 100.0% | 100.0% |

**What the moves look like** (all profitable deviations, by driver).

| variant | driven | N | move: add | move: withdraw | move: move | move: larger | new cand.: all win | new cand.: all lose | new cand.: mixed | new cand.: none | enters rival-won | enters rival-unopposed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loser | constituency | 509,700 | 35.5% | 0.0% | 16.5% | 47.9% | 82.5% | 0.0% | 17.5% | 0.0% | 56.5% | 47.8% |
| loser | mixed | 17,629 | 20.9% | 0.0% | 1.0% | 78.2% | 55.4% | 0.0% | 44.6% | 0.0% | 98.8% | 57.3% |
| loser | list | 52,312 | 26.4% | 0.0% | 40.2% | 33.4% | 31.7% | 60.7% | 7.6% | 0.0% | 92.0% | 70.5% |
| full | constituency | 93,097 | 58.6% | 0.0% | 34.6% | 6.8% | 99.6% | 0.0% | 0.4% | 0.0% | 25.4% | 22.7% |
| full | mixed | 90,507 | 63.3% | 0.0% | 27.4% | 9.2% | 98.5% | 0.0% | 1.5% | 0.0% | 24.2% | 22.4% |
| full | list | 31,682 | 25.3% | 0.0% | 70.6% | 4.0% | 68.4% | 30.5% | 1.1% | 0.0% | 78.1% | 75.5% |

**Suppression decomposed.** Deviations whose list gain involves the rival channel (suppression-only or both): mean change of the two rivals' total list votes, split into loser-compensation and winner-surplus parts, and whether a single rival's change already gives the gain.

| variant | deviations | N | mean ΔT rivals | mean Δloser rivals | mean Δsurplus rivals | ΔT rivals < 0 | Δloser < 0 | Δsurplus < 0 | one rival suffices |
|---|---|---|---|---|---|---|---|---|---|
| loser | all | 26815 | -1.72 | -1.72 | +0.00 | 66.0% | 66.0% | 0.0% | 99.9% |
| loser | cycle moves | 362 | +0.01 | +0.01 | +0.00 | 48.3% | 48.3% | 0.0% | 100.0% |
| full | all | 31250 | -8.68 | +0.94 | -9.61 | 90.5% | 13.0% | 87.1% | 98.5% |
| full | cycle moves | 1633 | -11.58 | +1.77 | -13.34 | 99.9% | 0.1% | 99.9% | 99.9% |

Share of list gains that one channel reproduces COMPLETELY (all deviations):

| variant | own channel alone gives full Δls | rival channel alone gives full Δls |
|---|---|---|
| loser | 61.8% | 38.3% |
| full | 73.9% | 25.6% |

### Hand-checkable examples

### Example `loser7` under loser compensation (tie order a>b>c)

```
d = 3 constituencies, axis a-c-b, budgets k_a=2, k_b=2, k_c=1, 7 voters
  constituency |  acb |  bca |  cab |  cba | total
             1 |    0 |    1 |    0 |    0 |     1
             2 |    1 |    0 |    1 |    1 |     3
             3 |    1 |    0 |    1 |    1 |     3
  list votes V: a=2, b=1, c=4
```

| step | profile | winners 1..d | loser comp (a,b,c) | surplus (a,b,c) | T (a,b,c) | list seats | payoffs | move | Δcs | Δls | driven | channel (own cf / rival cf, list seats before) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a:{3} b:{1,2} c:{2} | b c a | (0, 0, 0) | (0, 0, 0) | (2, 1, 4) | (1, 0, 2) | (2, 1, 3) | b → {1,3} (move) | 0 | 1 | list | farming-only (1 / 0, before 0) |
| 2 | a:{3} b:{1,3} c:{2} | b c a | (0, 1, 0) | (0, 0, 0) | (2, 2, 4) | (1, 1, 1) | (2, 2, 2) | c → {3} (move) | 0 | 1 | list | suppression-only (1 / 2, before 1) |
| 3 | a:{3} b:{1,3} c:{3} | b - c | (1, 0, 0) | (0, 0, 0) | (3, 1, 4) | (1, 0, 2) | (1, 1, 3) | a → {2} (move) | 1 | 0 | constituency |  |
| 4 | a:{2} b:{1,3} c:{3} | b a c | (0, 0, 0) | (0, 0, 0) | (2, 1, 4) | (1, 0, 2) | (2, 1, 3) | b → {1,2} (move) | 0 | 1 | list | farming-only (1 / 0, before 0) |
| 5 | a:{2} b:{1,2} c:{3} | b a c | (0, 1, 0) | (0, 0, 0) | (2, 2, 4) | (1, 1, 1) | (2, 2, 2) | c → {2} (move) | 0 | 1 | list | suppression-only (1 / 2, before 1) |
| 6 | a:{2} b:{1,2} c:{2} | b c - | (1, 0, 0) | (0, 0, 0) | (3, 1, 4) | (1, 0, 2) | (1, 1, 3) | a → {3} (move) | 1 | 0 | constituency |  |

Each row shows the profile BEFORE the move; the next row is the profile after it. The last move returns to step 1. 'own cf' / 'rival cf' are p's list seats in the farming / suppression counterfactual.

### Example `full14_equal` under full compensation (tie order a>b>c)

```
d = 3 constituencies, axis b-a-c, budgets k_a=1, k_b=1, k_c=1, 14 voters
  constituency |  abc |  acb |  bac |  cab | total
             1 |    3 |    0 |    0 |    2 |     5
             2 |    3 |    1 |    0 |    0 |     4
             3 |    1 |    0 |    1 |    3 |     5
  list votes V: a=8, b=1, c=5
```

| step | profile | winners 1..d | loser comp (a,b,c) | surplus (a,b,c) | T (a,b,c) | list seats | payoffs | move | Δcs | Δls | driven | channel (own cf / rival cf, list seats before) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a:{1} b:{3} c:{2} | a c b | (0, 0, 0) | (4, 4, 3) | (12, 5, 8) | (1, 1, 1) | (2, 2, 2) | a → {3} (move) | 0 | 1 | list | suppression-only (1 / 2, before 1) |
| 2 | a:{3} b:{3} c:{2} | - c a | (0, 1, 0) | (2, 0, 3) | (10, 2, 8) | (2, 0, 1) | (3, 0, 2) | b → {1} (move) | 1 | 1 | mixed | farming-only (1 / 0, before 0) |
| 3 | a:{3} b:{1} c:{2} | b c a | (0, 0, 0) | (4, 4, 3) | (12, 5, 8) | (1, 1, 1) | (2, 2, 2) | a → {1} (move) | 0 | 1 | list | suppression-only (1 / 2, before 1) |
| 4 | a:{1} b:{1} c:{2} | a c - | (0, 0, 0) | (4, 0, 3) | (12, 1, 8) | (2, 0, 1) | (3, 0, 2) | b → {3} (move) | 1 | 1 | mixed | farming-only (1 / 0, before 0) |

Each row shows the profile BEFORE the move; the next row is the profile after it. The last move returns to step 1. 'own cf' / 'rival cf' are p's list seats in the farming / suppression counterfactual.

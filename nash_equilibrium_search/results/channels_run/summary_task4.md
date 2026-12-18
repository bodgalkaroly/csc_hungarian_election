## Task 4: properties of pure Nash equilibria

10,000 tie-free single-peaked instances with random budgets (d=3: 5,000, d=4: 5,000), seed 3030, tie order fixed to a>b>c. All PNE enumerated; each equilibrium's outcome recomputed with model.py.

| variant | instances | with ≥1 PNE | mean #PNE (if any) | median #PNE |
|---|---|---|---|---|
| none | 10000 | 100.0% | 41.8 | 22 |
| loser | 10000 | 99.6% | 34.2 | 20 |
| full | 10000 | 99.6% | 25.9 | 14 |

**Paired comparison** over the 9,926 instances that have at least one PNE under all three variants. Columns 'none / loser / full' are means of the per-instance mean over equilibria; differences give mean [95% bootstrap CI] (share of instances with a positive / zero / negative difference). Shares are per constituency, seats and candidates per party. 'N' can be smaller for the Condorcet rows (instances without any strict Condorcet winner are skipped).

| property | N | none | loser | full | loser − none | full − none | full − loser |
|---|---|---|---|---|---|---|---|
| budget use (candidates / budget) | 9926 | 0.907 | 0.921 | 0.938 | +0.014 [+0.014, +0.015] (+40% / =55% / −5%) | +0.031 [+0.030, +0.031] (+72% / =24% / −4%) | +0.017 [+0.016, +0.017] (+59% / =22% / −19%) |
| candidates nominated (total) | 9926 | 4.675 | 4.762 | 4.845 | +0.088 [+0.084, +0.091] (+40% / =55% / −4%) | +0.170 [+0.167, +0.174] (+72% / =24% / −3%) | +0.083 [+0.078, +0.087] (+59% / =22% / −19%) |
| contested constituencies (share) | 9926 | 0.316 | 0.340 | 0.366 | +0.024 [+0.023, +0.025] (+43% / =51% / −6%) | +0.050 [+0.049, +0.051] (+75% / =22% / −3%) | +0.026 [+0.025, +0.027] (+63% / =16% / −20%) |
| uncontested constituencies (share) | 9926 | 0.678 | 0.649 | 0.626 | -0.029 [-0.030, -0.028] (+6% / =51% / −43%) | -0.052 [-0.053, -0.051] (+3% / =22% / −75%) | -0.023 [-0.025, -0.022] (+20% / =16% / −63%) |
| empty constituencies (share) | 9926 | 0.005 | 0.010 | 0.007 | +0.005 [+0.004, +0.005] (+5% / =95% / −0%) | +0.002 [+0.002, +0.002] (+3% / =97% / −0%) | -0.003 [-0.003, -0.002] (+2% / =93% / −5%) |
| won by Condorcet winner (share) | 9926 | 0.573 | 0.558 | 0.567 | -0.015 [-0.016, -0.014] (+4% / =77% / −20%) | -0.006 [-0.007, -0.005] (+8% / =77% / −14%) | +0.009 [+0.007, +0.010] (+22% / =66% / −12%) |
| Condorcet winner not nominated (share) | 9926 | 0.427 | 0.440 | 0.432 | +0.014 [+0.012, +0.015] (+18% / =78% / −4%) | +0.005 [+0.004, +0.006] (+14% / =78% / −8%) | -0.008 [-0.010, -0.007] (+11% / =67% / −21%) |
| middle party: candidates | 9926 | 1.733 | 1.721 | 1.736 | -0.012 [-0.013, -0.011] (+2% / =89% / −9%) | +0.003 [+0.002, +0.004] (+3% / =96% / −2%) | +0.015 [+0.014, +0.016] (+10% / =88% / −2%) |
| flank party (avg): candidates | 9926 | 1.471 | 1.521 | 1.554 | +0.050 [+0.048, +0.052] (+41% / =55% / −4%) | +0.084 [+0.082, +0.086] (+72% / =25% / −4%) | +0.034 [+0.032, +0.036] (+57% / =22% / −21%) |
| middle party: constituency seats | 9926 | 1.707 | 1.673 | 1.701 | -0.034 [-0.037, -0.032] (+1% / =84% / −15%) | -0.006 [-0.008, -0.005] (+1% / =93% / −6%) | +0.028 [+0.025, +0.030] (+14% / =81% / −5%) |
| flank party (avg): constituency seats | 9926 | 0.887 | 0.895 | 0.886 | +0.009 [+0.007, +0.010] (+14% / =80% / −6%) | -0.000 [-0.001, +0.000] (+6% / =90% / −4%) | -0.009 [-0.010, -0.007] (+9% / =75% / −16%) |
| middle party: list seats | 9926 | 1.804 | 1.639 | 1.671 | -0.165 [-0.171, -0.159] (+4% / =69% / −27%) | -0.133 [-0.141, -0.125] (+16% / =53% / −31%) | +0.032 [+0.024, +0.039] (+32% / =46% / −21%) |
| flank party (avg): list seats | 9926 | 0.849 | 0.931 | 0.915 | +0.083 [+0.079, +0.086] (+27% / =69% / −4%) | +0.067 [+0.063, +0.071] (+31% / =53% / −16%) | -0.016 [-0.020, -0.012] (+21% / =46% / −32%) |
| middle party: total seats | 9926 | 3.512 | 3.313 | 3.372 | -0.199 [-0.207, -0.192] (+1% / =72% / −27%) | -0.140 [-0.148, -0.131] (+16% / =53% / −31%) | +0.059 [+0.051, +0.067] (+32% / =50% / −18%) |
| flank party (avg): total seats | 9926 | 1.735 | 1.826 | 1.802 | +0.091 [+0.087, +0.095] (+24% / =73% / −3%) | +0.066 [+0.062, +0.070] (+31% / =52% / −16%) | -0.025 [-0.029, -0.021] (+20% / =48% / −32%) |

Paired mean differences by d (hypothesis variables):

| d | property | N | loser − none | full − none | full − loser |
|---|---|---|---|---|---|
| 3 | budget use | 4943 | +0.014 | +0.035 | +0.021 |
| 3 | uncontested share | 4943 | -0.030 | -0.056 | -0.026 |
| 3 | Condorcet winner wins | 4943 | -0.011 | -0.008 | +0.004 |
| 4 | budget use | 4983 | +0.014 | +0.026 | +0.013 |
| 4 | uncontested share | 4983 | -0.027 | -0.048 | -0.021 |
| 4 | Condorcet winner wins | 4983 | -0.018 | -0.004 | +0.014 |

**Hypothesis check** (a 95% CI that excludes 0 counts as support):

- parties nominate more candidates (budget use up): loser vs none: supported (+0.014); full vs none: supported (+0.031)
- fewer uncontested constituencies: loser vs none: supported (-0.029); full vs none: supported (-0.052)
- the Condorcet winner wins less often: loser vs none: supported (-0.015); full vs none: supported (-0.006)

Run time: 4.3 min.

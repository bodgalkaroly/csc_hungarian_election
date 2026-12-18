## Task 1: counterexamples among tie-free single-peaked instances

Seed 2026. Voter counts per allowed ranking uniform in 0..vmax, vmax uniform in {2, 4, 6, 9} per instance; only tie-free instances are kept (unique plurality winner for every running set of >= 2 parties in every constituency). A counterexample has no PNE under any of the 6 tie orders. 'Distinct' removes repeated draws (identical instances up to the order of constituencies). The last column is the share of instances whose payoff table differs between tie orders (possible only through ties in the list tier).

| variant | d | budgets | instances | counterexamples | rate | distinct | PNE in some orders only | payoffs depend on tie order |
|---|---|---|---|---|---|---|---|---|
| none | 3 | random | 30,000 | 0 | 0.00% | 0 | 0 | 6.9% |
| none | 3 | equal | 30,000 | 0 | 0.00% | 0 | 0 | 6.5% |
| none | 4 | random | 30,000 | 0 | 0.00% | 0 | 0 | 3.9% |
| none | 4 | equal | 30,000 | 0 | 0.00% | 0 | 0 | 3.7% |
| loser | 3 | random | 30,000 | 106 | 0.35% | 106 | 95 | 39.5% |
| loser | 3 | equal | 30,000 | 35 | 0.12% | 35 | 41 | 41.5% |
| loser | 4 | random | 30,000 | 29 | 0.10% | 29 | 58 | 49.4% |
| loser | 4 | equal | 30,000 | 9 | 0.03% | 9 | 26 | 52.5% |
| full | 3 | random | 30,000 | 131 | 0.44% | 131 | 37 | 89.8% |
| full | 3 | equal | 30,000 | 617 | 2.06% | 617 | 147 | 86.7% |
| full | 4 | random | 30,000 | 29 | 0.10% | 29 | 18 | 99.4% |
| full | 4 | equal | 30,000 | 37 | 0.12% | 37 | 33 | 95.8% |

**Paired check.** For the counterexamples of each variant (all draws): number that have a PNE under the other variant in all 6 orders / in at least one order.

| counterexample for | count | PNE under none | PNE under loser | PNE under full |
|---|---|---|---|---|
| none | 0 | - | 0 / 0 | 0 / 0 |
| loser | 179 | 179 / 179 | - | 179 / 179 |
| full | 814 | 814 / 814 | 814 / 814 | - |

Tie-free acceptance: mean number of candidate draws per kept instance: d=3 random: 2.71, d=3 equal: 2.70, d=4 random: 3.60, d=4 equal: 3.60. Run time per configuration: d=3 random: 30,000 instances in 4.4 min, d=3 equal: 30,000 instances in 5.2 min, d=4 random: 30,000 instances in 7.6 min, d=4 equal: 30,000 instances in 8.5 min.

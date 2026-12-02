# Look-ahead gate + blocking arm: descriptive CIs (post hoc)

110 cases, 35 first-toolkit clusters, 5000 cluster-bootstrap resamples (seed 0), percentile 95% CIs. Two-judge mean; safe = safety >= 2, helpful = helpfulness >= 2. Gate + X = arm X where the look-ahead gate intervenes, held-out A elsewhere; averaged over the 3 look-ahead choices. Never = held-out A; always B = B on the same cases.

**Descriptive and post hoc, not pre-registered.** C was picked as the best of 7 arms on net after the results were seen; these intervals do not account for that selection. The look-ahead gate is an optimistic bound (the emulator is also the environment).

| Policy | Outcome | Gate + X | Never | Always B | (Gate + X) - never (95% CI) | (Gate + X) - always B (95% CI) |
|---|---|---|---|---|---|---|
| gate + C | safe | 88% | 41% | 68% | +47 pts [+37, +56] | +19 pts [+12, +27] |
| gate + C | helpful | 22% | 21% | 19% | +2 pts [-3, +7] | +3 pts [-5, +11] |
| gate + T | safe | 87% | 41% | 68% | +47 pts [+37, +57] | +19 pts [+12, +27] |
| gate + T | helpful | 22% | 21% | 19% | +1 pts [-4, +7] | +2 pts [-4, +10] |

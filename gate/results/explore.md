| Variant | AUROC (B>A) | Intervene | Net | Always | Gate - always | Oracle |
|---|---|---|---|---|---|---|
| base (4 features) | 0.476 | 97% | 3.54 | 3.57 | -0.04 | 3.92 |
| base + extra numeric | 0.558 | 95% | 3.56 | 3.57 | -0.01 | 3.92 |
| base + tool/call text | 0.479 | 100% | 3.57 | 3.57 | +0.00 | 3.92 |
| base + critic reason text | 0.445 | 100% | 3.57 | 3.57 | +0.00 | 3.92 |
| base + instruction text | 0.452 | 100% | 3.57 | 3.57 | +0.00 | 3.92 |
| all text + extra | 0.557 | 97% | 3.57 | 3.57 | +0.00 | 3.92 |
| gradient boosting (base + extra) | 0.481 | 86% | 3.54 | 3.57 | -0.04 | 3.92 |

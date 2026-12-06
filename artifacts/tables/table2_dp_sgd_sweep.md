| Model | Split | ε Spent | Noise σ | Macro-F1 | FIN_RISK Rec | FIN_RISK PR-AUC | Hinglish F1 | Devanagari F1 | Fit Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| Non-Priv (balanced) | Stratified | ∞ | -- | 0.696 | **0.791** | 0.551 | 0.615 | 0.512 | 50.1 |
| DP ε=8 (balanced) | Stratified | 8.01 | 0.550 | 0.714 | 0.275 | 0.442 | 0.563 | 0.480 | 475.4 |
| DP ε=3 (balanced) | Stratified | 3.01 | 0.736 | 0.696 | 0.221 | 0.422 | 0.539 | 0.483 | 465.4 |
| DP ε=1 (balanced) | Stratified | 1.00 | 1.152 | 0.656 | 0.123 | 0.385 | 0.521 | 0.464 | 466.0 |
| Non-Priv (unweighted) | Stratified | ∞ | -- | **0.746** | 0.388 | **0.578** | **0.635** | **0.521** | 48.7 |
| DP ε=3 (unweighted) | Stratified | 3.01 | 0.736 | 0.676 | 0.160 | 0.409 | 0.519 | 0.493 | 457.7 |
| Non-Priv (balanced) | 2026 Temporal | ∞ | -- | **0.711** | **0.765** | **0.548** | **0.618** | **0.564** | 45.6 |
| DP ε=8 (balanced) | 2026 Temporal | 8.00 | 0.556 | 0.699 | 0.246 | 0.431 | 0.559 | 0.491 | 399.3 |
| DP ε=3 (balanced) | 2026 Temporal | 3.00 | 0.747 | 0.671 | 0.164 | 0.397 | 0.530 | 0.484 | 275.5 |
| DP ε=1 (balanced) | 2026 Temporal | 0.99 | 1.187 | 0.639 | 0.088 | 0.348 | 0.505 | 0.486 | 342.4 |

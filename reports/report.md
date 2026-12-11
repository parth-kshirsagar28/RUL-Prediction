# RUL Prediction Report (FD001)

> Research/educational demonstration on simulated NASA C-MAPSS data. Not a certified
> safety system; do not use for real maintenance decisions without validation on real
> equipment data.

## Methods
- **Data:** train/test/RUL files of subset FD001; 80 training
  engines were used for fitting and 20 held-out engines (split by engine ID,
  seed 42) for validation.
- **Training target:** training RUL = engine's last cycle - row cycle. Capped target: min(RUL, 125).
- **Features:** operating settings + non-constant sensors (dropped constant sensors: s_1, s_5, s_10, s_16, s_18, s_19).
  Feature sets compared: raw and rolling (trailing mean/std, window 5, per engine, no future data).
- **Preprocessing:** StandardScaler fitted on the training engines only.
- **Models compared:** mean baseline, Linear Regression, Random Forest and Gradient Boosting (two settings each).
- **Model selection:** lowest validation RMSE against the capped validation RUL; all predictions are clipped to
  [0, 125] so every candidate is scored on the same footing.
- **Test evaluation:** the last available row of each test engine is predicted and compared with `RUL_FD001.txt`.
  The test RUL values were not used for training or selection.

## Selected model
**Gradient Boosting (lr=0.05, depth=4)** | features: rolling | training target: capped

## Results
### Validation (held-out training engines, all rows) - selected model
| Target used for scoring | R² | RMSE (cycles) | MAE (cycles) |
| --- | --- | --- | --- |
| Capped RUL (selection metric) | 0.817 | 17.91 | 12.33 |
| Uncapped RUL | 0.614 | 37.01 | 26.35 |

R² > 0.70 goal on validation (capped RUL): **met**.

### Test (last row of each test engine, 100 engines) - selected model
| Target used for scoring | R² | RMSE (cycles) | MAE (cycles) |
| --- | --- | --- | --- |
| Provided RUL file (uncapped) | 0.805 | 18.33 | 13.31 |
| Provided RUL, capped at 125 | 0.813 | 17.34 | 12.24 |

R² > 0.70 goal on test (provided RUL): **met**.
Because predictions are limited to at most 125 cycles, test engines whose true RUL is above
125 cannot be matched exactly; the capped row shows the score with that difference removed.

### All candidates (validation)
| model | features | target | val_r2 | val_rmse | val_mae |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting (lr=0.05, depth=4) | rolling | capped | 0.817 | 17.909 | 12.335 |
| Random Forest (depth=10) | rolling | capped | 0.815 | 17.98 | 12.196 |
| Random Forest (depth=None) | rolling | capped | 0.814 | 18.018 | 12.235 |
| Gradient Boosting (lr=0.1, depth=3) | rolling | capped | 0.812 | 18.154 | 12.592 |
| Random Forest (depth=None) | raw | capped | 0.811 | 18.189 | 12.709 |
| Random Forest (depth=10) | raw | capped | 0.809 | 18.284 | 12.776 |
| Gradient Boosting (lr=0.05, depth=4) | raw | capped | 0.806 | 18.407 | 12.776 |
| Gradient Boosting (lr=0.1, depth=3) | raw | capped | 0.805 | 18.468 | 12.836 |
| Random Forest (depth=None) | rolling | uncapped | 0.769 | 20.105 | 11.487 |
| Random Forest (depth=10) | rolling | uncapped | 0.769 | 20.112 | 11.448 |
| Gradient Boosting (lr=0.05, depth=4) | rolling | uncapped | 0.769 | 20.115 | 11.601 |
| Gradient Boosting (lr=0.1, depth=3) | rolling | uncapped | 0.766 | 20.23 | 11.742 |
| Linear Regression | rolling | capped | 0.757 | 20.617 | 15.928 |
| Random Forest (depth=None) | raw | uncapped | 0.751 | 20.881 | 12.009 |
| Gradient Boosting (lr=0.05, depth=4) | raw | uncapped | 0.75 | 20.918 | 12.199 |
| Random Forest (depth=10) | raw | uncapped | 0.748 | 21.0 | 12.082 |
| Linear Regression | raw | capped | 0.748 | 21.014 | 16.373 |
| Gradient Boosting (lr=0.1, depth=3) | raw | uncapped | 0.747 | 21.042 | 12.307 |
| Linear Regression | raw | uncapped | 0.635 | 25.271 | 16.812 |
| Linear Regression | rolling | uncapped | 0.634 | 25.31 | 16.614 |
| Mean baseline | raw | capped | -0.006 | 41.956 | 36.824 |
| Mean baseline | rolling | capped | -0.006 | 41.956 | 36.824 |
| Mean baseline | raw | uncapped | -0.384 | 49.203 | 37.512 |
| Mean baseline | rolling | uncapped | -0.384 | 49.203 | 37.512 |

## Limitations
- Simulated data from one fault/operating condition (FD001); results may not transfer to real equipment.
- Validation uses 20% of the training engines only; scores vary with the engine split.
- A single last-row prediction per test engine is noisy; the RUL cap is a modelling choice.
- RUL is in operating cycles, not hours or days.

## Maintenance implications
Predicted RUL could help prioritise engines for inspection (higher RUL: keep monitoring; intermediate:
plan an inspection; low: prioritise review by qualified staff). The thresholds used in the dashboard
(30 and 80 cycles) are demo assumptions; real thresholds must be validated against the
costs of missed failures and unnecessary maintenance. A predicted RUL is an estimate, not a countdown to failure.

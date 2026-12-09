# Acea Smart Water Analytics: recharge-memory forecasting

Forecast level and flow for Acea's nine Italian water bodies (aquifers, springs, a river and a lake). Along the way, learn **how long each one remembers rainfall** and **what pumping does to it**.

## Data and sources

- `acea-water-prediction/`: the original daily sensor files and `dataset_description.xlsx`, unchanged, from the Kaggle analytics competition [Acea Smart Water Analytics](https://www.kaggle.com/competitions/acea-water-prediction). The data is from [Acea Group](https://www.gruppo.acea.it/en). No external data is used.
- An earlier version of this repo (Keras models plus a Flask app) followed the workflow in this [blog post](https://prachijain-cs12.medium.com/water-availability-prediction-using-historical-data-b9044bfddd76). It has been removed, and the methods below replace it. It can still be read in the git history (commit `b3b70a2`).

## How a prediction is made

For a sensor *y*, forecast day *t* and horizon *h* (1, 7, 30 or 90 days):

1. **Describe day t using only what is known on day t.**
   - **Basin rainfall:** the mean of the rain gauges, passed through 8 exponential memories with half-lives of 1–240 days. With a 30-day half-life, rain from 30 days ago counts half as much as today's.
   - **Temperature:** memories of 7 and 60 days.
   - **Season:** sine and cosine of the day of year.
   - **Current state:** today's level and its 7- and 30-day change.
   - **Aquifers only:** total pumped volume, with memories of 7 and 60 days.
2. **Predict the change** `y[t+h] − y[t]` with ridge regression, which is linear regression with a penalty that tames the correlated memories. Predicting zero change is exactly the persistence forecast, so the model can only move away from "no change" when the data supports it.
3. **Backtest by rolling origin** with test years 2017–2020. For each test year:
   - train on earlier years;
   - choose the penalty on the year just before;
   - drop training rows whose answer falls after the cut, so nothing leaks from the future.
4. **Attach an 80% interval** using split-conformal prediction. Take the 80th percentile of absolute errors in the calibration year as the ± width, then report how often reality actually fell inside. Lower bounds are clipped at 0 for series that are never negative.
5. **Forecast forward** from each sensor's last observed day, calibrated on the most recent year of data. This writes `results/forecasts.csv`.

Two descriptive fits explain *why* the levels move:
- **Rainfall impulse response.** Regressing the level on the rainfall memories gives the kernel `k(τ) = Σ β_H·α_H(1−α_H)^τ`. This is a data-driven unit hydrograph: the delay until rain shows up, and how long it lingers.
- **Pumping effect.** With pumped volume added, the summed pumping coefficients give the *level change per extra 1000 m³/day of sustained extraction*.

Everything is in `recharge.py` (numpy, pandas and matplotlib) and runs in under 10 seconds:

```bash
pip install -r requirements.txt
python recharge.py        # results/skill.csv, memory.csv, forecasts.csv, overview.png
python -m pytest -q       # self-checks: kernel maths, recovery of a known half-life and pumping effect, backtest, forecast
```

## Results (32 sensors, test years 2017–2020)

![overview](results/overview.png)

| horizon | MAE skill vs persistence | RMSE skill vs persistence | MAE skill vs seasonal persistence | 80% interval coverage |
|---|---|---|---|---|
| 1 day | −0.01 | +0.00 | +0.00 | 0.77 |
| 7 days | −0.01 | +0.03 | +0.01 | 0.76 |
| 30 days | +0.11 | +0.13 | +0.05 | 0.74 |
| 90 days | +0.17 | +0.15 | +0.05 | 0.68 |

Values are medians across sensors. Skill = 1 − error_model / error_baseline. Absolute MAE and RMSE for every sensor and horizon are in `results/skill.csv`, in the sensor's own units.

- **Up to a week ahead, persistence is as good as it gets.** Levels move slowly, and the model correctly falls back to "no change".
- **The value appears at 30–90 days.** For Arno, Bilancino, Auser and Luco, 90-day MAE is roughly 35–50% lower than persistence.
- **Response times differ by orders of magnitude** (`results/memory.csv`). River Arno and the Auser hydrometers peak within a day of rain. Half their response is spent within about 20 days for the Arno and about a week for the Auser hydrometers. Petrignano groundwater peaks about 80 days after rain. Amiata's volcanic springs respond after about 6 months, and their piezometers are still rising at one year (`beyond_one_year = True`).
- **The intervals undercover at long horizons** (0.68 against a target of 0.80). One calibration year does not contain a drought like 2017.

### Pumping

| aquifer | pumping record | forecast gain from adding pumping (median MAE, 30 / 90 days) | level change per extra 1000 m³/day |
|---|---|---|---|
| Auser | 2005– | +3% / +4% (up to +17% for CoS) | ≈ 0, mixed sign |
| Petrignano | 2006– | −1% / −2% | −0.11 m (P24), −0.06 m (P25) |
| Luco (Podere Casetta) | 2015– | too short to backtest | −2.8 m on 987 days, with small volumes, so an extrapolation |
| Doganella | Oct 2016– | too short to backtest except Pozzo_3 | mixed sign across wells |

- **Petrignano behaves as expected.** Sustained extra extraction deepens the water table by 6–11 cm per 1000 m³/day. Its current pumping is about 28,700 m³/day. Forecast accuracy does not improve, because the volume moves slowly and the level's own recent trend already carries that information.
- **Auser shows no consistent pumping effect.** Extraction there is probably adjusted *to* the water's availability, so cause and effect run both ways. A regression cannot separate them without a planned-pumping schedule.
- **Doganella stays unresolved.** Controlling for pumping does not make the rainfall response consistent across its wells (`rain_raises_level_pump_controlled` in `memory.csv`). Two caveats:
  - only about 3 years overlap with the pumping record;
  - `dataset_description.xlsx` says Doganella's depth is "height above the sensor", a different convention from the other aquifers, yet the file stores negative values. The sign of its response cannot be interpreted with confidence.

## Against the competition brief

| Evaluation criterion | Where it is answered |
|---|---|
| Appropriate statistical / ML models; a way to assess accuracy | Ridge forecasts with a rolling-origin, leakage-purged backtest against two naive baselines |
| MAE and RMSE | `results/skill.csv`, per sensor and horizon |
| Discussion of features vs prediction (e.g. rainfall vs level) | Impulse responses and the pumping effects above |
| Visualisations; reproducible, documented code | `overview.png`; one script plus tests |
| Forecast availability for a time interval of the year | `results/forecasts.csv`: point forecast and 80% interval at 1, 7, 30 and 90 days |
| Applicable to new water bodies | The same code runs unchanged on all four types: it only needs a date, rainfall columns and a target |

**Not done yet:** monthly-volume forecasts for the water bodies the brief would treat monthly. The 30-day horizon is the nearest substitute. There is also no automated insight text.

## How this differs from the earlier version

- **Split.** The earlier models used a random 80/20 split of days (`train_test_split(..., random_state=42)`). Neighbouring, near-identical days then sit in both train and test, so its scores are optimistic and not comparable to the ones here.
- **Inputs.** It fed same-day rainfall to the model, so it nowcast rather than forecast.
- **Scope.** It pooled water bodies of a type into one network, with no time lags and no baseline.

## Limits and next steps

- Exact zeros in level/flow sensors are treated as dropouts. A truly dry spring day would be lost.
- Basin rainfall is a plain mean of the stations. Weighting stations by fitted relevance could sharpen the kernels.
- Calibration: pool out-of-sample residuals across folds, or widen intervals in dry years.
- Pumping: Acea's *planned* extraction would be a known-future input, which is where pumping should start to pay off.

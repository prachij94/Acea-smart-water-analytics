# Acea Smart Water Analytics — recharge-memory forecasting

Forecast level and flow for Acea's nine Italian water bodies (aquifers, springs, a river and a lake), and learn **how long each one remembers rainfall**.

## Data and sources

- `acea-water-prediction/`: the original daily sensor files and `dataset_description.xlsx`, unchanged, from the Kaggle competition [Acea Smart Water Analytics](https://www.kaggle.com/competitions/acea-water-prediction). The data is from Acea Group.
- An earlier version of this repo (Keras models plus a Flask app) was built from the workflow in this [blog post](https://prachijain-cs12.medium.com/water-availability-prediction-using-historical-data-b9044bfddd76). It has been removed. The methods below replace it.

## What is different here

The earlier approach mapped *same-day* rainfall and temperature to the target. That is a nowcast: it needs tomorrow's rain to "forecast" tomorrow. This version:

1. **Forecasts honestly.** It predicts the change `y[t+h] − y[t]` for h = 1, 7, 30 and 90 days. It uses only what is known on day t: rainfall memories, temperature, season, the current level and its recent trend. Persistence (no change) is a special case of the model.
2. **Learns a rainfall impulse response per sensor.** Rainfall is passed through a bank of exponential memories (half-lives of 1 to 240 days). A ridge fit on that bank gives a kernel `k(τ) = Σ β_H·α_H(1−α_H)^τ`. This is a data-driven unit hydrograph: how many days until rain shows up in the sensor, and how long it lingers.
3. **Backtests against real baselines.** It uses a rolling origin with test years 2017–2020. Each fold trains on earlier years, tunes the ridge penalty on the year before the test year, and purges training rows whose label falls past the cut. The model is scored against **persistence** and **seasonal persistence**.
4. **Calibrates its uncertainty.** Split-conformal 80% intervals come from the calibration year. Their *achieved* coverage on the test year is reported.

All of it is `recharge.py`: numpy, pandas and matplotlib, closed-form ridge, and a runtime of about 5 seconds.

```bash
pip install -r requirements.txt
python recharge.py        # writes results/skill.csv, results/memory.csv, results/overview.png
python -m pytest -q       # self-checks: kernel maths, recovery of a known half-life, backtest coverage
```

## Results (32 sensors, 2017–2020 test years)

![overview](results/overview.png)

| horizon | median skill vs persistence | median skill vs seasonal persistence | 80% interval coverage |
|---|---|---|---|
| 1 day | −0.01 | +0.00 | 0.77 |
| 7 days | −0.01 | +0.01 | 0.76 |
| 30 days | +0.11 | +0.05 | 0.74 |
| 90 days | +0.17 | +0.05 | 0.68 |

Skill = 1 − MAE_model / MAE_baseline. The full per-sensor table is in `results/skill.csv`.

How to read it:
- **Up to a week ahead, persistence is as good as it gets.** Levels move slowly, so the model correctly falls back to "no change".
- **The value appears at 30–90 days.** Rainfall memory helps most for Arno, Bilancino, Auser and Luco: roughly 35–50% lower error than persistence at 90 days.
- **Response times differ by orders of magnitude** (`results/memory.csv`). River Arno and the Auser hydrometers peak within a day of rain. Half their response is spent within about 20 days for the Arno and about a week for the Auser hydrometers. Petrignano groundwater peaks about 80 days after rain. Amiata's volcanic springs respond after about 6 months, and their piezometers are still rising at one year (`beyond_one_year = True`).
- **Doganella is the exception.** Most of its wells show rain *lowering* the water table, and the 90-day forecast loses to persistence. That is physically implausible, which points to pumping (the `Volume_*` columns) dominating the signal. This is a finding, not a fit to trust.
- **The intervals undercover at long horizons** (0.68 against a target of 0.80). One calibration year does not contain a drought like 2017, so exchangeability breaks.

## Limits and next steps

- Pumping volumes are not used. Adding planned extraction as a known-future input is the obvious next gain, especially for Doganella and Petrignano.
- Exact zeros in level/flow sensors are treated as dropouts. A truly dry spring day would be lost.
- Basin rainfall is a plain mean of the stations. Weighting stations by fitted relevance could sharpen the kernels.
- Better calibration: pool out-of-sample residuals across folds, or condition interval width on the rainfall anomaly.

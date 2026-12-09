"""Recharge-memory forecasting for the Acea water bodies.

For every level/flow sensor in the raw Kaggle files this script
  1. learns a rainfall impulse response (how many days until rain shows up in
     the sensor, and how long it lingers) from a ridge fit on a bank of
     exponentially-weighted rainfall memories;
  2. forecasts the sensor 1, 7, 30 and 90 days ahead using only what is known
     on the forecast day (no future rain), and scores it against persistence
     and seasonal persistence in a year-by-year rolling-origin backtest;
  3. attaches split-conformal 80% intervals and checks their real coverage;
  4. for aquifers, adds pumped volume as an input and measures what it buys;
  5. writes forward forecasts from the last observed day.

Usage: python recharge.py            -> writes results/{skill,memory,forecasts}.csv and overview.png
"""
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parent
DATA, OUT = ROOT / "acea-water-prediction", ROOT / "results"
TARGET_PREFIXES = ("Depth_to_Groundwater", "Flow_Rate", "Lake_Level", "Hydrometry")
HALFLIVES = [1, 3, 7, 15, 30, 60, 120, 240]  # days of rainfall memory in the basis
HORIZONS = [1, 7, 30, 90]
TEST_YEARS = [2017, 2018, 2019, 2020]
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]  # ridge penalty, as a fraction of n
COVER = 0.8
KERNEL_DAYS = 365
PUMP_HALFLIVES = [7, 60]
SEAS = ["sin", "cos"]


def load(path):
    d = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["Date"])  # Canneto ends in blank rows
    d.index = pd.to_datetime(d.pop("Date"), dayfirst=True)
    targets = d[[c for c in d if c.startswith(TARGET_PREFIXES)]]
    # shortcut: exact 0 in a level/flow sensor is treated as a logging dropout; a real dry spring would be lost
    targets = targets.replace(0, np.nan)
    # total daily extraction (m3); sign conventions differ between files, so use magnitude
    pumping = d.filter(like="Volume").abs().sum(axis=1, min_count=1)
    return targets, d.filter(like="Rainfall").mean(axis=1), d.filter(like="Temperature").mean(axis=1), pumping


def alpha(h):
    return 1 - 0.5 ** (1 / h)  # EWMA weight whose influence halves every h days


def ewm(s, h):
    return s.ewm(alpha=alpha(h), adjust=False).mean()


def rain_bank(rain):
    return pd.DataFrame({f"rain_hl{h}": ewm(rain, h) for h in HALFLIVES})


def pump_bank(pumping):
    return pd.DataFrame({f"pump_hl{h}": ewm(pumping, h) for h in PUMP_HALFLIVES})


def season(index):
    doy = 2 * np.pi * index.dayofyear / 365.25
    return pd.DataFrame({"sin": np.sin(doy), "cos": np.cos(doy)}, index=index)


def features(y, rain, temp, pumping=None):
    X = rain_bank(rain).join(season(y.index))
    if temp.notna().any():
        X["temp_hl7"], X["temp_hl60"] = ewm(temp, 7), ewm(temp, 60)
    if pumping is not None:
        X = X.join(pump_bank(pumping))
    return X.assign(y=y, dy7=y - y.shift(7), dy30=y - y.shift(30))


def ridge(X, y, lam):
    """Closed-form ridge on standardised X. Returns (predict, raw-scale coefficients)."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z, ym = (X - mu) / sd, y.mean()
    b = np.linalg.solve(Z.T @ Z + lam * len(y) * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return (lambda Xn: (Xn - mu) / sd @ b + ym), b / sd


def best_ridge(Xtr, ytr, Xca, yca):
    fits = [ridge(Xtr, ytr, lam) for lam in LAMBDAS]
    return min(fits, key=lambda f: np.abs(f[0](Xca) - yca).mean())[0]


def fit(data, cal_start, cal_end, h):
    """Train on labels seen before cal_start, tune + conformal-calibrate on [cal_start, cal_end)."""
    label_day = data.index + pd.Timedelta(days=h)
    tr = data[label_day < cal_start]  # purge rows whose label falls after the cut
    ca = data[(data.index >= cal_start) & (label_day < cal_end)]
    if len(tr) < 730 or len(ca) < 90:
        return None
    cols = [c for c in data if c != "_target"]
    split = lambda df, c: (df[c].to_numpy(), df["_target"].to_numpy())
    model = best_ridge(*split(tr, cols), *split(ca, cols))
    seasonal = best_ridge(*split(tr, SEAS), *split(ca, SEAS))
    resid = np.abs(model(ca[cols].to_numpy()) - ca["_target"].to_numpy())
    q = np.quantile(resid, min(1, np.ceil((len(ca) + 1) * COVER) / len(ca)))
    return cols, model, seasonal, q


def dataset(y, rain, temp, pumping, h):
    """Predict the h-day change y[t+h]-y[t]; persistence is the zero-change special case."""
    X = features(y, rain, temp, pumping)
    return X.dropna(), X.assign(_target=y.shift(-h) - y).dropna()


def backtest(y, rain, temp, h, pumping=None):
    data = dataset(y, rain, temp, pumping, h)[1]
    out = []
    for year in TEST_YEARS:
        start = pd.Timestamp(year, 1, 1)
        te = data[(data.index >= start) & (data.index < start + pd.DateOffset(years=1))]
        f = fit(data, start - pd.DateOffset(years=1), start, h)
        if f is None or len(te) < 30:
            continue
        cols, model, seasonal, q = f
        err = model(te[cols].to_numpy()) - te["_target"].to_numpy()
        out.append(pd.DataFrame({"year": year, "err_model": err, "err_persist": -te["_target"].to_numpy(),
                                 "err_seasonal": seasonal(te[SEAS].to_numpy()) - te["_target"].to_numpy(),
                                 "covered": np.abs(err) <= q, "width": 2 * q}, index=te.index))
    return pd.concat(out) if out else None


def forecast(y, rain, temp, h, pumping=None):
    """Forecast from the last day with complete inputs, calibrated on the most recent labelled year."""
    feats, data = dataset(y, rain, temp, pumping, h)
    if data.empty:
        return None
    cal_end = data.index[-1] + pd.Timedelta(days=h + 1)
    f = fit(data, cal_end - pd.DateOffset(years=1), cal_end, h)
    if f is None:
        return None
    cols, model, _, q = f
    origin = feats.index[-1]
    point = feats["y"].iloc[-1] + model(feats[cols].iloc[[-1]].to_numpy())[0]
    return {"origin_date": origin.date(), "horizon_days": h, "target_date": (origin + pd.Timedelta(days=h)).date(),
            "last_observed": feats["y"].iloc[-1], "forecast": point,
            # symmetric conformal band: clip at 0 for series that are never negative (flows, lake level)
            "lo80": max(point - q, 0) if y.min() >= 0 else point - q, "hi80": point + q}


def memory_kernel(y, rain, pumping=None):
    """Rainfall impulse response of the sensor level (units per mm, by lag in days), and with pumping
    supplied, the level change per extra 1000 m3/day of sustained extraction."""
    trend = pd.Series(np.arange(len(y)) / 365.25, index=y.index, name="trend")
    X = rain_bank(rain).join(season(y.index)).join(trend)
    if pumping is not None:
        X = X.join(pump_bank(pumping))
    data = X.assign(_y=y).dropna()
    X, t = data.drop(columns="_y").to_numpy(), data["_y"].to_numpy()
    cut = int(len(t) * 0.8)  # choose the penalty on the last 20%, then refit on everything
    # descriptive fit: the two heaviest penalties would let a trend shift in the hold-out null the kernel
    lam = min(LAMBDAS[:-2], key=lambda l: np.abs(ridge(X[:cut], t[:cut], l)[0](X[cut:]) - t[cut:]).mean())
    predict, coef = ridge(X, t, lam)
    lags = np.arange(KERNEL_DAYS)
    kernel = sum(c * alpha(h) * (1 - alpha(h)) ** lags for c, h in zip(coef[:len(HALFLIVES)], HALFLIVES))
    r2 = 1 - ((predict(X) - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    # an EWMA of a constant is that constant, so a sustained step moves the level by the summed coefficients
    pump_effect = 1000 * coef[-len(PUMP_HALFLIVES):].sum() if pumping is not None else np.nan
    return kernel, r2, pump_effect, len(t)


def kernel_summary(kernel):
    mass = np.cumsum(np.abs(kernel)) / np.abs(kernel).sum()
    peak = int(np.argmax(np.abs(kernel)))
    return {"peak_lag_days": peak, "half_memory_days": int(np.searchsorted(mass, 0.5)),
            "rain_raises_level": bool(kernel[peak] > 0),
            # peak at the last lag means the response is still growing at one year: not resolvable here
            "beyond_one_year": peak == len(kernel) - 1}


def scores(bt):
    mae, rmse = bt.filter(like="err_").abs().mean(), np.sqrt((bt.filter(like="err_") ** 2).mean())
    return {"n_test_days": len(bt), "mae_model": mae.err_model, "mae_persistence": mae.err_persist,
            "mae_seasonal": mae.err_seasonal, "rmse_model": rmse.err_model, "rmse_persistence": rmse.err_persist,
            "rmse_seasonal": rmse.err_seasonal,
            "skill_vs_persistence": 1 - mae.err_model / mae.err_persist,
            "skill_vs_seasonal": 1 - mae.err_model / mae.err_seasonal,
            "coverage80": bt.covered.mean(), "interval_width": bt.width.mean()}


def run():
    OUT.mkdir(exist_ok=True)
    skill, memory, forecasts, kernels = [], [], [], {}
    for path in sorted(DATA.glob("*.csv")):
        body = path.stem.replace("Water_Spring_", "Spring_")
        targets, rain, temp, pumping = load(path)
        pumping = pumping if pumping.notna().any() else None
        for name, y in targets.items():
            if y.notna().sum() < 3 * 365:
                continue
            row = {"water_body": body, "sensor": name}
            kernel, r2, _, _ = memory_kernel(y, rain)
            kernels[f"{body} / {name}"] = kernel
            mem = {**row, "level_r2": round(r2, 3), **kernel_summary(kernel)}
            if pumping is not None:
                pk, pr2, effect, n = memory_kernel(y, rain, pumping)
                mem |= {"pump_fit_days": n, "pump_fit_r2": round(pr2, 3), "level_change_per_1000m3_day": effect,
                        "rain_raises_level_pump_controlled": bool(pk[np.argmax(np.abs(pk))] > 0)}
            memory.append(mem)
            for h in HORIZONS:
                base = backtest(y, rain, temp, h)
                if base is None:
                    continue
                s = {**row, "horizon_days": h, **scores(base)}
                with_pump = backtest(y, rain, temp, h, pumping) if pumping is not None else None
                if with_pump is not None:  # compare on the same test days only
                    common = base.index.intersection(with_pump.index)
                    a, b = base.loc[common].err_model.abs().mean(), with_pump.loc[common].err_model.abs().mean()
                    s |= {"pump_compare_days": len(common), "pumping_gain": 1 - b / a}
                skill.append(s)
                use_pump = with_pump is not None and s["pumping_gain"] > 0
                fc = forecast(y, rain, temp, h, pumping if use_pump else None)
                if fc:
                    forecasts.append({**row, **fc, "uses_pumping": use_pump})
    skill, memory, forecasts = (pd.DataFrame(x).round(4) for x in (skill, memory, forecasts))
    skill.to_csv(OUT / "skill.csv", index=False)
    memory.to_csv(OUT / "memory.csv", index=False)
    forecasts.to_csv(OUT / "forecasts.csv", index=False)
    plot(skill, kernels, memory)
    return skill, memory, forecasts


def plot(skill, kernels, memory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    med = skill.groupby("horizon_days")[["skill_vs_persistence", "skill_vs_seasonal"]].median()
    for col, label in [("skill_vs_persistence", "vs persistence"), ("skill_vs_seasonal", "vs seasonal persistence")]:
        a.plot(med.index, med[col], marker="o", label=label)
    a.axhline(0, color="grey", lw=0.8)
    a.set(xscale="log", xticks=HORIZONS, xticklabels=HORIZONS, xlabel="forecast horizon (days)",
          ylabel="median MAE skill across sensors", title="Where the model beats the naive forecasts")
    a.legend(frameon=False)
    best = memory.loc[memory.groupby("water_body").level_r2.idxmax()]  # one clear curve per water body
    for body, sensor in zip(best.water_body, best.sensor):
        k = kernels[f"{body} / {sensor}"]
        b.plot(k / np.abs(k).max(), lw=1.5, label=f"{body} ({sensor.split('_')[-1]})")
    b.axhline(0, color="grey", lw=0.8)
    b.set(xscale="symlog", xlim=(0, KERNEL_DAYS), xlabel="days after rainfall",
          ylabel="response, scaled to peak", title="Learned rainfall impulse response (best-fit sensor per water body)")
    b.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "overview.png", dpi=150)


if __name__ == "__main__":
    skill, memory, forecasts = run()
    pd.set_option("display.width", 250)
    print(memory.to_string(index=False))
    print(skill.groupby("horizon_days")[["skill_vs_persistence", "skill_vs_seasonal", "coverage80"]].median())

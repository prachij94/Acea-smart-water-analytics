"""Recharge-memory forecasting for the Acea water bodies.

For every level/flow sensor in the raw Kaggle files this script
  1. learns a rainfall impulse response (how many days until rain shows up in
     the sensor, and how long it lingers) from a ridge fit on a bank of
     exponentially-weighted rainfall memories;
  2. forecasts the sensor 1, 7, 30 and 90 days ahead using only what is known
     on the forecast day (no future rain), and scores it against persistence
     and seasonal persistence in a year-by-year rolling-origin backtest;
  3. attaches split-conformal 80% intervals and checks their real coverage.

Usage: python recharge.py            -> writes results/*.csv and results/*.png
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


def load(path):
    d = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["Date"])  # Canneto ends in blank rows
    d.index = pd.to_datetime(d.pop("Date"), dayfirst=True)
    targets = d[[c for c in d if c.startswith(TARGET_PREFIXES)]]
    # shortcut: exact 0 in a level/flow sensor is treated as a logging dropout; a real dry spring would be lost
    targets = targets.replace(0, np.nan)
    return targets, d.filter(like="Rainfall").mean(axis=1), d.filter(like="Temperature").mean(axis=1)


def alpha(h):
    return 1 - 0.5 ** (1 / h)  # EWMA weight whose influence halves every h days


def rain_bank(rain):
    return pd.DataFrame({f"rain_hl{h}": rain.ewm(alpha=alpha(h), adjust=False).mean() for h in HALFLIVES})


def season(index):
    doy = 2 * np.pi * index.dayofyear / 365.25
    return pd.DataFrame({"sin": np.sin(doy), "cos": np.cos(doy)}, index=index)


def features(y, rain, temp):
    X = rain_bank(rain).join(season(y.index))
    if temp.notna().any():
        X["temp_hl7"] = temp.ewm(alpha=alpha(7), adjust=False).mean()
        X["temp_hl60"] = temp.ewm(alpha=alpha(60), adjust=False).mean()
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


def backtest(y, rain, temp, h):
    """Predict the h-day change y[t+h]-y[t]; persistence is the zero-change special case."""
    data = features(y, rain, temp).assign(_target=y.shift(-h) - y).dropna()
    seas = ["sin", "cos"]
    out = []
    for year in TEST_YEARS:
        start = pd.Timestamp(year, 1, 1)
        cal_start, label_day = start - pd.DateOffset(years=1), data.index + pd.Timedelta(days=h)
        tr = data[label_day < cal_start]  # purge rows whose label falls after the cut
        ca = data[(data.index >= cal_start) & (label_day < start)]
        te = data[(data.index >= start) & (data.index < start + pd.DateOffset(years=1))]
        if len(tr) < 730 or len(ca) < 90 or len(te) < 30:
            continue
        cols = [c for c in data if c != "_target"]
        split = lambda df, c: (df[c].to_numpy(), df["_target"].to_numpy())
        model = best_ridge(*split(tr, cols), *split(ca, cols))
        seasonal = best_ridge(*split(tr, seas), *split(ca, seas))
        resid_ca = np.abs(model(ca[cols].to_numpy()) - ca["_target"].to_numpy())
        q = np.quantile(resid_ca, min(1, np.ceil((len(ca) + 1) * COVER) / len(ca)))
        Xte, yte = split(te, cols)
        err = np.abs(model(Xte) - yte)
        out.append(pd.DataFrame({"year": year, "err_model": err, "err_persist": np.abs(yte),
                                 "err_seasonal": np.abs(seasonal(te[seas].to_numpy()) - yte),
                                 "covered": err <= q, "width": 2 * q}))
    return pd.concat(out) if out else None


def memory_kernel(y, rain):
    """Rainfall impulse response of the sensor level (units per mm, by lag in days)."""
    bank = rain_bank(rain)
    trend = pd.Series(np.arange(len(y)) / 365.25, index=y.index, name="trend")
    data = bank.join(season(y.index)).join(trend).assign(_y=y).dropna()
    X, t = data.drop(columns="_y").to_numpy(), data["_y"].to_numpy()
    cut = int(len(t) * 0.8)  # choose the penalty on the last 20%, then refit on everything
    # descriptive fit: the two heaviest penalties would let a trend shift in the hold-out null the kernel
    lam = min(LAMBDAS[:-2], key=lambda l: np.abs(ridge(X[:cut], t[:cut], l)[0](X[cut:]) - t[cut:]).mean())
    predict, coef = ridge(X, t, lam)
    lags = np.arange(KERNEL_DAYS)
    kernel = sum(c * alpha(h) * (1 - alpha(h)) ** lags for c, h in zip(coef[:len(HALFLIVES)], HALFLIVES))
    r2 = 1 - ((predict(X) - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    return kernel, r2


def kernel_summary(kernel):
    mass = np.cumsum(np.abs(kernel)) / np.abs(kernel).sum()
    peak = int(np.argmax(np.abs(kernel)))
    return {"peak_lag_days": peak, "half_memory_days": int(np.searchsorted(mass, 0.5)),
            "rain_raises_level": bool(kernel[peak] > 0),
            # peak at the last lag means the response is still growing at one year: not resolvable here
            "beyond_one_year": peak == len(kernel) - 1}


def run():
    OUT.mkdir(exist_ok=True)
    skill, memory, kernels = [], [], {}
    for path in sorted(DATA.glob("*.csv")):
        body = path.stem.replace("Water_Spring_", "Spring_")
        targets, rain, temp = load(path)
        for name, y in targets.items():
            if y.notna().sum() < 3 * 365:
                continue
            kernel, r2 = memory_kernel(y, rain)
            kernels[f"{body} / {name}"] = kernel
            memory.append({"water_body": body, "sensor": name, "level_r2": round(r2, 3), **kernel_summary(kernel)})
            for h in HORIZONS:
                bt = backtest(y, rain, temp, h)
                if bt is None:
                    continue
                m = bt[["err_model", "err_persist", "err_seasonal"]].mean()
                skill.append({"water_body": body, "sensor": name, "horizon_days": h, "n_test_days": len(bt),
                              "mae_model": m.err_model, "mae_persistence": m.err_persist,
                              "mae_seasonal": m.err_seasonal,
                              "skill_vs_persistence": 1 - m.err_model / m.err_persist,
                              "skill_vs_seasonal": 1 - m.err_model / m.err_seasonal,
                              "coverage80": bt.covered.mean(), "interval_width": bt.width.mean()})
    skill, memory = pd.DataFrame(skill).round(4), pd.DataFrame(memory)
    skill.to_csv(OUT / "skill.csv", index=False)
    memory.to_csv(OUT / "memory.csv", index=False)
    plot(skill, kernels, memory)
    return skill, memory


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
    skill, memory = run()
    pd.set_option("display.width", 200)
    print(memory.to_string(index=False))
    print(skill.groupby("horizon_days")[["skill_vs_persistence", "skill_vs_seasonal", "coverage80"]].median())

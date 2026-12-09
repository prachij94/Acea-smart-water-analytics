import numpy as np
import pandas as pd

import recharge as rc


def test_rain_bank_impulse_matches_kernel_formula():
    # pandas seeds the EWMA with the first value, so put the impulse after day 0
    rain = pd.Series(np.r_[0.0, 1.0, np.zeros(98)], index=pd.date_range("2000-01-01", periods=100))
    a = rc.alpha(30)
    np.testing.assert_allclose(rc.rain_bank(rain)["rain_hl30"].to_numpy()[1:], a * (1 - a) ** np.arange(99))


def test_memory_kernel_recovers_known_recharge_halflife():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-01", periods=6 * 365)
    rain = pd.Series(rng.exponential(5, len(idx)) * (rng.random(len(idx)) < 0.3), index=idx)
    level = 5 * rain.ewm(alpha=rc.alpha(30), adjust=False).mean() + rng.normal(0, 0.05, len(idx))
    kernel, r2, _, _ = rc.memory_kernel(level, rain)
    s = rc.kernel_summary(kernel)
    assert r2 > 0.9 and s["rain_raises_level"] and not s["beyond_one_year"]
    assert 20 <= s["half_memory_days"] <= 45


def test_backtest_runs_on_real_file_and_reports_sane_coverage():
    targets, rain, temp, _ = rc.load(rc.DATA / "River_Arno.csv")
    bt = rc.backtest(targets["Hydrometry_Nave_di_Rosano"], rain, temp, h=7)
    assert set(bt.year) == set(rc.TEST_YEARS)
    assert 0.6 < bt.covered.mean() <= 1


def test_memory_kernel_recovers_known_pumping_effect():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2000-01-01", periods=6 * 365)
    rain = pd.Series(rng.exponential(5, len(idx)) * (rng.random(len(idx)) < 0.3), index=idx)
    pump = pd.Series(5000 + np.cumsum(rng.normal(0, 50, len(idx))), index=idx)  # slowly drifting extraction
    level = (5 * rain.ewm(alpha=rc.alpha(30), adjust=False).mean()
             - 0.002 * pump.ewm(alpha=rc.alpha(60), adjust=False).mean() + rng.normal(0, 0.05, len(idx)))
    *_, effect, _ = rc.memory_kernel(level, rain, pump)
    assert -2.5 < effect < -1.5  # true: -2 m per extra 1000 m3/day


def test_forecast_starts_at_last_observation_with_ordered_interval():
    targets, rain, temp, _ = rc.load(rc.DATA / "Lake_Bilancino.csv")
    y = targets["Lake_Level"]
    fc = rc.forecast(y, rain, temp, h=30)
    assert fc["origin_date"] == y.dropna().index[-1].date()
    assert fc["lo80"] < fc["forecast"] < fc["hi80"]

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
    kernel, r2 = rc.memory_kernel(level, rain)
    s = rc.kernel_summary(kernel)
    assert r2 > 0.9 and s["rain_raises_level"] and not s["beyond_one_year"]
    assert 20 <= s["half_memory_days"] <= 45


def test_backtest_runs_on_real_file_and_reports_sane_coverage():
    targets, rain, temp = rc.load(rc.DATA / "River_Arno.csv")
    bt = rc.backtest(targets["Hydrometry_Nave_di_Rosano"], rain, temp, h=7)
    assert set(bt.year) == set(rc.TEST_YEARS)
    assert 0.6 < bt.covered.mean() <= 1

"""
features.py -> from daily prices to weekly returns, and the measures built on them.

PART 1. Weekly returns and market betas (used by the data audit).
PART 2: baskets, target, predictors and the full weekly dataset (03_build_dataset),
        and the chronological hold-out split (used from 04_explore on).
Code written with the assistance of Claude (Anthropic, Claude Opus 5.5);
Typing, review and additional annotations by the author.
"""
import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
# 1. Weekly data
# ---------------------------------------------------------------------------
def weekly_last(df):
    """Last available value of each week ending on Friday (config.WEEK_END).

    If the Friday is a holiday, the last earlier trading day of the week is used.
    """
    return df.resample(config.WEEK_END).last()


def log_returns(prices):
    """Log return between two consecutive rows: ln(P_t / P_t-1)."""
    return np.log(prices).diff()

# ---------------------------------------------------------------------------
# 2. Market betas
# ---------------------------------------------------------------------------
def betas(returns, market):
    """Beta of each column on the market (OLS slope).

    Each beta uses only the weeks where both the stock and the market exist.
    """
    out = {}
    for col in returns.columns:
        pair = pd.concat([returns[col], market], axis=1, sort=True).dropna()
        y, x = pair.iloc[:, 0], pair.iloc[:, 1]
        out[col] = y.cov(x) / x.var() if len(pair) > 2 else np.nan
    return pd.Series(out, name="beta")


def rolling_betas(returns, market, window):
    """Betas re-estimated every week over the last `window` weeks."""
    cov = returns.rolling(window).cov(market)
    return cov.div(market.rolling(window).var(), axis=0)

# ===========================================================================
# PART 2 - the weekly dataset
# ===========================================================================

# ---------------------------------------------------------------------------
# 3. Observation day of each predictor
# ---------------------------------------------------------------------------
WEEKDAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")


def weekly_on_or_before(daily, weekday):
    """Last value of each week observed on or before `weekday` ("MON" ... "FRI").

    Used to stop a series at the last day it is known before the Swiss close:
    "THU" for the VIX (closes after SIX), "FRI" for the ECB fixing.
    If that day is a holiday, the last earlier day of the same week is used.
    """
    keep = daily.index.day_of_week <= WEEKDAYS.index(weekday)
    return weekly_last(daily.loc[keep])

# ---------------------------------------------------------------------------
# 4. Baskets and target
# ---------------------------------------------------------------------------
def basket_returns(weekly_returns, defensive, cyclical):
    """Equal-weighted weekly log return of each basket.

    skipna=False: a basket return exists only if ALL its stocks have a return
    that week (no silent average over 3 stocks).
    """
    return pd.DataFrame({
        "defensive": weekly_returns[list(defensive)].mean(axis=1, skipna=False),
        "cyclical": weekly_returns[list(cyclical)].mean(axis=1, skipna=False),
    })


def make_target(baskets):
    """Spread of week t, spread of week t+1, and the target built on t+1.

    The row of week t holds the outcome of the NEXT week: this is the only
    place in the project where information from the future is used, on purpose.
    """
    spread = baskets["defensive"] - baskets["cyclical"]
    spread_next = spread.shift(-1)
    target = (spread_next > 0).astype(float).where(spread_next.notna())
    return pd.DataFrame({"spread": spread, "spread_next": spread_next,
                         config.TARGET: target})

# ---------------------------------------------------------------------------
# 5. Predictors (all known at the Friday close of week t)
# ---------------------------------------------------------------------------
def make_predictors(eurchf_daily, vix_daily, snb_daily):
    """The model inputs of config.FEATURES, one row per week (Friday)."""
    eurchf = weekly_on_or_before(eurchf_daily, config.EURCHF_OBS_DAY)
    vix = weekly_on_or_before(vix_daily, config.VIX_OBS_DAY)
    snb = weekly_on_or_before(snb_daily, "FRI")

    eurchf_ret = log_returns(eurchf)
    vix_change = log_returns(vix)
    X = pd.concat({
        "eurchf_ret": eurchf_ret,
        "eurchf_ret_4w": eurchf_ret.rolling(config.AVG_WINDOW).mean(),
        "vix_level": vix,
        "vix_change": vix_change,
        "vix_change_4w": vix_change.rolling(config.AVG_WINDOW).mean(),
        "snb_change_13w": snb.diff(config.RATE_CHANGE_WINDOW),
        "vix_high": (vix > config.VIX_THRESHOLD).astype(float).where(vix.notna()),
    }, axis=1, sort=True)

    start, end = config.EURCHF_FLOOR
    X["eurchf_floor"] = ((X.index >= start) & (X.index <= end)).astype(float)

    assert list(X.columns) == list(config.FEATURES), "Features differ from config.FEATURES"
    return X

# ---------------------------------------------------------------------------
# 6. Crisis flag (robustness only, never a model input)
# ---------------------------------------------------------------------------
def crisis_flags(index):
    """1 if the TARGET week (t+1, Monday to Friday) overlaps a dated crisis window."""
    next_friday = index + pd.Timedelta(weeks=1)
    next_monday = next_friday - pd.Timedelta(days=4)
    flag = np.zeros(len(index), dtype=bool)
    for start, end in config.CRISIS_WINDOWS.values():
        flag |= (next_monday <= pd.Timestamp(end)) & (next_friday >= pd.Timestamp(start))
    return pd.Series(flag.astype(int), index=index, name="crisis_dated")

# ---------------------------------------------------------------------------
# 7. Full weekly dataset
# ---------------------------------------------------------------------------
def build_dataset(stocks_daily, eurchf_daily, vix_daily, snb_daily,
                  defensive=config.DEFENSIVE, cyclical=config.CYCLICAL):
    """Predictors of week t + target of week t+1, on the study period.

    The baskets are arguments so that the robustness stage can rebuild the
    dataset with other baskets (leave-one-out, BKW swap) with the same code.
    """
    weekly = log_returns(weekly_last(stocks_daily))
    target = make_target(basket_returns(weekly, defensive, cyclical))
    X = make_predictors(eurchf_daily, vix_daily, snb_daily)

    data = pd.concat([X, target], axis=1, sort=True)
    data = data.loc[config.SAMPLE_START:config.SAMPLE_END].dropna()
    data["crisis_dated"] = crisis_flags(data.index)
    for col in ["vix_high", "eurchf_floor", config.TARGET]:
        data[col] = data[col].astype(int)
    return data

# ---------------------------------------------------------------------------
# 8. Chronological hold-out split
# ---------------------------------------------------------------------------
def holdout_split(data):
    """First weeks for training and validation, last HOLDOUT_FRACTION for the final test.

    Chronological, never shuffled: the hold-out is the most recent period.
    """
    n_train = int(len(data) * (1 - config.HOLDOUT_FRACTION))
    return data.iloc[:n_train], data.iloc[n_train:]
    
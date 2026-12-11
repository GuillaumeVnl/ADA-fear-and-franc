"""
features.py -> from daily prices to weekly returns, and the measures built on them.

PART 1. Weekly returns and market betas (used by the data audit).
The target and the predictors are added in the next stage (03_build_dataset).

Code written with the assistance of Claude (Anthropic, Claude Opus 5.5);
typed, reviewed and annotated by the author.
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
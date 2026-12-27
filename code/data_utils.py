"""
data_utils.py -> downloading, checking, saving and loading the raw data.

Three sources:
    - Yahoo Finance (for stocks, VIX, SMI): NOT committed to the repository
      (Yahoo terms of use) -> downloaded by 01_get_data.ipynb;
  - ECB data portal (for EUR/CHF reference rate);
  - SNB data portal (for policy rate and former Libor target range).

Code written with the assistance of Claude (Anthropic, Claude Opus 5.5);
Typing, review and additional annotations by the author.
"""
import io

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import config
RAW_YAHOO = config.DATA_RAW / "yahoo" # ignored by Git (licence)
RAW_ECB = config.DATA_RAW / "ecb"
RAW_SNB = config.DATA_RAW / "snb"

# Base addresses of the two official data portals
ECB_API = "https://data-api.ecb.europa.eu/service/data/"
SNB_API = "https://data.snb.ch/api/cube/"

# ---------------------------------------------------------------------------
# 1. Saving and loading
# ---------------------------------------------------------------------------
def save_series(df, path):
    """Save a date-indexed DataFrame to CSV, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="date")
    print(f"Saved {path.relative_to(config.ROOT)} ({len(df)} rows)")


def load_series(path):
    """Load a CSV written by save_series, with a proper date index."""
    return pd.read_csv(path, index_col="date", parse_dates=True)

# ---------------------------------------------------------------------------
# 2. Yahoo Finance
# ---------------------------------------------------------------------------
def download_yahoo(tickers, start, end):
    """Download adjusted daily closes from Yahoo Finance.

    Stops with an error if any ticker came back empty: yfinance only prints
    a warning in that case, which is too easy to miss.
    """
    tickers = list(tickers)
    raw = yf.download(tickers, start=start, end=end,
                      auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.Series):            # happens with a single ticker
        close = close.to_frame(name=tickers[0])
    if close.index.tz is not None:              # keep plain calendar dates
        close.index = close.index.tz_localize(None)

    failed = [t for t in tickers if t not in close.columns or close[t].isna().all()]
    if failed:
        raise ValueError(f"Yahoo download failed for: {failed}")
    return close[tickers].sort_index()

# ---------------------------------------------------------------------------
# 3. Generic download from an official data portal
# ---------------------------------------------------------------------------
def fetch_text(url, params=None):
    """Download a web resource as text; stop with a clear error if it fails."""
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    return response.text

# ---------------------------------------------------------------------------
# 4. Quick quality summary
# ---------------------------------------------------------------------------
def summarize(df):
    """One row per series: first/last valid date, observations, inner gaps."""
    def inner_gaps(s):
        s = s.loc[s.first_valid_index():s.last_valid_index()]
        return int(s.isna().sum())

    return pd.DataFrame({
        "first_date": df.apply(lambda s: s.first_valid_index()),
        "last_date": df.apply(lambda s: s.last_valid_index()),
        "n_obs": df.count(),
        "inner_gaps": df.apply(inner_gaps),
    })


def extreme_days(prices):
    """Worst and best daily return of each series, with their dates."""
    daily = prices.pct_change(fill_method=None)
    return pd.DataFrame({
        "worst_day": daily.idxmin(),
        "worst_return": daily.min(),
        "best_day": daily.idxmax(),
        "best_return": daily.max(),
    })



# ---------------------------------------------------------------------------
# 5. ECB: EUR/CHF reference rate
# ---------------------------------------------------------------------------
def download_ecb_eurchf(start, end):
    """Daily ECB reference rate (CHF per 1 EUR), fixed around 14:10 CET."""
    flow, key = config.ECB_EURCHF_SERIES.split(".", 1)
    text = fetch_text(ECB_API + flow + "/" + key,
                      params={"format": "csvdata",
                              "startPeriod": start, "endPeriod": end})
    df = pd.read_csv(io.StringIO(text), usecols=["TIME_PERIOD", "OBS_VALUE"],
                     parse_dates=["TIME_PERIOD"])
    eurchf = df.set_index("TIME_PERIOD")["OBS_VALUE"].sort_index()
    return eurchf.to_frame(name="EURCHF")



# ---------------------------------------------------------------------------
# 6. SNB: raw cubes and the spliced SNB rate
# ---------------------------------------------------------------------------
def download_snb_cube(cube, path):
    """Download a whole SNB cube and save the file exactly as published."""
    text = fetch_text(SNB_API + cube + "/data/csv/en")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Saved {path.relative_to(config.ROOT)}")


def load_snb_cube(path):
    """Read a saved SNB cube: 3 header lines, ';' separator, long format.

    Returns a wide table: one row per date (text), one column per series.
    """
    df = pd.read_csv(path, sep=";", skiprows=3)
    return df.pivot(index="Date", columns="D0", values="Value")


def build_snb_rate(official, daily):
    """Daily SNB rate: midpoint of the Libor target range, then the policy rate.

    The monthly cube gives the levels of the range; the exact day of each
    change comes from config.SNB_RANGE_CHANGE_DATES. A check makes sure that
    the cube and the list of dates describe the same changes.
    """
    mid = ((official["UG0"] + official["OG0"]) / 2).dropna()   # monthly, 'YYYY-MM'

    # Check: months where the cube changes == months of the listed dates
    first_month = config.SNB_RANGE_CHANGE_DATES[0][:7]
    window = mid.loc[first_month:]
    cube_months = [first_month] + list(window[window.diff() != 0].index[1:])
    listed_months = [d[:7] for d in config.SNB_RANGE_CHANGE_DATES]
    assert cube_months == listed_months, (
        f"SNB cube changes {cube_months} do not match listed dates {listed_months}")

    # One step per announcement day, level read from the cube
    steps = pd.Series({pd.Timestamp(d): mid.loc[d[:7]]
                       for d in config.SNB_RANGE_CHANGE_DATES})

    # Daily SNB policy rate from its first day on
    policy = daily["LZ"].dropna()
    policy.index = pd.to_datetime(policy.index)
    start = pd.Timestamp(config.SNB_POLICY_RATE_START)

    days = pd.date_range(steps.index[0], policy.index.max(), freq="D")
    rate = steps.reindex(days).ffill()
    rate.loc[start:] = policy.reindex(days).ffill().loc[start:]
    return rate.to_frame(name="snb_rate")



# ---------------------------------------------------------------------------
# 7. Data fingerprint (Yahoo data are re-downloaded by whoever runs the code)
# ---------------------------------------------------------------------------
def fingerprint(df):
    """Dates, counts and daily-return statistics of each series.

    Built on returns, not price levels: Yahoo rescales past adjusted prices
    whenever a new dividend is paid, but returns stay the same.
    """
    returns = np.log(df).diff()
    fp = summarize(df)
    fp["mean_return"] = returns.mean()
    fp["std_return"] = returns.std()
    return fp


def compare_fingerprints(current, reference, tol=1e-6):
    """List every difference between a new fingerprint and the saved one."""
    issues = []
    for ticker in reference.index:
        if ticker not in current.index:
            issues.append(f"{ticker}: missing")
            continue
        cur, ref = current.loc[ticker], reference.loc[ticker]
        for col in ["first_date", "last_date", "n_obs", "inner_gaps"]:
            if str(cur[col])[:10] != str(ref[col])[:10]:
                issues.append(f"{ticker}: {col} {ref[col]} -> {cur[col]}")
        for col in ["mean_return", "std_return"]:
            if abs(cur[col] - ref[col]) > tol:
                issues.append(f"{ticker}: {col} {ref[col]:.6f} -> {cur[col]:.6f}")
    return issues
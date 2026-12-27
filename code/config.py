"""
config.py -> where every fixed choice of the study can be found.

All decisions below were taken BEFORE looking at any model results.

Code written with the assistance of Claude (Anthropic, Claude Opus 5.5)
Typing, review and additional annotations by the author.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Paths (relative to the project root)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------
# 2. Sample period
# ---------------------------------------------------------------------------
DOWNLOAD_START = "2009-09-01"   # approx. 3 months before the sample -> room for 13-week lags
SAMPLE_START = "2010-01-01"     # first week used in the analysis
SAMPLE_END = "2026-10-31"       # last week used in the analysis  
DOWNLOAD_END = "2026-11-01"     # yfinance excludes the end date -> data up to 31.10.26

# Betas measured BEFORE the sample, so that the basket classification
# can be checked without using any information from 2010-2026
AUDIT_DOWNLOAD_START = "2005-01-01"
PRESAMPLE_BETA = ("2005-01-01", "2009-12-31")
ROLLING_BETA_WEEKS = 104    # 2 year rolling window for time-varying betas

# ---------------------------------------------------------------------------
# 3. Universe (4 defensive vs 4 cyclical stocks, one sector each)
# ---------------------------------------------------------------------------
DEFENSIVE = {
    "NOVN.SW": "Novartis",          # Health care
    "NESN.SW": "Nestle",            # Consumer staples
    "SCMN.SW": "Swisscom",          # Telecommunications
    "SPSN.SW": "Swiss Prime Site",  # Real estate
}
CYCLICAL = {
    "UBSG.SW": "UBS",               # Financials
    "ABBN.SW": "ABB",               # Industrials
    "CFR.SW": "Richemont",          # Consumer Discretionary
    "SIKA.SW": "Sika",              # Materials
}
SECTORS = {
    "NOVN.SW": "Health care",
    "NESN.SW": "Consumer staples",
    "SCMN.SW": "Telecommunications",
    "SPSN.SW": "Real estate",
    "UBSG.SW": "Financials",
    "ABBN.SW": "Industrials",
    "CFR.SW": "Consumer discretionary",
    "SIKA.SW": "Materials",
}
STOCKS = list(DEFENSIVE) + list(CYCLICAL)

# Other market series
VIX_TICKER = "^VIX"                         # Yahoo Finance
MARKET_INDEX = "^SSMI"                      # SMI, used only to measure betas
ECB_EURCHF_SERIES = "EXR.D.CHF.EUR.SP00.A"  # ECB reference rate, CHF per 1 EUR


# SNB rate = midpoint of the 3-month Libor target range, then the SNB policy rate
SNB_OFFICIAL_CUBE = "snboffzisa"      # monthly -> Libor target range
SNB_DAILY_CUBE = "snbgwdzid"          # daily -> SNB policy rate and SARON
SNB_POLICY_RATE_START = "2019-06-13"  # first day of the SNB policy rate

# Announcement days of the Libor target-range changes (SNB press releases).
# The cube is monthly -> it gives the new LEVELS, these dates only fix the DAY.
SNB_RANGE_CHANGE_DATES = ("2009-03-12", "2011-08-03", "2014-12-18", "2015-01-15")

# Robustness variant -> swap the only contestable choice (Swiss Prime Site)
ROBUSTNESS_SWAP = {
    "out": "SPSN.SW",
    "in": "BKW.SW",                 # Utilities (listed only since 12.12.2011)
    "sample_start": "2012-01-01",
}

# Series downloaded ONLY for the data audit
AUDIT_ONLY = {
    "HOLN.SW": "Holcim -> excluded because Amrize spin-off was not adjusted (16.06.2025)",
    "EURCHF=X": "EUR/CHF from Yahoo -> replaced by ECB because dates shifted by one day",

}

# ---------------------------------------------------------------------------
# 4. Regimes and crisis definitions (fixed a priori, before any results)
# ---------------------------------------------------------------------------
VIX_THRESHOLD = 25.0

# EUR/CHF floor at 1.20 was announced 06.09.2011 and abandoned on the morning of 15.01.2015
# -> the floor was in force up to and including 14.01.2015
EURCHF_FLOOR = ("2011-09-06", "2015-01-14")

# For robustness only. Two independent definitions of a "crisis week":
#   mechanical -> weeks with VIX above VIX_THRESHOLD
#   dated windows -> known market events, dates fixed before any result
CRISIS_WINDOWS = {
    "snb_shock": ("2015-01-15", "2015-01-30"),
    "covid": ("2020-02-24", "2020-04-30"),
    "credit_suisse": ("2023-03-13", "2023-03-31"),
    "us_tariffs": ("2025-04-02", "2025-04-30"),
}

# Robustness only -> data-driven regimes (Gaussian mixture), fitted on training data only
N_REGIME_CLUSTERS = 2     # calm vs stress

MAX_CLUSTERS = 4            # the BIC compares 1 to 4 regimes

# Robustness only (permutation by blocks and other random seeds)
BLOCK_LENGTHS = (4, 13)     # one month is for the averages and one quarter is for the rate
N_SEEDS = 10                # refits of the forest and the MLP with other seeds

# ---------------------------------------------------------------------------
# 5. Feature construction
# ---------------------------------------------------------------------------
WEEK_END = "W-FRI"          # stock returns from Friday close to Friday close
VIX_OBS_DAY = "THU"         # VIX closes 22:15 CET, after SIX (17:30) -> we use Thursday
EURCHF_OBS_DAY = "FRI"      # ECB fixing 14:10 CET, published 16:00 CET -> before SIX close
AVG_WINDOW = 4              # 4-week averages (EUR/CHF return, VIX change)
RATE_CHANGE_WINDOW = 13 

# Model inputs, all known at the Friday close of week t (fixed before any result)
FEATURES = (
    "eurchf_ret",       # weekly log return of EUR/CHF (ECB Friday fixing)
    "eurchf_ret_4w",    # its average over the last 4 weeks
    "vix_level",        # VIX at the Thursday close
    "vix_change",       # weekly log change of the VIX
    "vix_change_4w",    # its average over the last 4 weeks
    "snb_change_13w",   # change of the SNB rate over the last 13 weeks (pp)
    "vix_high",         # regime dummy: VIX above VIX_THRESHOLD
    "eurchf_floor",     # regime dummy: EUR/CHF floor in force
)
TARGET = "defensive_wins_next"   # 1 if the defensive basket beats the cyclical one in week t+1    # 13-week change in the SNB policy rate

# ---------------------------------------------------------------------------
# 6. Models and evaluation
# ---------------------------------------------------------------------------
MODELS = ("logit", "tree", "random_forest", "mlp")  # k-NN (initially proposed) replaced by a small neural net
HOLDOUT_FRACTION = 0.20   # last 20% of weeks, scored once at the very end
N_VALIDATION_FOLDS = 8  # walk-forward tuning, 8 validation blocks...
VALIDATION_WEEKS = 52   # ..of one each year, at the end of the training weeks
N_TREES = 500   # trees in the random forest
N_PERMUTATIONS = 1000
RANDOM_SEED = 2026

# ---------------------------------------------------------------------------
# 7. Sanity checks -> run automatically every time this file is imported
# ---------------------------------------------------------------------------
assert len(DEFENSIVE) == len(CYCLICAL) == 4, "Baskets must be 4 vs 4"
assert not set(DEFENSIVE) & set(CYCLICAL), "A stock cannot be in both baskets"
assert set(SECTORS) == set(STOCKS), "Every stock needs exactly one sector"
assert len(set(SECTORS.values())) == len(STOCKS), "One sector per stock"
assert SAMPLE_START < SAMPLE_END, "Sample start must precede sample end"
assert PRESAMPLE_BETA[1] < SAMPLE_START, "Pre-sample betas must end before the sample"
for name, (start, end) in CRISIS_WINDOWS.items():
    assert start < end, f"Crisis window '{name}' ends before it starts"
assert list(SNB_RANGE_CHANGE_DATES) == sorted(SNB_RANGE_CHANGE_DATES), "SNB dates must be in order"
assert SNB_RANGE_CHANGE_DATES[-1] < SNB_POLICY_RATE_START, "Range changes precede the policy rate"
assert len(set(FEATURES)) == len(FEATURES), "Duplicate feature name"
assert TARGET not in FEATURES, "The target cannot be a feature"
assert 0 < HOLDOUT_FRACTION < 0.5, "The hold-out must be a minority of the weeks"
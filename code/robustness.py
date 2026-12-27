"""
Does the conclusion of 05_models depend on one particular choice?

Every check follows the same recipe: change ONE choice (weeks, baskets, regime
definition, seed), run the protocol of 05_models again, compare the AUCs.

Code written with the assistance of Claude (Anthropic, Claude Opus 5.6).
Typing, review and additional annotations by the author.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

import config
import data_utils as du
import evaluation as ev
import features as fe
import models as mo


# ---------------------------------------------------------------------------
# 1. The common recipe
# ---------------------------------------------------------------------------
def load_raw():
    """The four daily inputs of features.build_dataset."""
    stocks = du.load_series(du.RAW_YAHOO / "stocks.csv")
    vix = du.load_series(du.RAW_YAHOO / "market.csv")[config.VIX_TICKER]
    eurchf = du.load_series(du.RAW_ECB / "eurchf.csv")["EURCHF"]
    official = du.load_snb_cube(du.RAW_SNB / f"{config.SNB_OFFICIAL_CUBE}.csv")
    daily = du.load_snb_cube(du.RAW_SNB / f"{config.SNB_DAILY_CUBE}.csv")
    return stocks, eurchf, vix, du.build_snb_rate(official, daily)["snb_rate"]


def fit_all(train, features=config.FEATURES):
    """Tune and refit the four models on the training weeks as in 05_models."""
    X, y = train[list(features)], train[config.TARGET]
    return {name: mo.tune(name, X, y) for name in config.MODELS}


def score_all(variant, fitted, test, features=config.FEATURES):
    """One row per model -> AUC on the test weeks and p-value of the permutation test."""
    rows = []
    for name, model in fitted.items():
        proba = model.predict_proba(test[list(features)])[:, 1]
        auc, _, p_value = ev.permutation_test(test[config.TARGET], proba)
        rows.append({"variant": variant, "model": name, "auc": auc, "p": p_value, "weeks": len(test)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Other baskets
# ---------------------------------------------------------------------------
def basket_variants():
    defensive, cyclical = list(config.DEFENSIVE), list(config.CYCLICAL)
    variants = {}
    for ticker, company in {**config.DEFENSIVE, **config.CYCLICAL}.items():
        fewer_def = [t for t in defensive if t != ticker]
        fewer_cyc = [t for t in cyclical if t != ticker]
        variants[f"Without {company}"] = (fewer_def, fewer_cyc, config.SAMPLE_START)
    swap = config.ROBUSTNESS_SWAP
    swapped = [swap["in"] if t == swap["out"] else t for t in defensive]
    variants["Original baskets from 2012"] = (defensive, cyclical, swap["sample_start"])
    variants["BKW instead of Swiss Prime Site"] = (swapped, cyclical, swap["sample_start"])
    return variants


# ---------------------------------------------------------------------------
# 3. Regimes found by a Gaussian mixture
# ---------------------------------------------------------------------------
def fit_mixture(train, k=config.N_REGIME_CLUSTERS):
    """Gaussian mixture with k regimes of the VIX level, fitted on the training weeks only."""
    mixture = GaussianMixture(n_components=k, n_init=10, random_state=config.RANDOM_SEED)
    return mixture.fit(train[["vix_level"]])


def stress_regime(mixture, data):
    """1 if the week belongs to the regime with the highest average VIX else 0."""
    stress = mixture.means_[:, 0].argmax()
    labels = mixture.predict(data[["vix_level"]])
    return pd.Series((labels == stress).astype(int), index=data.index, name="gmm_stress")


# ---------------------------------------------------------------------------
# 4. Permutation by blocks
# ---------------------------------------------------------------------------
def block_permutation_p(y_true, proba, length, n=config.N_PERMUTATIONS, seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    blocks = [y[i:i + length] for i in range(0, len(y), length)]
    real = roc_auc_score(y, proba)
    shuffled = []
    for _ in range(n):
        order = rng.permutation(len(blocks))
        shuffled.append(roc_auc_score(np.concatenate([blocks[i] for i in order]), proba))
    return (1 + np.sum(np.array(shuffled) >= real)) / (n + 1)


# ---------------------------------------------------------------------------
# 5. Other random seeds
# --------------------------------------------------------------------------- 
def seed_aucs(fitted, train, test, features=config.FEATURES):
    """Hold-out AUC of the forest and the MLP refitted with other seeds using the same hyperparameters."""
    X, y = train[list(features)], train[config.TARGET]
    aucs = {}
    for name in ("random_forest", "mlp"):
        aucs[name] = []
        for i in range(config.N_SEEDS):
            model = clone(fitted[name].best_estimator_).set_params(model__random_state=config.RANDOM_SEED + i)
            proba = model.fit(X, y).predict_proba(test[list(features)])[:, 1]
            aucs[name].append(roc_auc_score(test[config.TARGET], proba))
    return pd.DataFrame(aucs)


# ---------------------------------------------------------------------------
# 6. Economic value
# ---------------------------------------------------------------------------
def strategy_returns(pred, spread_next):
    """Weekly return of the strategy before costs.

    Prediction 1: buy the defensive basket and sell the cyclical one.
    Prediction 0: the opposite position.
    """
    return np.where(np.asarray(pred) == 1, 1, -1) * spread_next


def strategy_table(returns):
    """Annualised return, volatility and Sharpe ratio and t-statistic."""
    rows = {}
    for name, r in returns.items():
        t_stat = r.mean() / (r.std() / np.sqrt(len(r)))
        sharpe = r.mean() / r.std() * np.sqrt(52)
        rows[name] = {"return_pa": r.mean() * 52, "vol_pa": r.std() * np.sqrt(52), "sharpe": sharpe, "t_stat": t_stat}
    return pd.DataFrame(rows).T
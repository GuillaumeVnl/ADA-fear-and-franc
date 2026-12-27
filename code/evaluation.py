"""
evaluation.py consists of metrics, benchmarks, permutation test, variable importance and the full walk-forward evaluation.

Code written with the assistance of Claude (Anthropic, Claude Opus 5.5). Typing, review and additional annotations by the author.

"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

import config
import models

# ---------------------------------------------------------------------------
# 1. Metrics
# ---------------------------------------------------------------------------
def classify(proba, threshold):
    """Class 1 (defensive wins) when the probability is above the threshold."""
    return (np.asarray(proba) > threshold).astype(int)


def scores(y_true, proba, threshold):
    """AUC (threshold-free) and the threshold-based metrics of the proposal."""
    pred = classify(proba, threshold)
    return {
        "auc": roc_auc_score(y_true, proba),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),                  # 0 when class 1 is never predicted
        "accuracy": accuracy_score(y_true, pred),
        "share_predicted_1": pred.mean(),
    }

# ---------------------------------------------------------------------------
# 2. Naive benchmarks (no model)
# ---------------------------------------------------------------------------
def majority_benchmark(y_train, n_weeks):
    """Always predicts the most frequent class of the training weeks."""
    majority = float(y_train.mean() > 0.5)
    return np.full(n_weeks, majority)


def persistence_benchmark(spread):
    """Predicts that the basket that won week t also wins week t+1."""
    return (spread > 0).astype(float).to_numpy()


# ---------------------------------------------------------------------------
# 3. Permutation test of the AUC
# ---------------------------------------------------------------------------
def permutation_test(y_true, proba, n=config.N_PERMUTATIONS, seed=config.RANDOM_SEED):
    """AUC of the model vs the AUCs obtained after shuffling the true labels.
    
    Shuffling breaks any links between predictions and outcomes. The shuffled AUCs show what "no signal" looks like. 
    One-sided p-value -> share of shuffled AUCs at least as high as the real one (+1 counts the real AUC itself).
    """

    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    real = roc_auc_score(y, proba)
    shuffled = np.array([roc_auc_score(rng.permutation(y), proba) for _ in range(n)])
    p_value = (1 + np.sum(shuffled >= real)) / (n+1)
    return real, shuffled, p_value


# ---------------------------------------------------------------------------
# 4. Variable importance
# ---------------------------------------------------------------------------
def importance(model, X, y, repeats=50, seed=config.RANDOM_SEED):
    """Drop in AUC when one input is shuffled (the others unchanged)."""
    result = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=repeats, random_state=seed) 
    return pd.Series(result.importances_mean, index=X.columns)


# ---------------------------------------------------------------------------
# 5. Full walk-forward (complement to the hold-out)
# ---------------------------------------------------------------------------
def walk_forward_predictions(name, X, y, first, step=config.VALIDATION_WEEKS, inner_folds=4):
    """Out-of-sample probabilities for every week from position `first` on.

    The model is re-tuned at each step and refitted on the past weeks only,
    then predicts the next `step` weeks. The threshold is the share of 1 in
    the past weeks. Nothing from the predicted block is used to fit it.
    """

    blocks = []
    for start in range(first, len(X), step):
        past_X, past_y = X.iloc[:start], y.iloc[:start]
        fitted = models.tune(name, past_X, past_y, n_folds=inner_folds)
        block = X.iloc[start:start + step]
        proba = fitted.predict_proba(block)[:, 1]
        blocks.append(pd.DataFrame({"proba": proba,"pred": classify(proba, past_y.mean()),"y": y.iloc[start:start + step].to_numpy()},index=block.index))
    
    return pd.concat(blocks)

def walk_forward_scores(predictions):
    """Scores of the pooled out-of-sample predictions of walk_forward_predictions."""
    y, proba, pred = predictions["y"], predictions["proba"], predictions["pred"]
    return {
        "auc": roc_auc_score(y, proba),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "share_predicted_1": pred.mean(),
        "weeks": len(predictions),
    }


# ---------------------------------------------------------------------------
# 6. Confusion matrix, precision and recall (course, lecture 6)
# ---------------------------------------------------------------------------
def confusion_table(y_true, probas, threshold):
    """One row per model -> The four cells of the confusion matrix, precision and recall."""
    rows = {}
    for name, proba in probas.items():
        pred = classify(proba, threshold)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows[name] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
                      "precision": precision_score(y_true, pred, zero_division=0),
                      "recall": recall_score(y_true, pred, zero_division=0)}
    table = pd.DataFrame(rows).T
    return table.astype({"TP": int, "FP": int, "FN": int, "TN": int})


# ---------------------------------------------------------------------------
# 7. What the AUC looks like without any signal
# ---------------------------------------------------------------------------
def auc_sd(n, share=0.49):
    """Standard deviation of the AUC on n independent weeks when there is no signal."""
    n1, n0 = n * share, n * (1 - share)
    return np.sqrt((n + 1) / (12 * n1 * n0))
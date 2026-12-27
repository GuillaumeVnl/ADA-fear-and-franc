"""
models.py contains the four classifiers, their hyperparameter grids and the walk-forward tuning.

Every model is a scikit-learn Pipeline whose last step is called "model" so that all grids use the same parameter names (model__<parameter>). Scaling is included in the pipeline where the model needs it (logit, MLP). The scaler is then fitted on the training part of each fold only, never on validation or hold-out weeks.

Code written with the assistance of Claude (Anthropic, Claude Opus 5.5). Typing, review and additional annotations by the author.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config

# ---------------------------------------------------------------------------
# 1. Model definitions
# ---------------------------------------------------------------------------
NAMES = {
    "logit": "Logistic regression",
    "tree": "Decision tree",
    "random_forest": "Random forest",
    "mlp": "Neural network (MLP)",
}
SHORT_NAMES = {"logit": "Logit", "tree": "Tree", "random_forest": "Forest", "mlp": "MLP"}


def make_model(name):
    """An untuned pipeline for one of config.MODELS."""
    seed = config.RANDOM_SEED
    if name == "logit":
        steps = [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000))]
    elif name == "tree":
        steps =[("model", DecisionTreeClassifier(random_state=seed))]
    elif name == "random_forest":
        steps = [("model", RandomForestClassifier(n_estimators=config.N_TREES, max_features="sqrt", random_state=seed, n_jobs=1))]
    elif name == "mlp":
        steps = [("scale", StandardScaler()), ("model", MLPClassifier(solver="lbfgs", max_iter=5000, random_state=seed))]

    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline(steps)

# Small grids on purpose. With a weak signal, large grids mostly fit noise.
GRIDS = {
    "logit": {"model__C": [0.01, 0.1, 1, 10]},                                                          # inverse strength of the L2 penalty  
    "tree": {"model__max_depth": [2, 3, 4, 5], "model__min_samples_leaf": [20, 50]},
    "random_forest": {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [10, 30]},
    "mlp": {"model__hidden_layer_sizes": [(8,), (16,)], "model__alpha": [0.001, 0.01, 0.1, 1.0]},        # L2 penalty on the weights
}
assert set(GRIDS) == set(config.MODELS) == set(NAMES) == set(SHORT_NAMES), "One grid and names per model"

# ---------------------------------------------------------------------------
# 2. Walk-forward tuning
# ---------------------------------------------------------------------------
def walk_forward_splits(n_folds=config.N_VALIDATION_FOLDS, weeks=config.VALIDATION_WEEKS):
    """Expanding-window splits -> each fold trains on all earlier weeks and validates on the next block of `weeks`weeks."""
    return TimeSeriesSplit(n_splits=n_folds, test_size=weeks)

def tune(name, X, y, n_folds=config.N_VALIDATION_FOLDS):
    """Pick the hyperparameters with the best mean validation AUC, then refit the model on all the weeks given (refit=True)."""
    search = GridSearchCV(make_model(name), GRIDS[name], scoring="roc_auc", cv=walk_forward_splits(n_folds), refit=True, n_jobs=-1)
    return search.fit(X, y)


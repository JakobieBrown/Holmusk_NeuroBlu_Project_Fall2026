import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import loguniform, randint, uniform
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOP_K_PERCENTS = [1, 5, 10]


# ------------------------------------------------------------- evaluation ----
def evaluate(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    base = y.mean()
    out = {"n": len(y), "positives": int(y.sum()), "base_rate": base,
           "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p)}
    order = np.argsort(-p, kind="mergesort")
    for k in TOP_K_PERCENTS:
        n_top = max(1, int(round(len(y) * k / 100)))
        hits = y[order[:n_top]].sum()
        out[f"precision_top{k}pct"] = hits / n_top
        out[f"recall_top{k}pct"] = hits / y.sum()
        out[f"lift_top{k}pct"] = (hits / n_top) / base
    return out


def _finish(model, X_val, Y_val, X_test, Y_test):
    """Score validation and test, recalibrate on validation (isotonic), print the metrics table."""
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]
    p_test_cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_val, Y_val).predict(p_test)
    table = pd.DataFrame({"validation": evaluate(Y_val, p_val),
                          "test": evaluate(Y_test, p_test),
                          "test (recalibrated)": evaluate(Y_test, p_test_cal)}).T
    print(table.T.round(4).to_string())
    return {"model": model, "p_val": p_val, "p_test": p_test, "p_test_cal": p_test_cal,
            "val_pr_auc": table.loc["validation", "pr_auc"], "val_roc_auc": table.loc["validation", "roc_auc"],
            "table": table}


def calibration_table(y, p, n_bins=10):
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return df.groupby("bin").agg(patients=("y", "size"), mean_predicted=("p", "mean"),
                                 observed_rate=("y", "mean")).reset_index()


def bootstrap_ci(y, p, n_boot=100, seed=42):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    rocs, prs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        rocs.append(roc_auc_score(y[idx], p[idx]))
        prs.append(average_precision_score(y[idx], p[idx]))
    return (np.percentile(rocs, [2.5, 97.5]), np.percentile(prs, [2.5, 97.5]))


# ------------------------------------------------------------------ models ----
# Settings used when tuning is off. Tuned values (from tune_params) override these.
DEFAULTS = {
    "logreg": {"C": 1.0},
    "randomforest": {"min_samples_leaf": 50, "max_features": "sqrt"},
    "xgboost": {"learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8,
                "min_child_weight": 5},
    "lightgbm": {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100, "subsample": 0.8,
                 "colsample_bytree": 0.8},
    "catboost": {"learning_rate": 0.05, "depth": 6},
}

# Ranges the random search draws from. Random forest isn't tuned (it's off by default and slow).
SEARCH_SPACES = {
    "logreg": {"C": loguniform(1e-3, 10)},
    "xgboost": {"learning_rate": loguniform(0.02, 0.2), "max_depth": randint(3, 9),
                "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                "min_child_weight": loguniform(1, 100), "reg_lambda": loguniform(0.1, 20)},
    "lightgbm": {"learning_rate": loguniform(0.02, 0.2), "num_leaves": randint(15, 256),
                 "min_child_samples": randint(20, 1000), "subsample": uniform(0.6, 0.4),
                 "colsample_bytree": uniform(0.5, 0.5), "reg_lambda": loguniform(0.1, 20)},
    "catboost": {"learning_rate": loguniform(0.02, 0.2), "depth": randint(4, 9),
                 "l2_leaf_reg": loguniform(1, 30), "random_strength": loguniform(0.1, 10)},
}


# Main.py leaves missing values as NaN. The boosted models take NaN directly; logreg and random forest can't,
# so they fill it here, learning the fill values from training data only. add_indicator=True adds a 0/1
# "was missing" column for every feature with gaps, so "never measured" stays different from a typical value.
def _fill_missing():
    return SimpleImputer(strategy="median", add_indicator=True)


def _train(name, params, X_train, Y_train, X_val, Y_val, patience=100):
    """Build and fit one model. Boosted models stop adding trees once validation ROC-AUC stops improving."""
    p = {**DEFAULTS[name], **(params or {})}
    if name == "logreg":
        model = make_pipeline(_fill_missing(), StandardScaler(), LogisticRegression(max_iter=500, random_state=42, **p))
        model.fit(X_train, Y_train)
    elif name == "randomforest":
        model = make_pipeline(_fill_missing(), RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42, **p))
        model.fit(X_train, Y_train)
    elif name == "xgboost":
        p.update(n_estimators=2000, tree_method="hist", eval_metric="auc", n_jobs=-1, random_state=42)
        try:  # newer xgboost takes early stopping in the constructor
            model = XGBClassifier(early_stopping_rounds=patience, **p)
            model.fit(X_train, Y_train, eval_set=[(X_val, Y_val)], verbose=False)
        except TypeError:  # older xgboost takes it in fit()
            model = XGBClassifier(**p)
            model.fit(X_train, Y_train, eval_set=[(X_val, Y_val)], early_stopping_rounds=patience, verbose=False)
    elif name == "lightgbm":
        model = lgb.LGBMClassifier(n_estimators=2000, subsample_freq=1, random_state=42, n_jobs=-1, verbosity=-1, **p)
        model.fit(X_train, Y_train, eval_set=[(X_val, Y_val)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
    elif name == "catboost":
        model = CatBoostClassifier(iterations=2000, eval_metric="AUC", early_stopping_rounds=patience,
                                   random_seed=42, verbose=0, allow_writing_files=False, **p)
        model.fit(X_train, Y_train, eval_set=(X_val, Y_val))
    else:
        raise ValueError(f"unknown model {name}")
    return model


def _sample(X, Y, n_rows, seed):
    """Stratified sample, so the hospitalized share stays the same as in the full data."""
    if len(X) <= n_rows:
        return X, Y
    X_s, _, Y_s, _ = train_test_split(X, Y, train_size=n_rows, stratify=Y, random_state=seed)
    return X_s, Y_s


def tune_params(name, X_train, Y_train, X_val, Y_val, n_trials=20, sample_rows=300_000, seed=42):
    """Random search over SEARCH_SPACES[name] on a sample of train and validation, scored by validation ROC-AUC.
    The current DEFAULTS are scored too, so the result is never worse than the hand-picked settings.
    Returns the winning settings, to pass to the model function as params."""
    X_s, Y_s = _sample(X_train, Y_train, sample_rows, seed)
    X_v, Y_v = _sample(X_val, Y_val, sample_rows, seed)
    candidates = [{}] + [{k: v.item() if hasattr(v, "item") else v for k, v in p.items()}
                         for p in ParameterSampler(SEARCH_SPACES[name], n_trials, random_state=seed)]
    rows = []
    for i, p in enumerate(candidates):
        model = _train(name, p, X_s, Y_s, X_v, Y_v, patience=50)
        auc = roc_auc_score(Y_v, model.predict_proba(X_v)[:, 1])
        rows.append({"trial": "defaults" if i == 0 else i, "val_roc_auc": auc, **p})
    trials = pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False)
    print(f"Tuning {name}: {n_trials} tries on {len(X_s):,} train / {len(X_v):,} validation rows")
    print(trials.head(5).round(4).to_string(index=False))
    best = candidates[int(np.argmax([r["val_roc_auc"] for r in rows]))]
    print(f"Chosen settings for {name}: {best or 'defaults'}")
    return best


def logreg_model(X_train, Y_train, X_val, Y_val, X_test, Y_test, feature_names, params=None):
    return _finish(_train("logreg", params, X_train, Y_train, X_val, Y_val), X_val, Y_val, X_test, Y_test)


def randomforest_model(X_train, Y_train, X_val, Y_val, X_test, Y_test, feature_names, params=None):
    return _finish(_train("randomforest", params, X_train, Y_train, X_val, Y_val), X_val, Y_val, X_test, Y_test)


def xgboost_model(X_train, Y_train, X_val, Y_val, X_test, Y_test, feature_names, params=None):
    return _finish(_train("xgboost", params, X_train, Y_train, X_val, Y_val), X_val, Y_val, X_test, Y_test)


def lightgbm_model(X_train, Y_train, X_val, Y_val, X_test, Y_test, feature_names, params=None):
    return _finish(_train("lightgbm", params, X_train, Y_train, X_val, Y_val), X_val, Y_val, X_test, Y_test)


def catboost_model(X_train, Y_train, X_val, Y_val, X_test, Y_test, feature_names, params=None):
    return _finish(_train("catboost", params, X_train, Y_train, X_val, Y_val), X_val, Y_val, X_test, Y_test)

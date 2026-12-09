import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from Models import calibration_table


# ------------------------------------------------------------------- plots ----
def plot_curves(results, Y_test, filename):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(Y_test, r["p_test"])
        prec, rec, _ = precision_recall_curve(Y_test, r["p_test"])
        ax[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(Y_test, r['p_test']):.3f})")
        ax[1].plot(rec, prec, label=f"{name} ({average_precision_score(Y_test, r['p_test']):.3f})")
    ax[0].plot([0, 1], [0, 1], "--", color="gray")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    ax[1].axhline(np.mean(Y_test), ls="--", color="gray")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_reliability(Y_test, p_raw, p_cal, title, filename):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, p in (("raw", p_raw), ("recalibrated", p_cal)):
        t = calibration_table(Y_test, p)
        ax.plot(t["mean_predicted"], t["observed_rate"], marker="o", label=label)
    top = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, top], [0, top], "--", color="gray")
    ax.set(xlabel="Mean predicted risk", ylabel="Observed rate", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_skew(dataframe, date_col, label_col, cuts, filename):
    """Left: share of all patients vs share of all events by index year.
    Right: outcome rate by index year (log scale; marker size = number of events).
    cuts = [(label, date), ...] draws dotted lines where the temporal splits begin."""
    year = dataframe[date_col].dt.year
    by_year = dataframe.groupby(year)[label_col].agg(rows="size", events="sum")
    by_year["pct_rows"] = 100 * by_year["rows"] / by_year["rows"].sum()
    by_year["pct_events"] = 100 * by_year["events"] / by_year["events"].sum()
    by_year["rate_pct"] = 100 * by_year["events"] / by_year["rows"]
    overall = 100 * dataframe[label_col].mean()
    x = by_year.index.values

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].bar(x - 0.2, by_year["pct_rows"], width=0.4, label="% of all patients")
    ax[0].bar(x + 0.2, by_year["pct_events"], width=0.4, label="% of all events")
    ax[0].set(xlabel="Index year", ylabel="Share of total (%)", title="Patients vs events by index year")

    rate = by_year["rate_pct"].where(by_year["events"] > 0)
    ax[1].plot(x, rate, color="gray", linewidth=1)
    ax[1].scatter(x, rate, s=20 + 6 * np.sqrt(by_year["events"]), color="tab:blue", zorder=3)
    ax[1].axhline(overall, ls="--", color="gray", label=f"overall {overall:.3f}%")
    ax[1].set_yscale("log")
    ax[1].set(xlabel="Index year", ylabel="Positive rate (%, log scale)", title="Outcome rate by index year (marker size = events)")

    ax[0].legend(fontsize=8, loc="upper left")
    ax[1].legend(fontsize=8, loc="lower left")
    for a in ax:
        a.set_xticks(x[::2])
        a.tick_params(axis="x", rotation=60)
        if cuts:
            for label, d in cuts:
                pos = d.year - 0.5 + (d.dayofyear - 1) / 365
                a.axvline(pos, ls=":", color="black")
                a.text(pos, a.get_ylim()[1], f" {label}", rotation=90, va="top", ha="left", fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def confusion_at_top_k(r, Y_test, top_k_pct=5):
    """Confusion matrix on test at the threshold that flags the top k% of *validation* patients.
    The outcome is rare, so a 0.5 cutoff would flag almost no one; taking the cutoff from validation
    keeps the test set untouched and gives every model the same alert budget."""
    threshold = np.quantile(r["p_val"], 1 - top_k_pct / 100)
    y_pred = (np.asarray(r["p_test"]) >= threshold).astype(int)
    cm = confusion_matrix(np.asarray(Y_test), y_pred, labels=[0, 1])
    return cm, threshold


def _cm_rates(cm):
    tn, fp, fn, tp = cm.ravel()
    safe = lambda a, b: a / b if b else np.nan
    return {"Sensitivity": safe(tp, tp + fn), "Specificity": safe(tn, tn + fp),
            "Precision (PPV)": safe(tp, tp + fp), "NPV": safe(tn, tn + fn)}


def plot_confusion_matrix(r, Y_test, name, filename, top_k_pct=5):
    """Confusion matrix for one model: counts, with the row percentage underneath.
    Cells are coloured by row percentage, not by count: true negatives outnumber every other cell by
    ~100x, so a count scale would paint the other three cells the same colour."""
    cm, threshold = confusion_at_top_k(r, Y_test, top_k_pct)
    row_pct = 100 * cm / cm.sum(axis=1, keepdims=True)
    class_names = ["No hosp.", "Hosp. ≤90d"]
    cmap = plt.get_cmap("Blues")
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    im = ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({row_pct[i, j]:.1f}% of row)", ha="center", va="center",
                    color="white" if row_pct[i, j] > 50 else cmap(1.0))
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=class_names, yticklabels=class_names,
           xlabel="Predicted label", ylabel="True label")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("% of true class (row)")
    cbar.ax.grid(False)
    cbar.outline.set_visible(False)
    # a grid style would draw lines through the cell centres (where the ticks sit); draw cell borders instead
    ax.grid(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Confusion matrix ({name}, test)\nflag top {top_k_pct}% of val risk, threshold {threshold:.4f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_confusion_comparison(results, Y_test, filename, top_k_pct=5):
    """Compare all models' confusion matrices at the same alert budget.
    Left: TP / FP / FN / TN counts on a log scale (TN is ~100x the others). Right: the rates derived from them."""
    names = list(results)
    cms = {n: confusion_at_top_k(results[n], Y_test, top_k_pct)[0] for n in names}
    x = np.arange(len(names))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    counts = {"True positives": [cms[n][1, 1] for n in names],
              "False positives": [cms[n][0, 1] for n in names],
              "False negatives": [cms[n][1, 0] for n in names],
              "True negatives": [cms[n][0, 0] for n in names]}
    width = 0.8 / len(counts)
    for i, (label, vals) in enumerate(counts.items()):
        bars = ax[0].bar(x + (i - (len(counts) - 1) / 2) * width, vals, width, label=label)
        ax[0].bar_label(bars, fmt="{:,.0f}", fontsize=7)
    ax[0].set_yscale("log")
    ax[0].set_ylim(top=5 * max(max(v) for v in counts.values()))  # headroom for the legend
    ax[0].set(xticks=x, xticklabels=names, ylabel="Patients (log scale)",
              title=f"Confusion counts (test, flag top {top_k_pct}% of val risk)")

    rates = {n: _cm_rates(cms[n]) for n in names}
    metrics = list(next(iter(rates.values())))
    width = 0.8 / len(metrics)
    for i, metric in enumerate(metrics):
        bars = ax[1].bar(x + (i - (len(metrics) - 1) / 2) * width, [rates[n][metric] for n in names],
                         width, label=metric)
        ax[1].bar_label(bars, fmt="{:.2f}", fontsize=7)
    ax[1].set(xticks=x, xticklabels=names, ylim=(0, 1.22), yticks=np.linspace(0, 1, 6),
              ylabel="Rate", title="Rates from the confusion matrix")

    for a, ncol in ((ax[0], 4), (ax[1], 4)):
        a.legend(fontsize=8, loc="upper center", ncol=ncol)
        a.grid(False)
        a.grid(axis="y", alpha=0.4)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_accuracy_comparison(results, Y_test, filename, top_k_pct=5):
    """Accuracy and balanced accuracy per model at the same alert budget.
    With a rare outcome, plain accuracy is dominated by the negatives, so the dashed line shows the
    accuracy of flagging nobody; balanced accuracy (mean of sensitivity and specificity) is 0.5 for that."""
    names = list(results)
    acc, bal = [], []
    for n in names:
        cm = confusion_at_top_k(results[n], Y_test, top_k_pct)[0]
        r = _cm_rates(cm)
        acc.append(np.trace(cm) / cm.sum())
        bal.append((r["Sensitivity"] + r["Specificity"]) / 2)
    flag_nobody = 1 - np.mean(Y_test)

    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.grid(False)
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    for offset, vals, label in ((-width / 2, acc, "Accuracy"), (width / 2, bal, "Balanced accuracy")):
        bars = ax.bar(x + offset, vals, width, label=label)
        ax.bar_label(bars, fmt="{:.3f}", fontsize=8)
    ax.axhline(flag_nobody, ls="--", color="gray", label=f"Accuracy if no one is flagged ({flag_nobody:.3f})")
    ax.axhline(0.5, ls=":", color="gray", label="Balanced accuracy of chance (0.5)")
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.25), yticks=np.linspace(0, 1, 6), ylabel="Score",
           title=f"Model accuracy (test, flag top {top_k_pct}% of val risk)")
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_precision_recall_f1(results, Y_test, filename, top_k_pct=5):
    """Precision, recall and F1 per model at the same alert budget.
    F1 is the harmonic mean of precision and recall, so it is only high when both are."""
    names = list(results)
    scores = {"Precision": [], "Recall": [], "F1 score": []}
    for n in names:
        r = _cm_rates(confusion_at_top_k(results[n], Y_test, top_k_pct)[0])
        p, rec = r["Precision (PPV)"], r["Sensitivity"]
        scores["Precision"].append(p)
        scores["Recall"].append(rec)
        scores["F1 score"].append(2 * p * rec / (p + rec) if p + rec else 0.0)

    x = np.arange(len(names))
    width = 0.8 / len(scores)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.grid(False)
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    for i, (label, vals) in enumerate(scores.items()):
        bars = ax.bar(x + (i - (len(scores) - 1) / 2) * width, vals, width, label=label)
        ax.bar_label(bars, fmt="{:.3f}", fontsize=8)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.15), yticks=np.linspace(0, 1, 6), ylabel="Score",
           title=f"Precision, recall and F1 (test, flag top {top_k_pct}% of val risk)")
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_outcome_rarity(splits, filename):
    """How rare the outcome is. splits = {"train": Y_train, "validation": Y_val, "test": Y_test}.
    Left: pie of patients hospitalized vs not.
    Right: hospitalization rate in each split, with "1 in N" labels."""
    y_all = np.concatenate([np.asarray(y) for y in splits.values()])
    pos, neg = int(y_all.sum()), int(len(y_all) - y_all.sum())

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ax[1].grid(False)
    ax[1].grid(axis="y", alpha=0.4)
    ax[1].set_axisbelow(True)

    # the hospitalized slice is only a few degrees wide, so pull it out and label it with an arrow
    wedges, _ = ax[0].pie([neg, pos], colors=["tab:gray", "tab:red"], explode=[0, 0.12], startangle=90,
                          counterclock=False, wedgeprops={"edgecolor": "white", "linewidth": 1})
    ax[0].text(0, -0.25, f"Not hospitalized\n{neg:,}\n({100 * neg / len(y_all):.2f}%)",
               ha="center", va="center", color="white", fontsize=10)
    tip = np.deg2rad((wedges[1].theta1 + wedges[1].theta2) / 2)
    ax[0].annotate(f"Hospitalized ≤90 days\n{pos:,} ({100 * pos / len(y_all):.2f}%)",
                   xy=(1.12 * np.cos(tip), 1.12 * np.sin(tip)), xytext=(0.75, 1.3), ha="left", fontsize=10,
                   color="tab:red", arrowprops={"arrowstyle": "-", "color": "tab:red"})
    ax[0].set_title(f"Hospitalized within 90 days of MDD diagnosis\n(all {len(y_all):,} patients)", pad=28)
    ax[0].set_aspect("equal")

    names = list(splits) + ["all"]
    rates = [100 * np.mean(splits[n]) for n in splits] + [100 * pos / len(y_all)]
    bars = ax[1].bar(names, rates, color=["tab:blue"] * len(splits) + ["tab:red"])
    ax[1].bar_label(bars, labels=[f"{r:.2f}%\n(1 in {100 / r:,.0f})" if r else "0%" for r in rates], fontsize=9)
    ax[1].set_ylim(0, max(rates) * 1.25)
    ax[1].set(ylabel="Hospitalized (%)", title="Hospitalization rate by split")

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def shap_plots(model, X_test, name, sample=20000):
    X_s = X_test.sample(n=min(sample, len(X_test)), random_state=42)
    values = shap.TreeExplainer(model).shap_values(X_s)
    if isinstance(values, list):           # older shap: one array per class
        values = values[1]
    elif getattr(values, "ndim", 2) == 3:  # newer shap: (rows, features, classes)
        values = values[:, :, 1]
    for kind in ("bar", "dot"):
        plt.figure()
        shap.summary_plot(values, X_s, plot_type=kind, show=False, max_display=20)
        plt.gcf().axes[0].set_title(f"SHAP feature impact ({name}, test sample of {len(X_s):,})")
        plt.tight_layout()
        plt.savefig(f"mdd_hosp90_shap_{name}_{kind}.png", dpi=150, bbox_inches="tight")
        plt.close()
    importance = pd.DataFrame({"feature": X_s.columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
    return importance.sort_values("mean_abs_shap", ascending=False)
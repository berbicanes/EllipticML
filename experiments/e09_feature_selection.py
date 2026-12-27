"""E9 - Feature selection, and the ROC curves of the final comparison.

Selection rule: keep a feature if its Random Forest importance (mean decrease
in impurity) is above the average importance, 1/165. The ranking is learned on
training rows only. For the validation folds it is learned again on each fold's
own training part, so no validation or test row ever influences which features
are kept.

Every model of E2 is then re-run on the selected features with the
hyper-parameters found in E2, the same threshold rule and the same five seeds.
Whether selection is worth it is judged on validation PR-AUC, not on the test
steps; the test comparison is a paired block bootstrap.

Also writes two figures for the report: an EDA overview (class balance and
box plots of the top features, training steps only) and the ROC curves.
"""

from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from elliptic import config, data, evaluate, io, models, plots, runner, split

MODELS = ("RandomForest", "XGBoost", "MLP", "LogReg")
LABELS = {
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "MLP": "MLP",
    "LogReg": "Logistic Regression",
}


def importance(train: runner.XY, params: dict) -> np.ndarray:
    m = models.make_model("RandomForest", seed=config.DEFAULT_SEED, **params)
    return m.fit(train.X, train.y).named_steps["clf"].feature_importances_


def subset(d: runner.XY, idx: np.ndarray) -> runner.XY:
    return runner.XY(d.X[:, idx], d.y, d.steps)


def run(name: str, seed: int, params: dict, folds: list, train, test) -> dict:
    """One model and seed: out-of-fold threshold, then a refit on steps 1-34."""

    def score(tr, te):
        return runner.fit_predict(models.make_model(name, seed=seed, **dict(params)), tr, te)

    oof = [score(tr, va) for tr, va in folds]
    y_oof = np.concatenate([va.y for _, va in folds])
    return {
        "model": name,
        "seed": seed,
        "cv_pr_auc": float(
            np.mean([evaluate.pr_auc(va.y, s) for (_, va), s in zip(folds, oof, strict=True)])
        ),
        "threshold": evaluate.best_f1_threshold(y_oof, np.concatenate(oof)),
        "score": score(train, test),
    }


def eda_figure(table: pd.DataFrame, top: list[str]) -> None:
    plots.setup()
    fig, axes = plt.subplots(1, 5, figsize=(11, 3), gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1]})
    counts = table["label"].value_counts()
    vals = [counts[config.UNKNOWN], counts[config.LICIT], counts[config.ILLICIT]]
    bars = axes[0].bar(
        ["unlabelled", "licit", "illicit"], vals, color=[plots.UNKNOWN, plots.LICIT, plots.ILLICIT]
    )
    axes[0].bar_label(bars, [f"{v:,}" for v in vals], fontsize=8)
    axes[0].set_title("Transactions per class")
    train = table.loc[split.temporal_split(table).train]
    for ax, c in zip(axes[1:], top, strict=True):
        parts = ax.boxplot(
            [train.loc[train["label"] == k, c] for k in (config.LICIT, config.ILLICIT)],
            tick_labels=["licit", "illicit"],
            showfliers=False,
            patch_artist=True,
            widths=0.6,
            medianprops={"color": plots.INK},
        )
        for box, col in zip(parts["boxes"], (plots.LICIT, plots.ILLICIT), strict=True):
            box.set(facecolor=col, alpha=0.6)
        ax.set_title(c)
    fig.tight_layout()
    plots.save(fig, "e09_eda_overview")


def importance_figure(ranked: pd.DataFrame, cut: float) -> None:
    plots.setup()
    fig, ax = plt.subplots(figsize=(8, 3))
    kept = ranked["importance"] > cut
    ax.bar(
        np.arange(len(ranked)),
        ranked["importance"],
        color=np.where(kept, plots.LICIT, plots.UNKNOWN),
        width=1.0,
    )
    ax.axhline(cut, color=plots.ILLICIT, ls="--", lw=1)
    ax.text(len(ranked), cut * 1.15, "mean importance (1/165)", color=plots.ILLICIT, ha="right")
    ax.set_xlabel("features, ranked")
    ax.set_ylabel("importance")
    ax.set_title(f"{kept.sum()} of {len(ranked)} features are kept")
    plots.save(fig, "e09_importance")


def roc_figure(y: np.ndarray, panels: dict[str, dict[str, np.ndarray]]) -> None:
    plots.setup()
    fig, axes = plt.subplots(1, len(panels), figsize=(9, 4.2), sharey=True)
    for ax, (title, scores) in zip(axes, panels.items(), strict=True):
        for name, s in scores.items():
            fpr, tpr, _ = roc_curve(y, s)
            auc = evaluate.metrics(y, s)["roc_auc"]
            ax.plot(
                fpr,
                tpr,
                color=plots.MODEL_COLORS[name],
                lw=1.8,
                label=f"{LABELS[name]} ({auc:.3f})",
            )
        ax.plot([0, 1], [0, 1], color=plots.MUTED, ls=":", lw=1)
        ax.set_xlabel("1 - specificity (false positive rate)")
        ax.set_title(title)
        ax.legend(loc="lower right", title="AUC of the 5-seed mean score", title_fontsize=8)
    axes[0].set_ylabel("sensitivity (true positive rate)")
    fig.tight_layout()
    plots.save(fig, "e09_roc")


def main() -> None:
    table = data.load().nodes
    cols = np.array(data.feature_columns("AF"))
    e02 = io.load_json("e02_models")
    params = {r["Model"]: ast.literal_eval(r["best_params"]) for r in e02["summary"]}
    s = split.temporal_split(table)
    train, test = (runner.xy(table, list(cols), m) for m in (s.train, s.test))

    imp = importance(train, params["RandomForest"])
    cut = 1 / len(cols)
    keep = np.flatnonzero(imp > cut)
    ranked = pd.DataFrame({"feature": cols, "importance": imp}).sort_values(
        "importance", ascending=False, ignore_index=True
    )
    selected = ranked.loc[ranked["importance"] > cut, "feature"].tolist()
    print(f"{len(keep)} features kept, {imp[keep].sum():.1%} of importance: {selected}")

    folds, fold_sizes = [], []
    for f in split.forward_folds(table):
        tr, va = (runner.xy(table, list(cols), m) for m in (f.train, f.test))
        idx = np.flatnonzero(importance(tr, params["RandomForest"]) > cut)
        fold_sizes.append(len(idx))
        folds.append((subset(tr, idx), subset(va, idx)))
    train_s, test_s = subset(train, keep), subset(test, keep)

    # The MLP is single-threaded, so its seeds run side by side. The forests and
    # XGBoost already use every core and run one after the other.
    results = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(run, name, seed, params[name], folds, train_s, test_s)
            for name in ("MLP", "LogReg")
            for seed in config.SEEDS
        ]
        results = [j.result() for j in jobs]
    for name in ("RandomForest", "XGBoost"):
        for seed in config.SEEDS:
            results.append(run(name, seed, params[name], folds, train_s, test_s))

    old = io.load_scores("e02_models")
    scores, thresholds, runs, summary = {}, {}, [], []
    for name in MODELS:
        rs = [r for r in results if r["model"] == name]
        ms = []
        for r in rs:
            m = evaluate.metrics(test.y, r["score"], r["threshold"])
            ms.append(m)
            runs.append({"model": name, "seed": r["seed"], "cv_pr_auc": r["cv_pr_auc"], **m})
            scores[f"{name}_s{r['seed']}"] = r["score"]
        mean = np.mean([r["score"] for r in rs], axis=0)
        t = float(np.mean([r["threshold"] for r in rs]))
        scores[f"{name}_mean"], thresholds[name] = mean, t
        df = pd.DataFrame(ms)
        full = old[f"{name}_mean"].to_numpy()
        t_full = e02["thresholds"][f"{name}_mean"]
        f1 = evaluate.paired_bootstrap(
            test.y, mean, full, test.steps, evaluate.f1_at(t), evaluate.f1_at(t_full)
        )
        ci = evaluate.bootstrap_ci(test.y, mean, test.steps, evaluate.f1_at(t))
        full_row = next(r for r in e02["summary"] if r["Model"] == name)
        summary.append(
            {
                "Model": name,
                "Balanced accuracy": df["balanced_accuracy"].mean(),
                "Sensitivity": df["recall"].mean(),
                "Specificity": df["specificity"].mean(),
                "AUC": df["roc_auc"].mean(),
                "F1": df["f1"].mean(),
                "F1 sd (seeds)": df["f1"].std(ddof=1),
                "F1 95% CI": f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]",
                "Accuracy": df["accuracy"].mean(),
                "PR-AUC": df["pr_auc"].mean(),
                "Threshold": t,
                "CV PR-AUC": rs[0]["cv_pr_auc"],
                "CV PR-AUC, all 165": e02["cv"][name][0]["pr_auc_mean"],
                "F1, all 165": full_row["F1"],
                "F1 diff": f1["difference"],
                "F1 diff CI": f"[{f1['ci_low']:.3f}, {f1['ci_high']:.3f}]",
                "F1 p": f1["p_value"],
            }
        )
    out = pd.DataFrame(summary)

    eda_figure(table, ranked["feature"].head(4).tolist())
    importance_figure(ranked, cut)
    roc_figure(
        test.y,
        {
            f"{len(keep)} selected features": {n: scores[f"{n}_mean"] for n in MODELS},
            "All 165 features": {n: old[f"{n}_mean"].to_numpy() for n in MODELS},
        },
    )
    train_rows = table.loc[s.train, list(cols)]
    io.save_scores(scores, table.loc[s.test], "e09_feature_selection")
    io.save_table(out, "e09_feature_selection")
    io.save_table(ranked.head(len(selected)), "e09_selected_features")
    io.save_json(
        {
            "rule": "RandomForest importance > 1/165, training rows only",
            "n_selected": len(selected),
            "n_selected_local": sum(c.startswith("local_") for c in selected),
            "importance_kept": float(imp[keep].sum()),
            "n_selected_per_fold": fold_sizes,
            "selected": selected,
            "missing_values": int(table[list(cols)].isna().sum().sum()),
            "share_train_values_beyond_5sd": float(
                (np.abs((train_rows - train_rows.mean()) / train_rows.std()) > 5).to_numpy().mean()
            ),
            "summary": summary,
            "thresholds": thresholds,
            "runs": runs,
        },
        "e09_feature_selection",
    )
    print(fold_sizes)
    print(out.round(3).T.to_string())


if __name__ == "__main__":
    main()

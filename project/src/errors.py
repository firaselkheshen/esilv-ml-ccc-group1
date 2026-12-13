import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import FIGURES, RESULTS, load_splits, threshold_at_fpr
from models import build_models

COLUMNS = ["flow_duration", "fwd_pkts_tot", "bwd_pkts_tot"]
GROUPS = ["normal", "false alarm", "caught attack", "missed attack"]


def main():
    splits = load_splits()
    X_train, y_train, _ = splits["train"]
    X_val, y_val, c_val = splits["val"]
    y_val, c_val = y_val.to_numpy(), c_val.to_numpy()
    scores = build_models()["random_forest"].fit(X_train, y_train).predict_proba(X_val)[:, 1]
    alert = scores > threshold_at_fpr(y_val, scores)
    outcome = np.select([(y_val == 1) & alert, (y_val == 1) & ~alert, (y_val == 0) & alert],
                        ["caught attack", "missed attack", "false alarm"], "normal")

    counts = pd.crosstab(c_val, outcome, rownames=["category"], colnames=["outcome"]).reindex(columns=GROUPS, fill_value=0)
    counts.to_csv(RESULTS / "errors_by_category.csv")
    print(counts)

    medians = X_val[COLUMNS].groupby(outcome).median().reindex(GROUPS)
    medians.to_csv(RESULTS / "errors_feature_medians.csv")
    print(medians)

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, column in zip(axes, COLUMNS):
        ax.boxplot([np.log1p(X_val.loc[outcome == g, column]) for g in GROUPS],
                   tick_labels=GROUPS, showfliers=False)
        ax.set_title(column)
        ax.set_ylabel("log(1 + value)")
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(FIGURES / "errors_boxplots.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    for category in sorted(set(c_val)):
        plt.hist(scores[c_val == category], bins=50, range=(0, 1), histtype="step", density=True, label=category)
    plt.axvline(threshold_at_fpr(y_val, scores), color="black", linestyle="--", label="1% FPR threshold")
    plt.xlabel("Random forest attack score")
    plt.ylabel("Density")
    plt.yscale("log")
    plt.title("Score distribution per category, validation set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "errors_scores.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
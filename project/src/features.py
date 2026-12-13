import matplotlib.pyplot as plt
import pandas as pd

from evaluation import FIGURES, RESULTS, load_splits, metrics, threshold_at_fpr
from models import build_models

SIZES = [5, 10, 20, 40, 79]


def main():
    splits = load_splits()
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    y_val = y_val.to_numpy()
    forest = build_models()["random_forest"].fit(X_train, y_train)
    importance = pd.Series(forest.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    importance.round(4).to_csv(RESULTS / "feature_importance.csv", header=["importance"])
    print(importance.head(10).round(4).to_string())

    FIGURES.mkdir(parents=True, exist_ok=True)
    importance.head(15).iloc[::-1].plot.barh(figsize=(7, 5))
    plt.xlabel("Mean decrease in Gini impurity")
    plt.title("Top 15 features of the random forest")
    plt.tight_layout()
    plt.savefig(FIGURES / "feature_importance.png", dpi=150)
    plt.close()

    rows = []
    for k in SIZES:
        columns = importance.index[:k]
        model = build_models()["random_forest"].fit(X_train[columns], y_train)
        scores = model.predict_proba(X_val[columns])[:, 1]
        result = metrics(y_val, scores, threshold_at_fpr(y_val, scores))
        rows.append({"features": k, "pr_auc": result["pr_auc"], "recall": result["recall"]})
        print(rows[-1])
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "feature_subsets.csv", index=False)

    table.plot(x="features", y=["pr_auc", "recall"], label=["PR-AUC", "Recall at 1% FPR"], marker="o", figsize=(6, 4))
    plt.xlabel("Number of top features kept")
    plt.ylabel("Validation score")
    plt.title("Random forest trained on the top k features")
    plt.tight_layout()
    plt.savefig(FIGURES / "feature_subsets.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
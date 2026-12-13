import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay

from baseline import logistic
from evaluation import FIGURES, RESULTS, bootstrap_ci, load_splits, metrics, threshold_at_fpr
from models import best_model_name, build_models

FPR_TARGETS = [0.001, 0.005, 0.01, 0.02, 0.05]


def main():
    splits = load_splits()
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    X_test, y_test, c_test = splits["test"]
    y_val, y_test, c_test = y_val.to_numpy(), y_test.to_numpy(), c_test.to_numpy()
    attack_types = sorted(set(c_test[y_test == 1]))
    best = best_model_name()
    models = {"majority": DummyClassifier(strategy="most_frequent"), "logistic": logistic(),
              best: build_models()[best]}
    rows, kept = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        val_scores = model.predict_proba(X_val)[:, 1]
        scores = model.predict_proba(X_test)[:, 1]
        kept[name] = (val_scores, scores)
        threshold = threshold_at_fpr(y_val, val_scores)
        row = {"model": name, "threshold": threshold, **metrics(y_test, scores, threshold)}
        (row["pr_auc_low"], row["pr_auc_high"]), (row["recall_low"], row["recall_high"]) = \
            bootstrap_ci(y_test, scores, threshold)
        for category in attack_types:
            row[f"recall_{category}"] = (scores[c_test == category] > threshold).mean()
        rows.append(row)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "test_final.csv", index=False)
    print(table.set_index("model").T.to_string())

    val_scores, scores = kept[best]
    points = []
    for target in FPR_TARGETS:
        alerts = scores > threshold_at_fpr(y_val, val_scores, target)
        points.append({"target_fpr": target, "test_fpr": alerts[y_test == 0].mean(),
                       "test_recall": alerts[y_test == 1].mean(),
                       **{f"recall_{c}": alerts[c_test == c].mean() for c in attack_types}})
    points = pd.DataFrame(points).round(4)
    points.to_csv(RESULTS / "test_operating_points.csv", index=False)
    print(points.to_string(index=False))

    alerts = scores > threshold_at_fpr(y_val, val_scores)
    ConfusionMatrixDisplay.from_predictions(y_test, alerts.astype(int), display_labels=["normal", "attack"],
                                            values_format="d", colorbar=False)
    plt.title(f"{best} on the test set (1% FPR threshold from validation)")
    plt.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES / "confusion_test.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
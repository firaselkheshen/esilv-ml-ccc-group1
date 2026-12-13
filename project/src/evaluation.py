from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "hikari_clean.parquet"
RESULTS = ROOT / "report" / "results"
FIGURES = ROOT / "report" / "figures"
SEED = 42
MAX_FPR = 0.01


def load_splits(df=None):
    if df is None:
        df = pd.read_parquet(CLEAN)
    X = df.drop(columns=["Label", "traffic_category"])
    y, category = df["Label"], df["traffic_category"]
    X_train, X_rest, y_train, y_rest, c_train, c_rest = train_test_split(
        X, y, category, test_size=0.30, stratify=category, random_state=SEED)
    X_val, X_test, y_val, y_test, c_val, c_test = train_test_split(
        X_rest, y_rest, c_rest, test_size=0.50, stratify=c_rest, random_state=SEED)
    for name, part in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        print(f"{name}: {len(part)} flows, {part.sum()} attacks")
    return {"train": (X_train, y_train, c_train), "val": (X_val, y_val, c_val), "test": (X_test, y_test, c_test)}


def threshold_at_fpr(y, scores, max_fpr=MAX_FPR):
    normal = np.sort(scores[y == 0])
    k = int(max_fpr * len(normal))
    return normal[-k - 1]


def metrics(y, scores, threshold):
    pred = scores > threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"pr_auc": average_precision_score(y, scores), "roc_auc": roc_auc_score(y, scores),
            "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "fpr": fp / (fp + tn),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def bootstrap_ci(y, scores, threshold, n=200):
    rng = np.random.default_rng(SEED)
    pr_auc, recall = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        pr_auc.append(average_precision_score(y[i], scores[i]))
        recall.append(recall_score(y[i], scores[i] > threshold))
    return np.percentile(pr_auc, [2.5, 97.5]), np.percentile(recall, [2.5, 97.5])


def evaluate(models, splits, name):
    X_val, y_val, c_val = splits["val"]
    y_val, c_val = y_val.to_numpy(), c_val.to_numpy()
    rows = []
    plt.figure(figsize=(6, 5))
    for model_name, (model, X_train, y_train) in models.items():
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - start
        scores = model.predict_proba(X_val)[:, 1]
        threshold = threshold_at_fpr(y_val, scores)
        row = {"model": model_name, "fit_seconds": fit_seconds, "threshold": threshold,
               **metrics(y_val, scores, threshold)}
        (row["pr_auc_low"], row["pr_auc_high"]), (row["recall_low"], row["recall_high"]) = \
            bootstrap_ci(y_val, scores, threshold)
        for category in sorted(set(c_val[y_val == 1])):
            row[f"recall_{category}"] = (scores[c_val == category] > threshold).mean()
        rows.append(row)
        precision, recall, _ = precision_recall_curve(y_val, scores)
        plt.plot(recall, precision, label=f"{model_name} (PR-AUC {row['pr_auc']:.3f})")
    plt.xlabel("Recall (attack class)")
    plt.ylabel("Precision")
    plt.title("Precision-recall curves, validation set")
    plt.legend()
    plt.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES / f"pr_curves_{name}.png", dpi=150)
    plt.close()
    table = pd.DataFrame(rows).round(4)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"validation_{name}.csv", index=False)
    print(table.set_index("model").T.to_string())
    return table

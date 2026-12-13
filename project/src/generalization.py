import pandas as pd

from evaluation import RESULTS, load_splits, threshold_at_fpr
from models import best_model_name, build_models


def main():
    splits = load_splits()
    X_train, y_train, c_train = splits["train"]
    X_val, y_val, c_val = splits["val"]
    y_val, c_val = y_val.to_numpy(), c_val.to_numpy()
    rows = []
    for model_name in ["logistic", best_model_name()]:
        for category in sorted(c_train[y_train == 1].unique()):
            keep = c_train != category
            model = build_models()[model_name].fit(X_train[keep], y_train[keep])
            scores = model.predict_proba(X_val)[:, 1]
            threshold = threshold_at_fpr(y_val, scores)
            alerts = scores > threshold
            rows.append({"model": model_name, "left_out": category,
                         "recall_left_out": alerts[c_val == category].mean(),
                         "recall_other_attacks": alerts[(y_val == 1) & (c_val != category)].mean(),
                         "fpr": alerts[y_val == 0].mean()})
            print(rows[-1])
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "leave_one_attack_out.csv", index=False)


if __name__ == "__main__":
    main()
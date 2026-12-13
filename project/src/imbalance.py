from baseline import logistic
from evaluation import SEED, evaluate, load_splits


def undersample(X, y):
    normal = y[y == 0].sample(n=int(y.sum()), random_state=SEED).index
    keep = normal.union(y[y == 1].index)
    return X.loc[keep], y.loc[keep]


def main():
    splits = load_splits()
    X_train, y_train, _ = splits["train"]
    X_under, y_under = undersample(X_train, y_train)
    print("Undersampled training set:", len(y_under), "flows,", y_under.sum(), "attacks")
    models = {"no_weights": (logistic(class_weight=None), X_train, y_train),
              "balanced_weights": (logistic(), X_train, y_train),
              "undersampled": (logistic(class_weight=None), X_under, y_under)}
    evaluate(models, splits, "imbalance")


if __name__ == "__main__":
    main()

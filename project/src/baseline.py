import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import SEED, evaluate, load_splits


def logistic(class_weight="balanced"):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight=class_weight, max_iter=2000, random_state=SEED))


def main():
    splits = load_splits()
    X_train, y_train, _ = splits["train"]
    models = {"majority": (DummyClassifier(strategy="most_frequent"), X_train, y_train),
              "logistic": (logistic(), X_train, y_train)}
    evaluate(models, splits, "baselines")

    fitted = models["logistic"][0]
    print("Iterations used:", fitted[-1].n_iter_[0])
    weights = pd.Series(fitted[-1].coef_[0], index=X_train.columns).sort_values()
    print("Strongest weights towards normal:\n", weights.head(5))
    print("Strongest weights towards attack:\n", weights.tail(5))


if __name__ == "__main__":
    main()

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from baseline import logistic
from evaluation import RESULTS, SEED, evaluate, load_splits

FOREST_GRID = {"max_depth": [10, 20, None], "min_samples_leaf": [1, 5]}
FOREST_PARAMS = RESULTS / "forest_params.json"


def tune_forest(X, y):
    search = GridSearchCV(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
                          FOREST_GRID, scoring="average_precision",
                          cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
                          return_train_score=True)
    search.fit(X, y)
    pd.DataFrame(search.cv_results_)[["params", "mean_train_score", "mean_test_score", "std_test_score"]].round(4).to_csv(
        RESULTS / "grid_forest.csv", index=False)
    print("Best forest:", search.best_params_, "CV PR-AUC:", round(search.best_score_, 4))
    FOREST_PARAMS.write_text(json.dumps(search.best_params_))


def build_models():
    params = json.loads(FOREST_PARAMS.read_text())
    forest = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1, **params)
    mlp = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, random_state=SEED))
    voting = VotingClassifier([("logistic", logistic()), ("forest", forest), ("mlp", mlp)], voting="soft")
    return {"logistic": logistic(), "random_forest": forest, "mlp": mlp, "voting": voting}


def best_model_name():
    table = pd.read_csv(RESULTS / "validation_models.csv")
    return table.sort_values("pr_auc").iloc[-1]["model"]


def main():
    splits = load_splits()
    X_train, y_train, _ = splits["train"]
    tune_forest(X_train, y_train)
    models = {name: (model, X_train, y_train) for name, model in build_models().items()}
    evaluate(models, splits, "models")
    print("Best model on validation:", best_model_name())


if __name__ == "__main__":
    main()
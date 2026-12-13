import pandas as pd

from evaluation import RESULTS, load_splits, metrics, threshold_at_fpr
from models import best_model_name, build_models
from prepare_data import IDENTIFIERS, MINER, RAW, TARGETS, find_twins

VARIANTS = {"week2_clean": {},
            "twins_kept_as_normal": {"drop_twins": False},
            "miner_kept": {"drop_miner": False},
            "background_removed": {"drop_background": True}}


def make_variant(raw, features, drop_twins=True, drop_miner=True, drop_background=False):
    df = raw[~find_twins(raw, features)] if drop_twins else raw
    df = df.drop_duplicates(features + ["Label"])
    if drop_miner:
        df = df[df["traffic_category"] != MINER]
    if drop_background:
        df = df[df["traffic_category"] != "Background"]
    return df[features + TARGETS]


def main():
    raw = pd.read_csv(RAW)
    features = [c for c in raw.columns if c not in IDENTIFIERS + TARGETS]
    name = best_model_name()
    rows = []
    for variant, options in VARIANTS.items():
        splits = load_splits(make_variant(raw, features, **options))
        X_train, y_train, _ = splits["train"]
        X_val, y_val, _ = splits["val"]
        scores = build_models()[name].fit(X_train, y_train).predict_proba(X_val)[:, 1]
        threshold = threshold_at_fpr(y_val.to_numpy(), scores)
        rows.append({"variant": variant, "model": name, "val_flows": len(y_val), "val_attacks": y_val.sum(),
                     **metrics(y_val.to_numpy(), scores, threshold)})
        print(rows[-1])
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
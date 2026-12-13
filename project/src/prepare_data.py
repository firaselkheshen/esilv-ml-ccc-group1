from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ALLFLOWMETER_HIKARI2021.csv"
CLEAN = ROOT / "data" / "processed" / "hikari_clean.parquet"
FIGURES = ROOT / "report" / "figures"
IDENTIFIERS = ["Unnamed: 0.1", "Unnamed: 0", "uid", "originh", "originp", "responh", "responp"]
TARGETS = ["Label", "traffic_category"]
FIVE_TUPLE = ["originh", "originp", "responh", "responp"]
MINER = "XMRIGCC CryptoMiner"


def audit(df, features):
    print("Rows and columns:", df.shape)
    print("Missing cells:", df.isna().sum().sum())
    print("Infinite cells:", np.isinf(df[features]).sum().sum())
    print("Constant features:", [c for c in features if df[c].nunique() == 1])
    print(df.groupby(["traffic_category", "Label"]).size())


def find_twins(df, features):
    key = pd.Series(pd.util.hash_pandas_object(df[features], index=False).to_numpy(), index=df.index)
    twin = (df["Label"] == 0) & key.isin(key[df["Label"] == 1])
    normal = df.loc[twin, FIVE_TUPLE].assign(key=key[twin])
    attack = df.loc[df["Label"] == 1, FIVE_TUPLE].assign(key=key[df["Label"] == 1])
    pairs = normal.merge(attack, on="key", suffixes=("_normal", "_attack"))
    same = np.all([pairs[f"{c}_normal"] == pairs[f"{c}_attack"] for c in FIVE_TUPLE], axis=0)
    share = pairs.loc[same, "key"].nunique() / pairs["key"].nunique()
    print(f"Normal rows that copy an attack flow: {twin.sum()}")
    print(f"Copied vectors with an attack row on the same 5-tuple: {share:.2%}")
    return twin


def check_miner(df):
    miner = df[df["traffic_category"] == MINER]
    print("Miner flows by destination:", miner.groupby(["responh", "responp"]).size().to_dict())
    print("Miner backward packets:", miner["bwd_pkts_tot"].unique())
    same_host = df[(df["originh"].isin(miner["originh"])) & (df["Label"] == 0)]
    print("Normal flows from the miner host by destination port:", same_host["responp"].value_counts().to_dict())


def describe_features(df, features):
    corr = df[features].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    print("Feature pairs with |r| > 0.95:", int((upper > 0.95).sum().sum()))
    print("Features with |skewness| > 10:", int((df[features].skew().abs() > 10).sum()))
    print("Smallest feature value:", df[features].min().min())


def plot_figures(raw_counts, df):
    FIGURES.mkdir(parents=True, exist_ok=True)
    counts = pd.DataFrame({"raw": raw_counts, "clean": df["traffic_category"].value_counts()}).fillna(0)
    counts.plot.barh(logx=True, figsize=(7, 4))
    plt.xlabel("Number of flows (log scale)")
    plt.title("Flows per category before and after cleaning")
    plt.tight_layout()
    plt.savefig(FIGURES / "category_counts.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, column in zip(axes, ["flow_duration", "fwd_pkts_tot", "bwd_pkts_tot"]):
        ax.boxplot([np.log1p(df.loc[df["Label"] == k, column]) for k in (0, 1)],
                   tick_labels=["normal", "attack"], showfliers=False)
        ax.set_title(column)
        ax.set_ylabel("log(1 + value)")
    plt.tight_layout()
    plt.savefig(FIGURES / "feature_boxplots.png", dpi=150)
    plt.close()


def main():
    df = pd.read_csv(RAW)
    features = [c for c in df.columns if c not in IDENTIFIERS + TARGETS]
    raw_counts = df["traffic_category"].value_counts()
    audit(df, features)

    df = df[~find_twins(df, features)]
    assert not df.drop_duplicates(features + ["Label"]).duplicated(features).any()
    df = df.drop_duplicates(features)

    check_miner(df)
    df = df[df["traffic_category"] != MINER]

    describe_features(df, features)
    plot_figures(raw_counts, df)
    print("Clean data:", df.shape, "attack share:", round(df["Label"].mean(), 4))
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df[features + TARGETS].to_parquet(CLEAN, index=False)


if __name__ == "__main__":
    main()

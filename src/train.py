"""Classic ML training skeleton for Project 1.

Fill in feature engineering and model comparison step by step.
This skeleton only loads data and prints a summary, so you can
verify the environment before writing the full pipeline.
"""

import argparse

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv", help="Path to train.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    print(df.shape)
    print(df.head())
    print(df.isna().sum().sort_values(ascending=False).head(10))

    # TODO Week 2: feature engineering
    # TODO Week 3: baseline models with cross-validation
    # TODO Week 4: XGBoost / LightGBM comparison and error analysis
    # TODO Week 5: save figures and metrics to results/


if __name__ == "__main__":
    main()

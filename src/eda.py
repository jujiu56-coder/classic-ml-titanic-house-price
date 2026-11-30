"""Week 1 EDA for Project 1 (Titanic).

Usage:
    python src/eda.py --data data/train.csv --out results

Outputs:
    results/eda_summary.md
    results/survival_by_sex_pclass.png
    results/age_fare_distribution.png
    results/missing_values.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def to_md(df: pd.DataFrame) -> str:
    """Small markdown table writer (avoids the optional tabulate dependency)."""
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        rows.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return "\n".join(rows)


def survival_rate(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return (
        df.groupby(col)["Survived"]
        .agg(["mean", "count", "sum"])
        .rename(columns={"mean": "survival_rate", "count": "n", "sum": "survived"})
        .sort_values("survival_rate", ascending=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    orig_shape = df.shape

    lines: list[str] = []
    lines.append("# Week 1 EDA Summary — Titanic\n")
    lines.append(f"- Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    lines.append(f"- Columns: {', '.join(df.columns)}")
    lines.append(f"- Overall survival rate: {df['Survived'].mean():.3f} "
                 f"({int(df['Survived'].sum())}/{len(df)})\n")

    lines.append("## Missing values\n")
    missing = df.isna().sum().sort_values(ascending=False)
    missing_pct = (missing / len(df) * 100).round(1)
    lines.append("| Column | Missing | % |\n|---|---:|---:|")
    for col, n in missing.items():
        lines.append(f"| {col} | {int(n)} | {missing_pct[col]} |")
    lines.append("")

    lines.append("## Survival by Sex\n")
    t = survival_rate(df, "Sex")
    lines.append(to_md(t.round(3)))
    lines.append("\n## Survival by Pclass\n")
    t2 = survival_rate(df, "Pclass")
    lines.append(to_md(t2.round(3)))
    lines.append("\n## Survival by Embarked\n")
    lines.append(to_md(survival_rate(df, "Embarked").round(3)))

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    lines.append("\n## Survival by FamilySize (SibSp + Parch + 1)\n")
    lines.append(to_md(survival_rate(df, "FamilySize").round(3)))

    lines.append("\n## Age / Fare summary\n")
    lines.append(to_md(df[["Age", "Fare"]].describe().round(2)))

    numeric = df.select_dtypes(include="number")
    lines.append("\n## Correlation with Survived (numeric)\n")
    corr = numeric.corr()["Survived"].sort_values(ascending=False)
    lines.append(to_md(corr.round(3).to_frame("corr_with_Survived")))

    lines.append(
        """
## Week 1 conclusions

- Sex and Pclass are the strongest simple signals in this EDA.
- Age, Cabin and Embarked contain missing values; Cabin is mostly missing,
  so Week 2 should try a `HasCabin` flag instead of using raw Cabin text.
- Fare is skewed; Week 2 should try log Fare or Fare bins.
- FamilySize built from SibSp + Parch is a useful engineered feature to test.
- Name can give a Title feature (Mr / Mrs / Miss / Master) in Week 2.
- Do not use PassengerId or Ticket as model features without a reason;
  they are identifiers / high-cardinality text.

## Week 2 feature-engineering ideas

1. Fill Age by median per Pclass/Sex group (fit on train only).
2. Fill Embarked by mode.
3. Add HasCabin, Title, FamilySize, IsAlone.
4. One-hot encode Sex, Embarked, Pclass, Title.
5. Log-transform Fare.
"""
    )
    (out / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # Figure 1: survival by Sex and Pclass
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    survival_rate(df, "Sex")["survival_rate"].plot(kind="bar", ax=axes[0])
    axes[0].set_title("Survival rate by Sex")
    axes[0].set_ylabel("Survival rate")
    axes[0].set_ylim(0, 1)
    survival_rate(df, "Pclass")["survival_rate"].plot(kind="bar", ax=axes[1])
    axes[1].set_title("Survival rate by Pclass")
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "survival_by_sex_pclass.png", dpi=150)
    plt.close(fig)

    # Figure 2: Age / Fare distributions by Survived
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, sub in df.groupby("Survived"):
        axes[0].hist(sub["Age"].dropna(), bins=20, alpha=0.6, label=f"Survived={label}")
        axes[1].hist(sub["Fare"].dropna(), bins=30, alpha=0.6, label=f"Survived={label}")
    axes[0].set_title("Age distribution")
    axes[0].legend()
    axes[1].set_title("Fare distribution")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "age_fare_distribution.png", dpi=150)
    plt.close(fig)

    # Figure 3: missing values
    fig, ax = plt.subplots(figsize=(8, 4))
    missing[missing > 0].plot(kind="bar", ax=ax)
    ax.set_title("Missing values by column")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(out / "missing_values.png", dpi=150)
    plt.close(fig)

    print(f"EDA done. Wrote {out / 'eda_summary.md'} and 3 figures to {out}/")
    print(f"Shape: {orig_shape}, survival rate: {df['Survived'].mean():.3f}")


if __name__ == "__main__":
    main()

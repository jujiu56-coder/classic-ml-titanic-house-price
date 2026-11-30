# Week 1 EDA Summary — Titanic

- Rows: 891, Columns: 12
- Columns: PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked
- Overall survival rate: 0.384 (342/891)

## Missing values

| Column | Missing | % |
|---|---:|---:|
| Cabin | 687 | 77.1 |
| Age | 177 | 19.9 |
| Embarked | 2 | 0.2 |
| PassengerId | 0 | 0.0 |
| Name | 0 | 0.0 |
| Pclass | 0 | 0.0 |
| Survived | 0 | 0.0 |
| Sex | 0 | 0.0 |
| Parch | 0 | 0.0 |
| SibSp | 0 | 0.0 |
| Fare | 0 | 0.0 |
| Ticket | 0 | 0.0 |

## Survival by Sex

| Sex | survival_rate | n | survived |
|---|---|---|---|
| female | 0.742 | 314.0 | 233.0 |
| male | 0.189 | 577.0 | 109.0 |

## Survival by Pclass

| Pclass | survival_rate | n | survived |
|---|---|---|---|
| 1 | 0.63 | 216.0 | 136.0 |
| 2 | 0.473 | 184.0 | 87.0 |
| 3 | 0.242 | 491.0 | 119.0 |

## Survival by Embarked

| Embarked | survival_rate | n | survived |
|---|---|---|---|
| C | 0.554 | 168.0 | 93.0 |
| Q | 0.39 | 77.0 | 30.0 |
| S | 0.337 | 644.0 | 217.0 |

## Survival by FamilySize (SibSp + Parch + 1)

| FamilySize | survival_rate | n | survived |
|---|---|---|---|
| 4 | 0.724 | 29.0 | 21.0 |
| 3 | 0.578 | 102.0 | 59.0 |
| 2 | 0.553 | 161.0 | 89.0 |
| 7 | 0.333 | 12.0 | 4.0 |
| 1 | 0.304 | 537.0 | 163.0 |
| 5 | 0.2 | 15.0 | 3.0 |
| 6 | 0.136 | 22.0 | 3.0 |
| 8 | 0.0 | 6.0 | 0.0 |
| 11 | 0.0 | 7.0 | 0.0 |

## Age / Fare summary

|  | Age | Fare |
|---|---|---|
| count | 714.0 | 891.0 |
| mean | 29.7 | 32.2 |
| std | 14.53 | 49.69 |
| min | 0.42 | 0.0 |
| 25% | 20.12 | 7.91 |
| 50% | 28.0 | 14.45 |
| 75% | 38.0 | 31.0 |
| max | 80.0 | 512.33 |

## Correlation with Survived (numeric)

|  | corr_with_Survived |
|---|---|
| Survived | 1.0 |
| Fare | 0.257 |
| Parch | 0.082 |
| FamilySize | 0.017 |
| PassengerId | -0.005 |
| SibSp | -0.035 |
| Age | -0.077 |
| Pclass | -0.338 |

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

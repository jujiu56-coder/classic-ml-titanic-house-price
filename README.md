# Classic ML — Titanic / House Price

Project 1 for Chiba University machine-learning preparation.

经典机器学习入门项目：用 sklearn 在真实数据上做特征工程和模型对比。
千叶大学机器学习方向准备的第1个 GitHub 项目。

## Goal / 目标

- Practice the full classic-ML workflow: EDA → feature engineering → model comparison → evaluation → conclusion
- 练完整流程：探索数据 → 特征工程 → 模型对比 → 评估 → 结论
- Compare models and explain *why* the chosen model wins, not only report a score
- 对比模型并说清为什么选这个模型，不只报一个分数

## Datasets / 数据集

Choose one main dataset first / 先选一个主数据集：

1. **Kaggle Titanic** — binary classification, survival prediction / 二分类，生还预测
2. **Kaggle House Prices** — regression, sale price prediction / 回归，房价预测

Do not upload Kaggle data files to GitHub. Put download links in `data/README.md` and keep raw data local.
不要把 Kaggle 数据文件传到 GitHub。在 `data/README.md` 放下载链接，原始数据放本地。

## Models to compare / 要对比的模型

Classification / 分类：
- Logistic Regression
- Random Forest
- XGBoost / LightGBM (if available)

Regression / 回归：
- Linear Regression / Ridge
- Random Forest Regressor
- XGBoost / LightGBM Regressor (if available)

## Evaluation / 评估

- Classification: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix
- Regression: RMSE, MAE, R²
- Use cross-validation, do not tune on the test set
- 用交叉验证，不要在测试集上调参

## Project structure / 项目结构

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md          # dataset links, no raw data in git
├── notebooks/
│   └── 01_eda.ipynb       # exploratory analysis (to create)
├── src/
│   └── train.py           # training pipeline skeleton
└── results/
    └── README.md          # metrics table and figures go here
```

## How to run / 怎么运行

```bash
pip install -r requirements.txt
python src/train.py --data data/train.csv
```

## 6-week plan / 6周计划

| Week | Task |
|---|---|
| 1 | Download data, EDA notebook, missing values and distributions |
| 2 | Feature engineering v1, train/validation split |
| 3 | Baseline models (logistic/linear + random forest) |
| 4 | XGBoost/LightGBM, cross-validation, error analysis |
| 5 | Figures: confusion matrix / residual plot, feature importance |
| 6 | Clean README, results table, conclusion: why this model |

## Week 1 EDA / 第1周探索分析

Done on Titanic train.csv (891 rows, 12 columns, overall survival rate 0.384).
See [`results/eda_summary.md`](results/eda_summary.md) for full tables.
Run `python src/eda.py --data data/train.csv --out results` to regenerate
the summary and figures (`survival_by_sex_pclass.png`,
`age_fare_distribution.png`, `missing_values.png`).

Key findings: female survival 0.742 vs male 0.189; Pclass 1 / 2 / 3 =
0.630 / 0.473 / 0.242; Cabin 77.1% missing, Age 19.9% missing.

## Results / 结果

Fill after training / 训练后填写：

| Model | CV score | Test score | Notes |
|---|---|---|---|
| Baseline |  |  |  |
| Random Forest |  |  |  |
| XGBoost |  |  |  |

## What I learned / 学到了什么

- (Fill in your own words after finishing / 做完后用自己的话填)

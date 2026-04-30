# 🏠 Housing Price Prediction

Predicting house sale prices using regularized regression and ensemble methods on the [Kaggle House Prices dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

## Abstract

This project builds and compares several machine learning models to predict house prices from 79 explanatory variables (area, location, quality ratings, etc.). The pipeline covers data cleaning, outlier removal, feature engineering, and hyperparameter tuning via Grid Search. Models are evaluated using RMSE (the Kaggle competition metric), MAE, and R².

## Dataset

| Property | Value |
|---|---|
| Source | Kaggle — *House Prices: Advanced Regression Techniques* |
| Training observations | 1,460 (→ 1,350 after outlier removal) |
| Features | 79 raw → 220 after encoding |
| Categorical variables | 43 |
| Numerical variables | 36 |

> **Note:** The dataset is not included in this repo (Kaggle Terms of Service).  
> Download `train.csv` and `test.csv` from [the competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place them at the root of the project.

## Methods

### Preprocessing
- **Outlier removal:** visual detection on `GrLivArea` + adaptive percentile thresholds (1st / 99th)
- **Missing values:** median imputation by neighborhood (`LotFrontage`), `"None"` for absent categorical features, `0` for absent numerical features
- **Target transformation:** `log1p(SalePrice)` to correct positive skewness
- **Encoding:** LabelEncoder for ordinal features → One-Hot Encoding for the rest
- **Feature engineering:** `TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF`
- **Box-Cox transformation** (λ=0.15) on highly skewed numerical features (59 features, skewness > 0.75)
- **Scaling:** RobustScaler inside pipeline (prevents data leakage during CV)

### Models

| Model | Key hyperparameters tuned | Best values |
|---|---|---|
| ElasticNet | `alpha`, `l1_ratio` | α=0.0005, l1=0.9 |
| SVR (RBF kernel) | `C`, `epsilon`, `gamma` | C=10, ε=0.01, γ=scale |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_split` | 500 trees, depth=30 |
| LightGBM | `n_estimators`, `learning_rate`, `num_leaves` | 1000 trees, lr=0.01 |

Hyperparameters optimized via **5-fold Grid Search CV**.

## Results

5-fold cross-validation on log-transformed prices (RMSE/MAE: lower is better; R²: higher is better):

| Model | RMSE | ±Std | MAE | ±Std | R² | ±Std |
|---|---|---|---|---|---|---|
| **ElasticNet** | **0.1090** | ±0.0120 | 0.0748 | ±0.0040 | **0.9152** | ±0.0200 |
| SVR (RBF) | 0.1129 | ±0.0150 | **0.0742** | ±0.0060 | 0.9092 | ±0.0214 |
| LightGBM | 0.1243 | ±0.0124 | 0.0833 | ±0.0046 | 0.8893 | ±0.0268 |
| Random Forest | 0.1344 | ±0.0141 | 0.0885 | ±0.0056 | 0.8724 | ±0.0201 |

**Kaggle submission:** SVR model → ~830th / 4,000+ teams.

ElasticNet achieved the best RMSE and R² : outperforming tree ensemble methods, which is consistent with the dataset size (1,350 observations, 220 features): regularization generalises better than expressive power at this scale.

## Key Findings

- **`TotalSF`** (engineered feature) ranked #1 in LightGBM and top-3 in ElasticNet: validating the feature engineering step
- **Size and location** are the primary value drivers: `GrLivArea`, `TotalSF`, `OverallQual`, and `Neighborhood` dummies dominate both models
- **Linear models can beat complex ones** on small, high-dimensional datasets. ElasticNet's strong L1 regularization (l1_ratio=0.9) proved more effective than the expressive power of LightGBM or Random Forest at this scale

## Project Structure

```
housing-price-prediction/
├── Project_MLFD.ipynb     # Main notebook: EDA → preprocessing → models → results
├── plot/
│   └── *.png              # Some of the png you can find in the notebook
├── requirements.txt
├── .gitignore
└── README.md              # How to compile + figure instructions
```

## Setup

```bash
git clone https://github.com/ewad913/housing-price-prediction.git
cd housing-price-prediction

pip install -r requirements.txt

# Add train.csv and test.csv here (download from Kaggle)
jupyter notebook Project_MLFD.ipynb
```

## Authors

Florian Derchain · Ewad Jamin · Florian Keller

## References

- [Kaggle competition — House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
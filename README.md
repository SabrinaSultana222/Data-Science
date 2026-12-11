# Flood Probability Prediction Using Machine Learning and Deep Learning

A regression-based comparative study of seven machine learning and neural-network models for predicting continuous flood probability from 20 meteorological, hydrological, geographical, infrastructural, environmental, and policy-related factors.

> Course project, CSE437, Department of Computer Science and Engineering, BRAC University, Dhaka, Bangladesh.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-regression-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green)
![Notebook](https://img.shields.io/badge/Jupyter-Colab-F9AB00)

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Models](#models)
- [Methodology](#methodology)
- [Results](#results)
- [Visualizations](#visualizations)
- [Key Findings and Limitations](#key-findings-and-limitations)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Team](#team)
- [Report](#report)

---

## Overview

Floods cause loss of life, infrastructure damage, displacement, and economic disruption. Accurate flood probability prediction supports early warning, preparedness planning, and resource allocation.

This project formulates flood forecasting as a **supervised regression problem**. The target, `FloodProbability`, is continuous, so models are evaluated with regression metrics (MSE, RMSE, MAE, MAPE, R²) rather than classification metrics.

The project includes:

- Seven regression models under one consistent preprocessing and evaluation pipeline
- Correlation analysis and Random Forest feature importance
- Residual plots and actual-versus-predicted plots for every model
- 5-fold cross-validation and GridSearchCV hyperparameter tuning (Random Forest)
- Paired t-test between the two top models
- Outlier analysis and tolerance accuracy
- KMeans clustering with PCA visualization

## Dataset

| Property | Value |
|---|---|
| File | `data/flood.csv` |
| Records | 50,000 |
| Columns | 21 (20 features + 1 target) |
| Target | `FloodProbability` (continuous) |
| Missing values | None |
| Split | 80 / 20 (`random_state=42`), 40,000 train / 10,000 test |

**Features:** MonsoonIntensity, TopographyDrainage, RiverManagement, Deforestation, Urbanization, ClimateChange, DamsQuality, Siltation, AgriculturalPractices, Encroachments, IneffectiveDisasterPreparedness, DrainageSystems, CoastalVulnerability, Landslides, Watersheds, DeterioratingInfrastructure, PopulationScore, WetlandLoss, InadequatePlanning, PoliticalFactors.

The larger `train.csv` / `test.csv` / `sample_submission.csv` files are not included in this repository because of their size. They are excluded through `.gitignore`.

## Models

| # | Model | Notes |
|---|---|---|
| 1 | K-Nearest Neighbors | k = 5, standardized features |
| 2 | Custom Gradient Descent Linear Regression | Implemented from scratch with NumPy; 1000 epochs, learning rate 0.01, standardized features |
| 3 | Random Forest | 100 trees (tuned with GridSearchCV) |
| 4 | XGBoost | Squared-error objective |
| 5 | Gradient Boosting | scikit-learn |
| 6 | AdaBoost | scikit-learn |
| 7 | MLP Regressor | Hidden layers (100, 50), ReLU, Adam, max 500 iterations, standardized features |

## Methodology

1. **Load and clean** the data (shape, types, missing values, duplicate removal).
2. **EDA**: Pearson correlation heatmap.
3. **Split** into 80% train and 20% test.
4. **Scale** features with `StandardScaler` for KNN, gradient descent, and MLP. Tree-based models use the original features.
5. **Train** all seven models.
6. **Evaluate** with MSE, RMSE, MAE, MAPE, and R².
7. **Diagnose** with residual plots, actual-vs-predicted plots, cross-validation, tuning, statistical testing, outlier analysis, and clustering.

## Results

Test-set performance, sorted by R²:

| Model | MSE | RMSE | MAE | MAPE | R² |
|---|---|---|---|---|---|
| **Gradient Descent** | 4.71e-10 | 0.000022 | 0.000022 | 0.000043 | **1.000000** |
| MLP | 2.53e-05 | 0.005031 | 0.003912 | 0.007909 | 0.989839 |
| XGBoost | 1.86e-04 | 0.013648 | 0.010814 | 0.021691 | 0.925209 |
| Gradient Boosting | 5.51e-04 | 0.023463 | 0.018481 | 0.037506 | 0.778957 |
| KNN | 5.61e-04 | 0.023690 | 0.018590 | 0.036885 | 0.774659 |
| Random Forest | 6.75e-04 | 0.025981 | 0.020462 | 0.041209 | 0.728976 |
| AdaBoost | 8.72e-04 | 0.029534 | 0.023420 | 0.047939 | 0.649784 |

**Additional diagnostics**

| Item | Result |
|---|---|
| Random Forest 5-fold CV R² | 0.732657 |
| Best Random Forest configuration | 200 trees, no max depth, min split 2 |
| Paired t-test (Gradient Descent vs MLP predictions) | t = 30.2751, p ≈ 0 |
| Random Forest outliers (above 95th percentile error) | 500 samples |

## Visualizations

<p align="center">
  <img src="images/model_comparison_r2.png" width="45%" alt="Model comparison by R2">
  <img src="images/feature_importance.png" width="52%" alt="Random Forest feature importance">
</p>

<p align="center">
  <img src="images/correlation_heatmap.png" width="48%" alt="Correlation heatmap">
  <img src="images/kmeans_pca.png" width="48%" alt="KMeans clustering with PCA">
</p>

Full residual and actual-vs-predicted plots for all seven models: [`images/residual_plots.png`](images/residual_plots.png) and [`images/actual_vs_predicted.png`](images/actual_vs_predicted.png).

## Key Findings and Limitations

- The custom gradient descent linear model is the best performer (R² ≈ 1.0), which means `FloodProbability` is almost a linear, additive combination of the 20 features in this dataset.
- This near-perfect fit suggests the data is **synthetic or highly controlled**. Real flood systems are nonlinear, time-dependent, and spatially complex.
- The model should be validated on external, real-world flood data before any operational use.
- Random Forest feature importances are close to uniform, so no single factor dominates the prediction.
- Tolerance accuracy at δ = 0.1 is too permissive to separate the models because the target range is narrow. The metrics in the results table are more informative.
- The paired t-test compares raw prediction arrays, so it is not a full performance-significance test. A paired test on error arrays or fold-wise scores would be a better future comparison.

**Future work:** external real-world validation, rainfall and river-gauge time series, satellite-based flood maps, temporal deep learning (LSTM, CNN-LSTM, physics-informed models), and SHAP explainability.

## Repository Structure

```
flood-probability-prediction/
├── data/
│   └── flood.csv
├── notebooks/
│   └── flood_prediction.ipynb
├── report/
│   ├── Flood_Prediction_Report.pdf
│   └── Flood_Prediction_Report.docx
├── images/
│   └── ... figures used in this README
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Option 1: Run locally

```bash
git clone https://github.com/<your-username>/flood-probability-prediction.git
cd flood-probability-prediction

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook notebooks/flood_prediction.ipynb
```

The notebook was written in Google Colab and loads the data from Google Drive. Before running it locally, change the data-loading line to the relative path:

```python
df = pd.read_csv("../data/flood.csv")
```

### Option 2: Run on Google Colab

1. Upload `notebooks/flood_prediction.ipynb` to Colab.
2. Upload `data/flood.csv` to your Drive or to the Colab session.
3. Update the `pd.read_csv(...)` path to match, then run all cells.

## Team

| Name | Affiliation |
|---|---|
| Pragga Falguni Roy Chowdhury | BRAC University |
| Sudipta Goswami | BRAC University |
| Shahriar | BRAC University |
| Sabrina Sultana | BRAC University |

## Report

The full write-up (literature review, methodology, results, and references) is in [`report/Flood_Prediction_Report.pdf`](report/Flood_Prediction_Report.pdf).

## License

This project was developed for academic purposes. Add a license of your choice (for example MIT) if you want others to reuse the code.

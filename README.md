# Space Launch Success Analysis and Prediction

This project performs **exploratory data analysis (EDA)** and builds a **predictive model** on the `Space_Corrected.csv` dataset, which contains historical information about space launches from 1957 to the present.

## Project Structure

- **data/**
  - `Space_Corrected.csv` → Original dataset.
  - `processed/` → Processed data (`X_train`, `X_test`, `y_train`, `y_test`).
- **notebooks/**
  - `EDA_Space_Launches.ipynb` → Exploratory analysis with visualizations.
- **src/**
  - `preprocess.py` → Data cleaning and preparation.
  - `train_model.py` → Model training and evaluation.
- **reports/**
  - `figures/` → Plots generated during the analysis.
- **models/**
  - Trained models (`.joblib`).

---

## Goals

1. Explore and clean the dataset.
2. Analyze the evolution of launches throughout history.
3. Identify the most active countries and companies.
4. Compute success rates by year and by agency.
5. Train a Machine Learning model to predict whether a launch will be successful.

---

## Exploratory Data Analysis (EDA)

Includes:
- Launch count per year.
- Success rate per year.
- Ranking of companies by number of launches.
- Success rate by company and country.
- Distribution of missions by type and agency.

Example plot:

![Success Rate by Year](reports/figures/success_rate_by_year.png)

---

## Modeling

- **Models tested:**
  - Logistic Regression
  - Random Forest
- **Metrics:**
  - ROC AUC
  - Accuracy
  - Confusion matrix

Example of feature importances:

![Feature Importances](reports/figures/feature_importances.png)

---

## Tech Stack

- Python 3.x
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Joblib

---

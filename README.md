# MediBuddy Insurance Capstone Project

End-to-end Exploratory Data Analysis (EDA), Statistical Hypothesis Testing, and Hyperparameter-Tuned Machine Learning Pipeline to analyze policy claim drivers and predict medical insurance charges (`charges in INR`) for **MediBuddy**.

---

## Project Objectives (From Assignment Brief)

1. Merge and audit the two pre-policy and personal-details datasets (`Policy no.` primary key, 1,338 policies).
2. Answer all **8 core business & underwriting questions** with descriptive statistics, hypothesis tests, and visualizations.
3. Build, cross-validate, and hyperparameter-tune **machine learning regression models** to predict `charges in INR` with maximum generalization accuracy.

---

## Key Findings at a Glance

| Question | Key Finding | Business Recommendation |
|---|---|---|
| **1. Gender Constraint?** | Male mean `INR 13,956.75` vs Female `INR 12,569.58`; medians nearly identical (`INR 9,369.62` vs `INR 9,412.96`, Mann-Whitney `p = 0.7287`, OLS `sex[male]` `p = 0.6933`). Mean gap is confounded by higher male smoking rate (`23.52%` vs `17.37%`). | **No** — do not use gender as a constraint for extending policies. |
| **2. Average Company Spend?** | Mean = **`INR 13,270.42`** (95% CI: `12,620.95 – 13,919.89`), Median = **`INR 9,382.03`**, Total Spend = `INR 17,755,824.99` across 1,338 policies. | Budget reserves around the mean while accounting for right-skewed tail risk. |
| **3. Separate Regional Policies?** | `southeast` has highest mean (`INR 14,735.41`), driven by higher smoking (`25.0%`) and BMI (`33.36`). Kruskal-Wallis across regions is **not significant** (`p = 0.1923`). | **No separate regional policies needed**; price via individual health risk factors and run targeted wellness drives in `southeast`. |
| **4. Number of Dependents?** | Statistically significant (`ANOVA p = 0.0058`, `Kruskal-Wallis p < 0.0001`): mean rises from `0` (`INR 12,365.98`) to `3` (`INR 15,355.32`); `4` (`n=25`) and `5` (`n=18`) have small sample sizes. | **Yes (modest effect)** — adjust family floater tiers for 0–3 dependents. |
| **5. BMI Impact?** | Overall `r = 0.1983` (`p < 1e-12`), masking a massive interaction: among **smokers**, `r = 0.8065` (`p < 1e-63`), jumping from `INR 21,363.22` (`BMI < 30`) to **`INR 41,557.99`** (`BMI >= 30`). | **Yes** — BMI is highly informative when paired with smoking status at the `BMI >= 30` threshold. |
| **6. Smoker Status Needed?** | **Essential.** Smokers are `20.48%` of policies (`274/1,338`) but drive **`49.46%`** of total spend! Mean `INR 32,050.23` vs `INR 8,434.27` (**3.80x**, Welch `p = 5.89e-103`). | **Yes, mandatory** underwriting feature and risk-tiering variable. |
| **7. Age Barrier?** | Strong linear baseline trend (`r = 0.2990`, Spearman `rho = 0.5344`, `+INR 257.72/year` overall; `+INR 267.25/year` for non-smokers), spanning ages 18–64 across three parallel risk bands. | **No hard cutoff barrier observed** (18–64 covered), but age is a primary baseline pricing factor. |
| **8. BMI Health Discounts?** | Non-obese (`BMI < 30`) average `INR 10,713.67` vs Obese (`BMI >= 30`) `INR 15,552.34` (`p = 3.50e-14`); Normal BMI (`18.5–24.9`) averages `INR 10,409.34`. | **Yes** — offer tiered wellness/healthy-BMI discounts and BMI-reduction / cessation incentives after pre-policy checkups. |

---

## Machine Learning Model Performance

After auditing for duplicates (removing 1 exact duplicate feature+target row across `PLC158653` & `PLC162127` so `n = 1,337`) and using a stratified 80/20 split (`1,069` train / `268` test) with 5-fold cross-validation:

| Model | Stage | 5-Fold CV R² | CV RMSE (INR) | Test R² | Test Adj. R² | Test RMSE (INR) | Test MAE (INR) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Lasso (Engineered, `alpha=25.0`)** | **Tuned (Winner)** | **0.8661** | **4,429.55** | **0.8732** | **0.8703** | **4,226.21** | **2,265.66** |
| Ridge (Engineered, `alpha=5.0`) | Tuned | 0.8657 | 4,436.53 | 0.8739 | 0.8710 | 4,215.25 | 2,263.67 |
| Linear Regression (Engineered) | Baseline | 0.8653 | 4,441.26 | 0.8735 | 0.8706 | 4,221.41 | 2,252.50 |
| Stacking Ensemble (Ridge+GBR+XGB+RF) | Tuned | 0.8651 | 4,446.53 | 0.8729 | 0.8700 | 4,231.99 | 2,275.78 |
| Gradient Boosting (Raw) | Tuned | 0.8604 | 4,524.06 | 0.8614 | 0.8582 | 4,420.09 | 2,452.54 |
| XGBoost (Engineered) | Tuned | 0.8593 | 4,545.57 | 0.8638 | 0.8607 | 4,380.93 | 2,430.32 |
| Random Forest (Raw) | Tuned | 0.8593 | 4,546.45 | 0.8601 | 0.8569 | 4,439.80 | 2,448.24 |
| LightGBM (Engineered) | Tuned | 0.8580 | 4,564.21 | 0.8611 | 0.8579 | 4,424.43 | 2,438.97 |
| Linear Regression (Raw) | Baseline | 0.7440 | 6,133.70 | 0.7482 | 0.7424 | 5,957.14 | 4,156.08 |

*Why does the tuned Engineered Lasso model outperform raw linear and tree ensembles?*  
Domain-grounded interaction features (`smoker_x_obese`, `smoker_x_bmi`, `smoker_x_age`, `obese`, `age_sq`) directly capture the dataset's piecewise-linear structure across risk tiers, boosting CV R² from `0.7440` to **`0.8661`** (Test R² **`0.8732`**) and cutting Test RMSE by **`29.1%`** (`INR 5,957 -> INR 4,226`).

---

## Repository Structure

```text
medibuddy-capstone/
├── data/
│   ├── Assignment_Capstone_Project.pdf
│   ├── Medibuddy_insurance_data_personal_details.xlsx
│   ├── Medibuddy_Insurance_Data_Price.xlsx
│   └── Workflow.xlsx
├── notebooks/
│   └── MediBuddy_Capstone_Project.ipynb   # Executed notebook with inline outputs & charts
├── outputs/
│   ├── figures/                           # All EDA & ML diagnostic plots
│   ├── best_medibuddy_model.joblib        # Winning tuned pipeline
│   ├── eda_summary.json                   # Exact statistical test outputs
│   ├── merged_medibuddy_data.csv          # Clean merged dataset (1,338 rows)
│   ├── ml_results.json                    # Full CV/test metrics & tuned params
│   └── model_comparison.csv               # All 28 evaluated models ranked
├── src/
│   ├── eda_analysis.py                    # Reproducible EDA & chart generation
│   ├── features.py                        # Leak-free feature engineering transformer
│   ├── train_models.py                    # Benchmarking, CV, & hyperparameter tuning
│   ├── predict.py                         # CLI & Python inference script
│   └── build_notebook.py                  # Programmatic notebook builder
├── REPORT.md                              # Detailed written analysis & recommendations
├── requirements.txt
└── README.md
```

---

## How to Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run EDA and generate statistical summaries + figures
python src/eda_analysis.py

# 3. Train, cross-validate, and hyperparameter-tune ML models
python src/train_models.py

# 4. Run a prediction from the command line
python src/predict.py --age 35 --sex male --bmi 24.5 --children 1 --smoker no --region southwest
```

See [REPORT.md](REPORT.md) for the full narrative report and [notebooks/MediBuddy_Capstone_Project.ipynb](notebooks/MediBuddy_Capstone_Project.ipynb) for the interactive notebook.

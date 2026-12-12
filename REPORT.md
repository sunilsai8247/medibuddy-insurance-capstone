# MediBuddy Insurance Capstone Project — Technical & Business Report

## 1. Executive Summary

MediBuddy (from Medi Assist, founded in 2000 and based in Bangalore, India) is a digital healthcare platform covering inpatient hospitalization, outpatient services, and corporate wellness benefits. This capstone project combines two pre-policy and personal-details datasets (`1,338` unique policy IDs) to answer eight core underwriting and policy-design questions, followed by a cross-validated and hyperparameter-tuned machine learning pipeline to predict policy spend (`charges in INR`).

**Bottom-line insights:**
- **Primary claim drivers:** Smoking status (`smoker`) and its interaction with Body Mass Index (`bmi >= 30`), followed by `age` and `children`. Together, smokers represent only **20.48%** of policyholders (`274 / 1,338`) yet account for **49.46%** of total claim payouts (`INR 17,755,824.99`).
- **Gender & Geography:** Neither `sex` (`p = 0.7287` Mann-Whitney; OLS `p = 0.6933` after controlling for smoking) nor `region` (`p = 0.1923` Kruskal-Wallis) warrants restrictive policy constraints or separate regional products.
- **Predictive Modeling:** A hyperparameter-tuned **`Lasso` pipeline with domain-engineered interaction features** (`alpha = 25.0`) achieved the best 5-fold cross-validation accuracy (**CV $R^2 = 0.8661$**, **CV RMSE = `INR 4,429.55`**) and generalized strongly to the held-out 20% test set (**Test $R^2 = 0.8732$**, **Adjusted $R^2 = 0.8703$**, **Test RMSE = `INR 4,226.21`**, **Test MAE = `INR 2,265.66`**), outperforming raw linear regression (`Test R² = 0.7482`) and tuned tree ensembles (`Gradient Boosting`, `XGBoost`, `LightGBM`, `Random Forest`).

---

## 2. Data Integration & Quality Audit

- **Source 1 (`Medibuddy_insurance_data_personal_details.xlsx`):** `1,338` rows × `4` columns (`Policy no.`, `children`, `smoker`, `region`), `0` nulls, `0` duplicates.
- **Source 2 (`Medibuddy_Insurance_Data_Price.xlsx`):** `1,338` rows × `5` columns (`Policy no.`, `age`, `sex`, `bmi`, `charges in INR`), `0` nulls, `0` duplicates.
- **Join Strategy:** Inner join on `Policy no.` (`100%` key overlap across all `1,338` policies). Note that `Workflow.xlsx` suggested checking `pd.concat(..., on='Charges in INR')` as a rough hint; joining on the true primary key `Policy no.` prevents row misalignment.
- **Modeling Deduplication Audit:** While all `1,338` `Policy no.` values are unique, feature-level inspection revealed **1 exact duplicate record** across all features and target (`PLC158653` and `PLC162127`: 19-year-old male, BMI `30.59`, `0` children, non-smoker, northwest, `INR 1,639.5631`). Removing that 1 duplicate (`n = 1,337`) prior to the 80/20 train/test split prevents train-to-test leakage.

![Correlation Heatmap](outputs/figures/eda_correlation_heatmap.png)

---

## 3. Detailed Answers to the 8 Business Questions

### Q1. Does the gender of the person matter for the company as a constraint for extending policies?
- **Female (`n = 662`):** Mean = `INR 12,569.58`, Median = `INR 9,412.96`, SD = `INR 11,128.70` (Range: `1,607.51 – 63,770.43`)
- **Male (`n = 676`):** Mean = `INR 13,956.75`, Median = `INR 9,369.62`, SD = `INR 12,971.03` (Range: `1,121.87 – 62,592.87`)
- **Hypothesis Tests:**
  - Welch's t-test: $t = 2.1009,\ p = 0.0358$ (Cohen's $d = 0.1147$, negligible effect)
  - Mann-Whitney U test (robust to skew): $U = 226,208.0,\ p = 0.7287$ (not significant)
  - Confounding check: Male smoking rate is `23.52%` vs Female `17.37%` ($\chi^2\ p = 0.0065$). In a multivariable OLS regression controlling for `age`, `bmi`, `children`, `smoker`, and `region`, `sex[male]` has coefficient **`-INR 131.31`** ($p = 0.6933$).
- **Conclusion:** **No.** Gender does not drive claim differences once smoking status is accounted for and should **not** be used as a constraint for extending policies.

![Q1 Gender Analysis](outputs/figures/q1_gender_charges.png)

---

### Q2. What is the average amount of money the company spent over each policy cover?
- **Mean Spend per Policy:** **`INR 13,270.42`** (95% Confidence Interval: `INR 12,620.95 – INR 13,919.89`)
- **Median Spend per Policy:** **`INR 9,382.03`** (IQR = `INR 11,899.63`)
- **Dispersion & Range:** SD = `INR 12,110.01`, Min = `INR 1,121.87`, Max = `INR 63,770.43`
- **Total Portfolio Spend (`n = 1,338`):** **`INR 17,755,824.99`**
- **Conclusion:** Because claim amounts are right-skewed (`mean > median` by `INR 3,888.39`), MediBuddy should budget reserves around the mean (`INR 13,270.42`) while recognizing that typical non-high-risk claims cluster below `INR 9,382.03`.

![Q2 Overall Distribution](outputs/figures/q2_overall_charges_distribution.png)

---

### Q3. Could you advise if the company needs to offer separate policies based upon the geographic location of the person?
| Region | Count | Mean Charges (INR) | Median Charges (INR) | Mean BMI | Smoker Rate |
|---|---:|---:|---:|---:|---:|
| `northeast` | 324 | 13,406.38 | 10,057.65 | 29.17 | 20.68% |
| `northwest` | 325 | 12,417.58 | 8,965.80 | 29.20 | 17.85% |
| `southeast` | 364 | 14,735.41 | 9,294.13 | 33.36 | 25.00% |
| `southwest` | 325 | 12,346.94 | 8,798.59 | 30.60 | 17.85% |

- **Statistical Tests:** One-way ANOVA yields $F = 2.9696,\ p = 0.0309$, **but** Kruskal-Wallis yields $H = 4.7342,\ p = 0.1923$ (not significant), and ANOVA restricted to non-smokers yields $p = 0.0917$.
- **Why does `southeast` look higher?** It has the highest obesity/BMI (`33.36`) and highest smoking prevalence (`25.0%`), not an inherent regional cost effect.
- **Conclusion:** **No separate regional policy plans are needed.** Pricing based on individual health risk (`smoker`, `bmi`, `age`) already explains the regional variation; targeted wellness outreach in `southeast` is recommended instead.

![Q3 Region Analysis](outputs/figures/q3_region_analysis.png)

---

### Q4. Does the number of dependents make a difference in the amount claimed?
| Children | Count | Mean Charges (INR) | Median Charges (INR) | SD (INR) |
|---:|---:|---:|---:|---:|
| 0 | 574 | 12,365.98 | 9,856.95 | 12,023.29 |
| 1 | 324 | 12,731.17 | 8,483.87 | 11,823.63 |
| 2 | 240 | 15,073.56 | 9,264.98 | 12,891.37 |
| 3 | 157 | 15,355.32 | 10,600.55 | 12,330.87 |
| 4 | 25 | 13,850.66 | 11,033.66 | 9,139.22 |
| 5 | 18 | 8,786.04 | 8,589.57 | 3,808.44 |

- **Statistical Tests:** ANOVA $F = 3.2969,\ p = 0.0058$; Kruskal-Wallis $H = 29.4871,\ p < 0.0001$; Spearman $\rho = 0.1333\ (p < 0.0001)$.
- **Conclusion:** **Yes, with modest magnitude.** Mean claims rise steadily from `0` (`INR 12,365.98`) through `3` dependents (`INR 15,355.32`). Sample sizes for `4` (`n = 25`) and `5` (`n = 18`) dependents are too small for strict separate pricing rules.

![Q4 Dependents Analysis](outputs/figures/q4_children_analysis.png)

---

### Q5. Does a study of a person's BMI give the company any idea for the insurance claim that it would extend?
- **Overall Correlation:** Pearson $r = 0.1983\ (p = 2.46 \times 10^{-13})$, Spearman $\rho = 0.1194\ (p < 0.0001)$.
- **Critical Interaction Effect (`BMI × Smoker`):**
  - **Non-smokers:** Weak correlation ($r = 0.0840,\ p = 0.0061$); Normal BMI averages `INR 7,685.66` vs Obese `INR 8,842.69`.
  - **Smokers:** Very strong correlation ($r = 0.8065,\ p = 5.02 \times 10^{-64}$)! Claims jump abruptly at the obesity cutoff (`BMI >= 30`):
    - Smoker + Normal BMI (`18.5–24.9`, `n=50`): Mean `INR 19,942.22`
    - Smoker + Overweight (`25.0–29.9`, `n=74`): Mean `INR 22,495.87`
    - Smoker + Obese (`>= 30.0`, `n=145`): Mean **`INR 41,557.99`** (nearly **2×** higher than non-obese smokers!)
- **Conclusion:** **Yes — strongly so when combined with smoking status.** Studying BMI reveals a sharp risk threshold at `BMI = 30` for smokers.

![Q5 BMI Analysis](outputs/figures/q5_bmi_analysis.png)

---

### Q6. Is it needed for the company to understand whether the person covered is a smoker or a non-smoker?
- **Non-Smokers (`n = 1,064`, `79.52%` of policies):** Mean = `INR 8,434.27`, Median = `INR 7,345.41`, SD = `INR 5,993.78`
- **Smokers (`n = 274`, `20.48%` of policies):** Mean = **`INR 32,050.23`**, Median = **`INR 34,456.35`**, SD = `INR 11,541.55`
- **Impact:** Smokers cost **3.80×** more on average and consume **49.46%** of total company payouts despite being only **20.48%** of policyholders.
- **Statistical Tests:** Welch's $t = 32.7519\ (p = 5.89 \times 10^{-103})$, Mann-Whitney $p = 5.27 \times 10^{-130}$, Cohen's $d = 3.1613$ (massive effect size).
- **Conclusion:** **Absolutely essential.** Smoking status is the single strongest predictor of claim severity.

![Q6 Smoker Analysis](outputs/figures/q6_smoker_analysis.png)

---

### Q7. Does age have any barrier on the insurance claimed?
- **Age Range Covered:** `18` to `64` years (no hard upper-age exclusion observed within working-age adults).
- **Trend:** Pearson $r = 0.2990\ (p = 4.89 \times 10^{-29})$, Spearman $\rho = 0.5344\ (p = 1.13 \times 10^{-99})$.
- **Cost Slope:** Charges increase by approximately **`+INR 257.72 per year of age`** overall (`+INR 267.25/year` among non-smokers), rising from `INR 9,087.02` (`18–25`) to `INR 18,795.99` (`56–64`).
- **Structural Pattern:** Plotting `age` vs `charges` shows three cleanly separated parallel tiers (Non-Smoker, Smoker + Non-Obese, Smoker + Obese), each rising steadily with age.
- **Conclusion:** **Age is not a coverage barrier in this cohort (`18–64`), but it is a steady baseline cost multiplier** that shifts the baseline claim floor upward across every risk tier.

![Q7 Age Analysis](outputs/figures/q7_age_analysis.png)

---

### Q8. Can the company extend certain discounts after checking the health status (BMI) in this case?
- **Overall BMI Comparison:** Non-obese (`BMI < 30`) average **`INR 10,713.67`** (Normal `18.5–24.9`: `INR 10,409.34`) vs Obese (`BMI >= 30`) **`INR 15,552.34`** (Welch $p = 3.50 \times 10^{-14}$, Mann-Whitney $p = 0.00011$).
- **Stratified Evidence:**
  - Within **non-smokers**: Non-obese (`INR 7,977.03`) vs Obese (`INR 8,842.69`), Mann-Whitney $p = 0.0053$ (statistically significant savings of ~`INR 866/yr` on average with tighter variance).
  - Within **smokers**: Non-obese (`INR 21,363.22`) vs Obese (`INR 41,557.99`), $p = 1.88 \times 10^{-88}$ (massive `INR 20,195/yr` claim differential!).
- **Recommended Discount Strategy:**
  1. **Healthy-BMI Non-Smoker Discount:** Extend a preferred-health premium discount (`5%–10%`) to non-smokers in the Normal BMI bracket (`18.5–24.9`), where claims average just `INR 7,685.66`.
  2. **Step-Down Wellness Rewards:** Offer renewal rebates to obese policyholders (especially smokers with `BMI >= 30`) who reduce BMI below `30.0` or enroll in verified smoking-cessation programs, directly mitigating the `INR 41,558` high-claim cluster.

---

## 4. Machine Learning Modeling & Hyperparameter Tuning

### 4.1 Pipeline & Validation Design
- **Data Split:** `80%` Training (`n = 1,069`) / `20%` Held-out Test (`n = 268`), stratified across the 4 `(smoker × obese)` risk tiers (`random_state = 42`).
- **Preprocessing (Leak-Free):** `StandardScaler` for numeric columns and `OneHotEncoder(drop='first')` for categoricals inside `sklearn.pipeline.Pipeline`.
- **Feature Engineering (`src/features.py`):** Added `obese (bmi >= 30)`, `smoker_x_bmi`, `smoker_x_obese`, `smoker_x_age`, and `age_sq` to capture the domain interactions uncovered in EDA.
- **Validation & Tuning:** 5-fold `KFold` cross-validation on `X_train` with `GridSearchCV` / `RandomizedSearchCV` (`n_iter = 40`), selecting the final winner strictly by lowest **5-fold CV RMSE** to avoid test-set selection bias.

### 4.2 Top Models Comparison

| Rank | Model | Stage | CV R² | CV RMSE (INR) | CV MAE (INR) | Test R² | Test Adj. R² | Test RMSE (INR) | Test MAE (INR) | Test MAPE |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Lasso (Engineered, `alpha=25.0`)** | **Tuned** | **0.8661** | **4,429.55** | **2,388.88** | **0.8732** | **0.8703** | **4,226.21** | **2,265.66** | **26.27%** |
| 2 | Ridge (Engineered, `alpha=5.0`) | Tuned | 0.8657 | 4,436.53 | 2,389.63 | 0.8739 | 0.8710 | 4,215.25 | 2,263.67 | 25.84% |
| 3 | Linear Regression (Engineered) | Baseline | 0.8653 | 4,441.26 | 2,395.64 | 0.8735 | 0.8706 | 4,221.41 | 2,252.50 | 25.61% |
| 4 | Stacking Ensemble (Ridge+GBR+XGB+RF) | Tuned | 0.8651 | 4,446.53 | 2,407.09 | 0.8729 | 0.8700 | 4,231.99 | 2,275.78 | 25.66% |
| 5 | Gradient Boosting (Raw) | Tuned | 0.8604 | 4,524.06 | 2,546.63 | 0.8614 | 0.8582 | 4,420.09 | 2,452.54 | 28.31% |
| 6 | Gradient Boosting (Engineered) | Tuned | 0.8592 | 4,544.87 | 2,567.02 | 0.8618 | 0.8586 | 4,413.31 | 2,476.63 | 29.27% |
| 7 | XGBoost (Engineered) | Tuned | 0.8593 | 4,545.57 | 2,537.67 | 0.8638 | 0.8607 | 4,380.93 | 2,430.32 | 27.04% |
| 8 | Random Forest (Raw) | Tuned | 0.8593 | 4,546.45 | 2,595.19 | 0.8601 | 0.8569 | 4,439.80 | 2,448.24 | 27.46% |
| 9 | Polynomial deg=2 + Ridge (Engineered) | Tuned | 0.8590 | 4,546.41 | 2,510.37 | 0.8686 | 0.8655 | 4,303.75 | 2,341.25 | 26.28% |
| 10 | LightGBM (Engineered) | Tuned | 0.8580 | 4,564.21 | 2,534.26 | 0.8611 | 0.8579 | 4,424.43 | 2,438.97 | 27.14% |
| — | Linear Regression (Raw) | Baseline | 0.7440 | 6,133.70 | 4,238.99 | 0.7482 | 0.7424 | 5,957.14 | 4,156.08 | 40.43% |

*(Full 28-row benchmark available in `outputs/model_comparison.csv`.)*

![ML Model Comparison](outputs/figures/ml_model_comparison.png)

### 4.3 Diagnostics & Feature Importance

- **Generalization:** CV $R^2$ (`0.8661`) and Test $R^2$ (`0.8732`) match closely with zero overfitting.
- **Permutation Importance (Test $R^2$ drop):**
  1. `smoker`: **1.5437** ($\pm 0.1435$)
  2. `bmi`: **0.2999** ($\pm 0.0355$)
  3. `age`: **0.1710** ($\pm 0.0151$)
  4. `children`: **0.0103** ($\pm 0.0029$)
  5. `region`: **0.0030** ($\pm 0.0008$)
  6. `sex`: **0.0004** ($\pm 0.0008$)

| Actual vs Predicted | Residuals Diagnostics |
|---|---|
| ![Actual vs Predicted](outputs/figures/ml_actual_vs_predicted.png) | ![Residual Diagnostics](outputs/figures/ml_residuals_diagnostics.png) |

![Feature Importance](outputs/figures/ml_feature_importance.png)

---

## 5. Conclusion & Actionable Recommendations

1. **Prioritize Smoking & BMI Screening:** Focus underwriting precision on `smoker` status and the `BMI >= 30` threshold rather than `sex` or `region`.
2. **Launch Tiered Wellness Discounts:** Reward non-smokers with normal BMI (`18.5–24.9`) and incentivize obese smokers (`BMI >= 30`) to enroll in health/cessation programs.
3. **Deploy the Tuned Lasso Pipeline (`outputs/best_medibuddy_model.joblib`):** Fast, interpretable, regularized, and achieves `R² = 0.8732` (`RMSE = INR 4,226.21`) on unseen policyholders via `src/predict.py`.

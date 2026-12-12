"""Build the complete MediBuddy Capstone Jupyter Notebook programmatically."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        md(
            """
# MediBuddy Insurance Capstone Project
**Exploratory Data Analysis, Statistical Hypothesis Testing & Hyperparameter-Tuned Machine Learning**

This notebook completes the full MediBuddy assignment:
1. Merges and audits the two Excel datasets (`Medibuddy_insurance_data_personal_details.xlsx` and `Medibuddy_Insurance_Data_Price.xlsx`) on `Policy no.`.
2. Answers all **8 business & underwriting questions** using descriptive statistics, statistical tests, and visual evidence.
3. Benchmarks, validates, and hyperparameter-tunes multiple regression models (with domain-engineered interaction features) to predict `charges in INR` with maximum accuracy.
"""
        ),
        code(
            """
import json
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path("..").resolve()
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

sns.set_theme(style="whitegrid", context="notebook", palette="Set2")
plt.rcParams["figure.dpi"] = 115
"""
        ),
        md("## 1. Load, Merge, and Audit the Datasets"),
        code(
            """
df_personal = pd.read_excel(DATA_DIR / "Medibuddy_insurance_data_personal_details.xlsx")
df_price = pd.read_excel(DATA_DIR / "Medibuddy_Insurance_Data_Price.xlsx")

df_personal.columns = [c.strip() for c in df_personal.columns]
df_price.columns = [c.strip() for c in df_price.columns]

print("Personal details shape:", df_personal.shape)
print("Price data shape:", df_price.shape)
print("Exact Policy no. match:", set(df_personal["Policy no."]) == set(df_price["Policy no."]))

df = pd.merge(df_personal, df_price, on="Policy no.", how="inner")
df = df.rename(columns={"Policy no.": "policy_no", "charges in INR": "charges"})
print("Merged shape:", df.shape)
print("\\nMissing values per column:\\n", df.isnull().sum())
df.head()
"""
        ),
        code(
            """
feature_cols = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
print("Duplicate Policy IDs:", df["policy_no"].duplicated().sum())
print("Duplicate feature+target rows (ignoring Policy no.):", df.duplicated(subset=feature_cols).sum())
df.describe(include="all").T
"""
        ),
        md("## 2. Answering the 8 Business Analysis Questions"),
        md("### Q1. Does the gender of the person matter for the company as a constraint for extending policies?"),
        code(
            """
male = df[df["sex"] == "male"]["charges"]
female = df[df["sex"] == "female"]["charges"]

display(df.groupby("sex")["charges"].agg(["count", "mean", "median", "std", "min", "max"]).round(2))

t_stat, p_welch = stats.ttest_ind(male, female, equal_var=False)
u_stat, p_mw = stats.mannwhitneyu(male, female, alternative="two-sided")
ols = smf.ols("charges ~ age + C(sex) + bmi + children + C(smoker) + C(region)", data=df).fit()

print(f"Welch t-test: t = {t_stat:.4f}, p = {p_welch:.4f}")
print(f"Mann-Whitney U test: U = {u_stat:.1f}, p = {p_mw:.4f}")
print("Smoker rate by sex:\\n", pd.crosstab(df["sex"], df["smoker"], normalize="index").round(4))
print(f"OLS coefficient for sex[male] controlling for confounders: INR {ols.params['C(sex)[T.male]']:.2f} (p = {ols.pvalues['C(sex)[T.male]']:.4f})")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(data=df, x="charges", hue="sex", kde=True, bins=35, alpha=0.45, ax=axes[0])
axes[0].set_title("Charges Histogram by Gender")
sns.boxplot(data=df, x="sex", y="charges", hue="smoker", ax=axes[1])
axes[1].set_title("Charges by Gender & Smoker Status")
plt.tight_layout()
plt.show()
"""
        ),
        md(
            "**Conclusion (Q1):** No. Median charges (`INR 9,412.96` female vs `INR 9,369.62` male) are virtually identical (`Mann-Whitney p = 0.7287`), and once smoking status (`23.52%` male vs `17.37%` female) is controlled for in OLS, gender has no significant effect (`p = 0.6933`)."
        ),
        md("### Q2. What is the average amount of money the company spent over each policy cover?"),
        code(
            """
mean_c = df["charges"].mean()
median_c = df["charges"].median()
ci_low, ci_high = stats.t.interval(0.95, df=len(df)-1, loc=mean_c, scale=stats.sem(df["charges"]))

print(f"Total policies: {len(df)}")
print(f"Total portfolio spend: INR {df['charges'].sum():,.2f}")
print(f"Average (Mean) spend per policy: INR {mean_c:,.2f} (95% CI: INR {ci_low:,.2f} - INR {ci_high:,.2f})")
print(f"Median spend per policy: INR {median_c:,.2f}")
print(f"Std Dev: INR {df['charges'].std():,.2f}")

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.histplot(df["charges"], bins=40, kde=True, color="#2b7bba", alpha=0.6, ax=ax)
ax.axvline(mean_c, color="red", linestyle="--", lw=2, label=f"Mean: INR {mean_c:,.2f}")
ax.axvline(median_c, color="green", linestyle="-.", lw=2, label=f"Median: INR {median_c:,.2f}")
ax.set_title("Overall Distribution of Policy Charges (INR)")
ax.legend()
plt.show()
"""
        ),
        md("### Q3. Should the company offer separate policies based upon geographic location?"),
        code(
            """
reg_summary = df.groupby("region").agg(
    count=("charges", "count"),
    mean_charges=("charges", "mean"),
    median_charges=("charges", "median"),
    mean_bmi=("bmi", "mean"),
    smoker_rate=("smoker", lambda s: (s == "yes").mean()),
).round(4)
display(reg_summary)

groups = [g["charges"].values for _, g in df.groupby("region")]
f_reg, p_anova = stats.f_oneway(*groups)
h_reg, p_kw = stats.kruskal(*groups)
print(f"One-way ANOVA across regions: F = {f_reg:.4f}, p = {p_anova:.4f}")
print(f"Kruskal-Wallis across regions: H = {h_reg:.4f}, p = {p_kw:.4f}")

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.boxplot(data=df, x="region", y="charges", hue="smoker", ax=ax)
ax.set_title("Charges by Region and Smoker Status")
plt.show()
"""
        ),
        md(
            "**Conclusion (Q3):** No separate regional policies are needed. Non-parametric Kruskal-Wallis is not significant (`p = 0.1923`); `southeast`'s higher mean (`INR 14,735.41`) is driven by its higher smoking rate (`25.0%`) and BMI (`33.36`)."
        ),
        md("### Q4. Does the number of dependents make a difference in the amount claimed?"),
        code(
            """
display(df.groupby("children")["charges"].agg(["count", "mean", "median", "std"]).round(2))
ch_groups = [g["charges"].values for _, g in df.groupby("children")]
print("ANOVA p-value:", round(stats.f_oneway(*ch_groups)[1], 4))
print("Kruskal-Wallis p-value:", round(stats.kruskal(*ch_groups)[1], 6))
print("Spearman rho:", round(stats.spearmanr(df["children"], df["charges"])[0], 4))

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.boxplot(data=df, x="children", y="charges", ax=ax)
ax.set_title("Charges by Number of Dependents (Children)")
plt.show()
"""
        ),
        md("### Q5. Does a study of BMI give the company insight into insurance claims?"),
        code(
            """
def bmi_cat(b):
    if b < 18.5: return "Underweight (<18.5)"
    if b < 25.0: return "Normal (18.5-24.9)"
    if b < 30.0: return "Overweight (25.0-29.9)"
    return "Obese (>=30.0)"

df["bmi_cat"] = pd.Categorical(
    df["bmi"].apply(bmi_cat),
    categories=["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25.0-29.9)", "Obese (>=30.0)"],
    ordered=True,
)
display(df.groupby(["smoker", "bmi_cat"], observed=False)["charges"].agg(["count", "mean", "median"]).round(2))

r_all = stats.pearsonr(df["bmi"], df["charges"])[0]
r_smk = stats.pearsonr(df[df["smoker"]=="yes"]["bmi"], df[df["smoker"]=="yes"]["charges"])[0]
r_ns = stats.pearsonr(df[df["smoker"]=="no"]["bmi"], df[df["smoker"]=="no"]["charges"])[0]
print(f"Pearson r (Overall): {r_all:.4f} | (Smokers): {r_smk:.4f} | (Non-smokers): {r_ns:.4f}")

fig, ax = plt.subplots(figsize=(9, 5))
sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", alpha=0.75, ax=ax)
ax.axvline(30, color="black", ls="--", label="BMI = 30 (Obesity Cutoff)")
ax.set_title("BMI vs Charges (Strong Smoker x Obesity Threshold Effect)")
ax.legend()
plt.show()
"""
        ),
        md("### Q6. Is it necessary to understand whether the person is a smoker or non-smoker?"),
        code(
            """
display(df.groupby("smoker")["charges"].agg(["count", "mean", "median", "std"]).round(2))
smk = df[df["smoker"] == "yes"]["charges"]
nsmk = df[df["smoker"] == "no"]["charges"]
print(f"Smokers = {len(smk)/len(df)*100:.2f}% of policies, {smk.sum()/df['charges'].sum()*100:.2f}% of total spend")
print(f"Mean ratio (Smoker / Non-Smoker): {smk.mean()/nsmk.mean():.2f}x")
print(f"Welch t-test p-value: {stats.ttest_ind(smk, nsmk, equal_var=False)[1]:.2e}")
"""
        ),
        md("### Q7. Does age have any barrier on the insurance claimed?"),
        code(
            """
slope, _, r_age, p_age, _ = stats.linregress(df["age"], df["charges"])
rho_age, p_rho = stats.spearmanr(df["age"], df["charges"])
print(f"Age range: {df['age'].min()} to {df['age'].max()}")
print(f"Pearson r = {r_age:.4f} (p = {p_age:.2e}) | Spearman rho = {rho_age:.4f} (p = {p_rho:.2e})")
print(f"Linear slope: +INR {slope:,.2f} per year of age")

df["risk_tier"] = np.where(
    df["smoker"] == "no", "Non-Smoker",
    np.where(df["bmi"] >= 30, "Smoker + Obese (BMI>=30)", "Smoker + Non-Obese (BMI<30)")
)
fig, ax = plt.subplots(figsize=(9, 5))
sns.scatterplot(data=df, x="age", y="charges", hue="risk_tier", alpha=0.75, ax=ax)
ax.set_title("Age vs Charges Across Three Risk Tiers")
plt.show()
"""
        ),
        md("### Q8. Can the company extend certain discounts after checking BMI health status?"),
        code(
            """
non_obese = df[df["bmi"] < 30]["charges"]
obese = df[df["bmi"] >= 30]["charges"]
print(f"Non-obese (BMI < 30) mean: INR {non_obese.mean():,.2f} vs Obese (BMI >= 30) mean: INR {obese.mean():,.2f}")
print(f"Welch p-value: {stats.ttest_ind(obese, non_obese, equal_var=False)[1]:.2e}")
print(f"Normal BMI (18.5-24.9) Non-smoker mean: INR {df[(df['smoker']=='no') & (df['bmi']>=18.5) & (df['bmi']<25)]['charges'].mean():,.2f}")
"""
        ),
        md(
            "**Conclusion (Q8):** Yes. Non-obese policyholders (`BMI < 30`) cost significantly less (`INR 10,713.67` vs `INR 15,552.34`), and non-smokers in the Normal BMI range (`18.5–24.9`) average only `INR 7,685.66`. MediBuddy can extend preferred-health discounts to Normal-BMI non-smokers and renewal incentives to high-BMI/smoking policyholders who improve their BMI or quit smoking."
        ),
        md("## 3. Machine Learning Modeling, Cross-Validation & Hyperparameter Tuning"),
        code(
            """
comp_df = pd.read_csv(OUT_DIR / "model_comparison.csv")
with open(OUT_DIR / "ml_results.json", "r", encoding="utf-8") as f:
    ml_res = json.load(f)

print("Winner Model:", ml_res["winner_model"])
print("Best Hyperparameters:", ml_res["winner_best_params"])
print("Test Metrics:", ml_res["winner_test_metrics"])
display(comp_df.head(12))
"""
        ),
        code(
            """
# Verify winning model directly on the held-out test set & inspect diagnostics
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

raw_cols = ["age", "sex", "bmi", "children", "smoker", "region"]
df_clean = df[~df.duplicated(subset=raw_cols + ["charges"], keep="first")].reset_index(drop=True)
X = df_clean[raw_cols]
y = df_clean["charges"].values
strata = df_clean["smoker"] + "_" + (df_clean["bmi"] >= 30.0).astype(str)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=strata)

best_model = joblib.load(OUT_DIR / "best_medibuddy_model.joblib")
y_pred = best_model.predict(X_test)
print(f"Verified Held-Out Test R²: {r2_score(y_test, y_pred):.4f}")
print(f"Verified Held-Out Test RMSE: INR {root_mean_squared_error(y_test, y_pred):,.2f}")
print(f"Verified Held-Out Test MAE: INR {mean_absolute_error(y_test, y_pred):,.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(x=y_test, y=y_pred, hue=X_test["smoker"], alpha=0.8, ax=axes[0])
lims = [0, max(y_test.max(), y_pred.max()) * 1.05]
axes[0].plot(lims, lims, "r--")
axes[0].set_title(f"Actual vs Predicted ({ml_res['winner_model']})")
axes[0].set_xlabel("Actual Charges (INR)")
axes[0].set_ylabel("Predicted Charges (INR)")

sns.histplot(y_test - y_pred, bins=30, kde=True, ax=axes[1])
axes[1].axvline(0, color="red", ls="--")
axes[1].set_title("Test Residual Distribution")
axes[1].set_xlabel("Residual (INR)")
plt.tight_layout()
plt.show()
"""
        ),
        md("## 4. Sample Inference Using Saved Pipeline"),
        code(
            """
from predict import predict_charges

sample_low = predict_charges(age=35, sex="male", bmi=24.5, children=1, smoker="no", region="southwest")
sample_high = predict_charges(age=35, sex="male", bmi=33.5, children=1, smoker="yes", region="southeast")
print(f"Healthy Non-Smoker (35y, BMI 24.5): INR {sample_low:,.2f}")
print(f"Obese Smoker (35y, BMI 33.5):      INR {sample_high:,.2f}")
"""
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    }
    nb_path = NB_DIR / "MediBuddy_Capstone_Project.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Wrote notebook:", nb_path)


if __name__ == "__main__":
    main()

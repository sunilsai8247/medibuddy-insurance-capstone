import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "outputs" / "figures"
OUT_DIR = ROOT / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", palette="Set2")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


def load_merged_data() -> pd.DataFrame:
    personal = pd.read_excel(DATA_DIR / "Medibuddy_insurance_data_personal_details.xlsx")
    price = pd.read_excel(DATA_DIR / "Medibuddy_Insurance_Data_Price.xlsx")

    # Standardize column names cleanly while keeping clarity
    personal.columns = [c.strip() for c in personal.columns]
    price.columns = [c.strip() for c in price.columns]

    assert set(personal["Policy no."]) == set(price["Policy no."]), "Policy no. mismatch!"
    df = pd.merge(personal, price, on="Policy no.", how="inner")
    df = df.rename(columns={"Policy no.": "policy_no", "charges in INR": "charges"})
    return df


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight (<18.5)"
    if bmi < 25.0:
        return "Normal (18.5-24.9)"
    if bmi < 30.0:
        return "Overweight (25.0-29.9)"
    return "Obese (>=30.0)"


def age_group(age: int) -> str:
    if age <= 25:
        return "18-25"
    if age <= 35:
        return "26-35"
    if age <= 45:
        return "36-45"
    if age <= 55:
        return "46-55"
    return "56-64"


def cohens_d(x: pd.Series, y: pd.Series) -> float:
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    pooled_std = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / dof)
    return float((x.mean() - y.mean()) / pooled_std)


def main() -> None:
    df = load_merged_data()
    df["bmi_cat"] = df["bmi"].apply(bmi_category)
    df["bmi_cat"] = pd.Categorical(
        df["bmi_cat"],
        categories=[
            "Underweight (<18.5)",
            "Normal (18.5-24.9)",
            "Overweight (25.0-29.9)",
            "Obese (>=30.0)",
        ],
        ordered=True,
    )
    df["age_group"] = pd.Categorical(
        df["age"].apply(age_group),
        categories=["18-25", "26-35", "36-45", "46-55", "56-64"],
        ordered=True,
    )
    df["obese"] = df["bmi"] >= 30.0

    # Save clean merged CSV for downstream scripts & reproducibility
    df.to_csv(OUT_DIR / "merged_medibuddy_data.csv", index=False)

    feature_cols = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
    dup_feature_rows = int(df.duplicated(subset=feature_cols).sum())
    dup_policy = int(df["policy_no"].duplicated().sum())

    results = {
        "shape": list(df.shape),
        "nulls": df.isnull().sum().to_dict(),
        "dup_policy_no": dup_policy,
        "dup_feature_rows_ignoring_policy": dup_feature_rows,
    }

    # Q1: Gender
    male = df[df["sex"] == "male"]["charges"]
    female = df[df["sex"] == "female"]["charges"]
    t_sex, p_sex_t = stats.ttest_ind(male, female, equal_var=False)
    u_sex, p_sex_u = stats.mannwhitneyu(male, female, alternative="two-sided")
    sex_smoker_ct = pd.crosstab(df["sex"], df["smoker"], normalize="index")
    chi2_sex_smk, p_sex_smk, _, _ = stats.chi2_contingency(pd.crosstab(df["sex"], df["smoker"]))
    ols_full = smf.ols("charges ~ age + C(sex) + bmi + children + C(smoker) + C(region)", data=df).fit()
    results["q1_gender"] = {
        "summary": df.groupby("sex")["charges"].agg(["count", "mean", "median", "std", "min", "max"]).round(2).to_dict("index"),
        "welch_t_stat": round(float(t_sex), 4),
        "welch_p_value": round(float(p_sex_t), 4),
        "mannwhitney_u": round(float(u_sex), 2),
        "mannwhitney_p_value": round(float(p_sex_u), 4),
        "cohens_d": round(cohens_d(male, female), 4),
        "smoker_rate_by_sex": sex_smoker_ct["yes"].round(4).to_dict(),
        "sex_smoker_chi2_p": round(float(p_sex_smk), 4),
        "ols_sex_male_coef": round(float(ols_full.params["C(sex)[T.male]"]), 2),
        "ols_sex_male_p": round(float(ols_full.pvalues["C(sex)[T.male]"]), 4),
    }

    # Plot Q1
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(data=df, x="charges", hue="sex", kde=True, bins=35, alpha=0.45, ax=axes[0])
    axes[0].set_title("Distribution of Insurance Charges by Gender")
    axes[0].set_xlabel("Charges in INR")
    sns.boxplot(data=df, x="sex", y="charges", hue="smoker", ax=axes[1])
    axes[1].set_title("Charges by Gender & Smoker Status")
    axes[1].set_ylabel("Charges in INR")
    fig.savefig(FIG_DIR / "q1_gender_charges.png")
    plt.close(fig)

    # Q2: Average spend
    mean_c = df["charges"].mean()
    sem_c = stats.sem(df["charges"])
    ci_low, ci_high = stats.t.interval(0.95, df=len(df) - 1, loc=mean_c, scale=sem_c)
    results["q2_average_spend"] = {
        "count": int(len(df)),
        "total_spend_inr": round(float(df["charges"].sum()), 2),
        "mean_inr": round(float(mean_c), 2),
        "median_inr": round(float(df["charges"].median()), 2),
        "std_inr": round(float(df["charges"].std()), 2),
        "iqr_inr": round(float(df["charges"].quantile(0.75) - df["charges"].quantile(0.25)), 2),
        "ci95_low_inr": round(float(ci_low), 2),
        "ci95_high_inr": round(float(ci_high), 2),
        "min_inr": round(float(df["charges"].min()), 2),
        "max_inr": round(float(df["charges"].max()), 2),
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["charges"], bins=40, kde=True, color="#2b7bba", alpha=0.6, ax=ax)
    ax.axvline(mean_c, color="red", linestyle="--", linewidth=2, label=f"Mean: INR {mean_c:,.2f}")
    ax.axvline(df["charges"].median(), color="green", linestyle="-.", linewidth=2, label=f"Median: INR {df['charges'].median():,.2f}")
    ax.set_title("Overall Distribution of Policy Charges (INR)")
    ax.set_xlabel("Charges in INR")
    ax.legend()
    fig.savefig(FIG_DIR / "q2_overall_charges_distribution.png")
    plt.close(fig)

    # Q3: Region
    reg_groups = [g["charges"].values for _, g in df.groupby("region")]
    f_reg, p_reg_anova = stats.f_oneway(*reg_groups)
    h_reg, p_reg_kw = stats.kruskal(*reg_groups)
    reg_non_smk = [g["charges"].values for _, g in df[df["smoker"] == "no"].groupby("region")]
    f_reg_ns, p_reg_ns = stats.f_oneway(*reg_non_smk)
    reg_summary = df.groupby("region").agg(
        count=("charges", "count"),
        mean_charges=("charges", "mean"),
        median_charges=("charges", "median"),
        std_charges=("charges", "std"),
        mean_bmi=("bmi", "mean"),
        mean_age=("age", "mean"),
        smoker_rate=("smoker", lambda s: (s == "yes").mean()),
    ).round(4)
    results["q3_region"] = {
        "summary": reg_summary.to_dict("index"),
        "anova_f": round(float(f_reg), 4),
        "anova_p": round(float(p_reg_anova), 4),
        "kruskal_h": round(float(h_reg), 4),
        "kruskal_p": round(float(p_reg_kw), 4),
        "non_smoker_anova_p": round(float(p_reg_ns), 4),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="region", y="charges", hue="smoker", ax=axes[0])
    axes[0].set_title("Charges by Geographic Region & Smoker Status")
    axes[0].set_ylabel("Charges in INR")
    reg_plot = reg_summary.reset_index()
    sns.barplot(data=reg_plot, x="region", y="mean_charges", hue="region", legend=False, ax=axes[1])
    axes[1].set_title("Mean Charges by Region (with Smoker Share Annotated)")
    axes[1].set_ylabel("Mean Charges in INR")
    for idx, row in reg_plot.iterrows():
        axes[1].text(idx, row["mean_charges"] + 300, f"Smoker: {row['smoker_rate']*100:.1f}%\nBMI: {row['mean_bmi']:.1f}", ha="center", fontsize=9)
    fig.savefig(FIG_DIR / "q3_region_analysis.png")
    plt.close(fig)

    # Q4: Dependents / children
    child_groups = [g["charges"].values for _, g in df.groupby("children")]
    f_ch, p_ch_anova = stats.f_oneway(*child_groups)
    h_ch, p_ch_kw = stats.kruskal(*child_groups)
    r_ch, p_ch_r = stats.pearsonr(df["children"], df["charges"])
    rho_ch, p_ch_rho = stats.spearmanr(df["children"], df["charges"])
    results["q4_children"] = {
        "summary": df.groupby("children")["charges"].agg(["count", "mean", "median", "std"]).round(2).to_dict("index"),
        "pearson_r": round(float(r_ch), 4),
        "pearson_p": round(float(p_ch_r), 4),
        "spearman_rho": round(float(rho_ch), 4),
        "spearman_p": round(float(p_ch_rho), 4),
        "anova_f": round(float(f_ch), 4),
        "anova_p": round(float(p_ch_anova), 4),
        "kruskal_h": round(float(h_ch), 4),
        "kruskal_p": round(float(p_ch_kw), 4),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="children", y="charges", ax=axes[0])
    axes[0].set_title("Charges by Number of Dependents (Children)")
    axes[0].set_ylabel("Charges in INR")
    ch_mean = df.groupby("children", as_index=False)["charges"].agg(["mean", "median"])
    axes[1].plot(ch_mean["children"], ch_mean["mean"], marker="o", label="Mean")
    axes[1].plot(ch_mean["children"], ch_mean["median"], marker="s", label="Median")
    axes[1].set_title("Mean & Median Charges by Number of Dependents")
    axes[1].set_xlabel("Number of Children")
    axes[1].set_ylabel("Charges in INR")
    axes[1].legend()
    fig.savefig(FIG_DIR / "q4_children_analysis.png")
    plt.close(fig)

    # Q5: BMI
    r_bmi, p_bmi_r = stats.pearsonr(df["bmi"], df["charges"])
    rho_bmi, p_bmi_rho = stats.spearmanr(df["bmi"], df["charges"])
    smk_df = df[df["smoker"] == "yes"]
    nsmk_df = df[df["smoker"] == "no"]
    r_bmi_smk, p_bmi_smk = stats.pearsonr(smk_df["bmi"], smk_df["charges"])
    r_bmi_nsmk, p_bmi_nsmk = stats.pearsonr(nsmk_df["bmi"], nsmk_df["charges"])
    bmi_cat_summary = df.groupby("bmi_cat", observed=False)["charges"].agg(["count", "mean", "median", "std"]).round(2)
    bmi_smk_summary = df.groupby(["smoker", "bmi_cat"], observed=False)["charges"].agg(["count", "mean", "median", "std"]).round(2)
    results["q5_bmi"] = {
        "overall_pearson_r": round(float(r_bmi), 4),
        "overall_pearson_p": float(p_bmi_r),
        "overall_spearman_rho": round(float(rho_bmi), 4),
        "overall_spearman_p": round(float(p_bmi_rho), 4),
        "smoker_pearson_r": round(float(r_bmi_smk), 4),
        "smoker_pearson_p": float(p_bmi_smk),
        "non_smoker_pearson_r": round(float(r_bmi_nsmk), 4),
        "non_smoker_pearson_p": round(float(p_bmi_nsmk), 4),
        "bmi_category_summary": bmi_cat_summary.to_dict("index"),
        "smoker_x_bmi_summary": {f"{k[0]}|{k[1]}": v for k, v in bmi_smk_summary.to_dict("index").items()},
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", alpha=0.75, ax=axes[0])
    axes[0].axvline(30, color="black", linestyle="--", linewidth=1.2, label="Obesity Threshold (BMI=30)")
    axes[0].set_title("BMI vs Insurance Charges (Colored by Smoker Status)")
    axes[0].set_ylabel("Charges in INR")
    axes[0].legend()
    sns.barplot(data=df, x="bmi_cat", y="charges", hue="smoker", errorbar="ci", ax=axes[1])
    axes[1].set_title("Mean Charges by BMI Category & Smoker Status")
    axes[1].set_ylabel("Mean Charges in INR")
    axes[1].tick_params(axis="x", rotation=20)
    fig.savefig(FIG_DIR / "q5_bmi_analysis.png")
    plt.close(fig)

    # Q6: Smoker
    t_smk, p_smk_t = stats.ttest_ind(smk_df["charges"], nsmk_df["charges"], equal_var=False)
    u_smk, p_smk_u = stats.mannwhitneyu(smk_df["charges"], nsmk_df["charges"], alternative="two-sided")
    total_spend = df["charges"].sum()
    results["q6_smoker"] = {
        "summary": df.groupby("smoker")["charges"].agg(["count", "mean", "median", "std", "min", "max"]).round(2).to_dict("index"),
        "smoker_share_of_policies_pct": round(float(len(smk_df) / len(df) * 100), 2),
        "smoker_share_of_total_spend_pct": round(float(smk_df["charges"].sum() / total_spend * 100), 2),
        "mean_ratio_smoker_to_non_smoker": round(float(smk_df["charges"].mean() / nsmk_df["charges"].mean()), 2),
        "welch_t_stat": round(float(t_smk), 4),
        "welch_p_value": float(p_smk_t),
        "mannwhitney_p_value": float(p_smk_u),
        "cohens_d": round(cohens_d(smk_df["charges"], nsmk_df["charges"]), 4),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="smoker", y="charges", hue="smoker", legend=False, ax=axes[0])
    axes[0].set_title("Charges Distribution: Non-Smoker vs Smoker")
    axes[0].set_ylabel("Charges in INR")
    share_df = pd.DataFrame({
        "Group": ["Non-Smoker", "Smoker", "Non-Smoker", "Smoker"],
        "Metric": ["% of Policies", "% of Policies", "% of Total Spend", "% of Total Spend"],
        "Percentage": [
            len(nsmk_df) / len(df) * 100,
            len(smk_df) / len(df) * 100,
            nsmk_df["charges"].sum() / total_spend * 100,
            smk_df["charges"].sum() / total_spend * 100,
        ],
    })
    sns.barplot(data=share_df, x="Metric", y="Percentage", hue="Group", ax=axes[1])
    axes[1].set_title("Policy Count Share vs Total Spend Share")
    for p in axes[1].patches:
        h = p.get_height()
        if h > 0:
            axes[1].text(p.get_x() + p.get_width() / 2, h + 1, f"{h:.1f}%", ha="center", fontsize=9)
    fig.savefig(FIG_DIR / "q6_smoker_analysis.png")
    plt.close(fig)

    # Q7: Age
    r_age, p_age_r = stats.pearsonr(df["age"], df["charges"])
    rho_age, p_age_rho = stats.spearmanr(df["age"], df["charges"])
    slope_age, intercept_age, _, _, _ = stats.linregress(df["age"], df["charges"])
    slope_ns, _, _, _, _ = stats.linregress(nsmk_df["age"], nsmk_df["charges"])
    age_grp_summary = df.groupby("age_group", observed=False)["charges"].agg(["count", "mean", "median", "std"]).round(2)
    results["q7_age"] = {
        "pearson_r": round(float(r_age), 4),
        "pearson_p": float(p_age_r),
        "spearman_rho": round(float(rho_age), 4),
        "spearman_p": float(p_age_rho),
        "linear_slope_inr_per_year_overall": round(float(slope_age), 2),
        "linear_slope_inr_per_year_non_smokers": round(float(slope_ns), 2),
        "age_group_summary": age_grp_summary.to_dict("index"),
        "min_age": int(df["age"].min()),
        "max_age": int(df["age"].max()),
    }

    df["risk_tier"] = np.where(
        df["smoker"] == "no",
        "Non-Smoker",
        np.where(df["bmi"] >= 30, "Smoker + Obese (BMI>=30)", "Smoker + Non-Obese (BMI<30)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.scatterplot(data=df, x="age", y="charges", hue="risk_tier", alpha=0.75, ax=axes[0])
    axes[0].set_title("Age vs Insurance Charges Across Risk Tiers")
    axes[0].set_ylabel("Charges in INR")
    sns.barplot(data=df, x="age_group", y="charges", hue="smoker", ax=axes[1])
    axes[1].set_title("Mean Charges by Age Group & Smoker Status")
    axes[1].set_ylabel("Mean Charges in INR")
    fig.savefig(FIG_DIR / "q7_age_analysis.png")
    plt.close(fig)

    # Q8: Health Status (BMI) Discounts
    healthy_bmi = df[(df["bmi"] >= 18.5) & (df["bmi"] < 25.0)]
    non_obese = df[df["bmi"] < 30.0]
    obese = df[df["bmi"] >= 30.0]
    t_ob, p_ob_t = stats.ttest_ind(obese["charges"], non_obese["charges"], equal_var=False)
    u_ob, p_ob_u = stats.mannwhitneyu(obese["charges"], non_obese["charges"], alternative="two-sided")

    # Within smokers: obese vs non-obese
    smk_ob = smk_df[smk_df["bmi"] >= 30.0]["charges"]
    smk_nob = smk_df[smk_df["bmi"] < 30.0]["charges"]
    t_smk_ob, p_smk_ob = stats.ttest_ind(smk_ob, smk_nob, equal_var=False)

    # Within non-smokers: obese vs non-obese
    ns_ob = nsmk_df[nsmk_df["bmi"] >= 30.0]["charges"]
    ns_nob = nsmk_df[nsmk_df["bmi"] < 30.0]["charges"]
    t_ns_ob, p_ns_ob = stats.ttest_ind(ns_ob, ns_nob, equal_var=False)
    u_ns_ob, p_ns_ob_u = stats.mannwhitneyu(ns_ob, ns_nob, alternative="two-sided")

    results["q8_bmi_discounts"] = {
        "healthy_bmi_count": int(len(healthy_bmi)),
        "healthy_bmi_mean": round(float(healthy_bmi["charges"].mean()), 2),
        "non_obese_mean": round(float(non_obese["charges"].mean()), 2),
        "obese_mean": round(float(obese["charges"].mean()), 2),
        "obese_vs_non_obese_welch_p": float(p_ob_t),
        "obese_vs_non_obese_mw_p": float(p_ob_u),
        "smoker_non_obese_mean": round(float(smk_nob.mean()), 2),
        "smoker_obese_mean": round(float(smk_ob.mean()), 2),
        "smoker_obese_vs_non_obese_p": float(p_smk_ob),
        "non_smoker_non_obese_mean": round(float(ns_nob.mean()), 2),
        "non_smoker_obese_mean": round(float(ns_ob.mean()), 2),
        "non_smoker_obese_vs_non_obese_welch_p": round(float(p_ns_ob), 4),
        "non_smoker_obese_vs_non_obese_mw_p": round(float(p_ns_ob_u), 4),
    }

    # Correlation heatmap for numeric variables + encoded smoker
    corr_df = df[["age", "bmi", "children", "charges"]].copy()
    corr_df["smoker_yes"] = (df["smoker"] == "yes").astype(int)
    corr_df["sex_male"] = (df["sex"] == "male").astype(int)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_df.corr(), annot=True, fmt=".3f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix of Policyholder Features & Charges")
    fig.savefig(FIG_DIR / "eda_correlation_heatmap.png")
    plt.close(fig)

    with open(OUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("EDA complete. Saved outputs/eda_summary.json and figures.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

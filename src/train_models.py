import json
from pathlib import Path
import sys

import joblib
from lightgbm import LGBMRegressor
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import InsuranceFeatureEngineer

OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"

RANDOM_STATE = 42


def build_preprocessor(use_engineered: bool = False) -> ColumnTransformer:
    num_cols = ["age", "bmi", "children"]
    if use_engineered:
        num_cols = num_cols + ["obese", "smoker_x_bmi", "smoker_x_obese", "smoker_x_age", "age_sq"]
    cat_cols = ["sex", "smoker", "region"]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> dict:
    r2 = float(r2_score(y_true, y_pred))
    n = len(y_true)
    adj_r2 = float(1 - (1 - r2) * (n - 1) / (n - n_features - 1))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    return {
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape_pct": round(mape, 2),
    }


def make_pipeline(estimator, use_engineered: bool = False, poly_degree: int | None = None) -> Pipeline:
    steps = []
    if use_engineered:
        steps.append(("fe", InsuranceFeatureEngineer()))
    steps.append(("prep", build_preprocessor(use_engineered=use_engineered)))
    if poly_degree is not None:
        steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
        steps.append(("poly_scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def main() -> None:
    df = pd.read_csv(OUT_DIR / "merged_medibuddy_data.csv")
    raw_cols = ["age", "sex", "bmi", "children", "smoker", "region"]

    # Check exact duplicate feature+target rows (different Policy no.)
    dup_mask = df.duplicated(subset=raw_cols + ["charges"], keep="first")
    dup_rows = df[df.duplicated(subset=raw_cols + ["charges"], keep=False)]
    df_clean = df[~dup_mask].copy().reset_index(drop=True)

    X = df_clean[raw_cols].copy()
    y = df_clean["charges"].values

    # Stratified split on smoker + obese tier so train and test preserve rare high-cost strata
    strata = df_clean["smoker"] + "_" + (df_clean["bmi"] >= 30.0).astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=strata
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }

    # 1. Baseline model benchmark (Raw features vs Engineered features where appropriate)
    candidates = [
        ("Linear Regression (Raw)", make_pipeline(LinearRegression(), use_engineered=False)),
        ("Ridge Regression (Raw)", make_pipeline(Ridge(alpha=1.0), use_engineered=False)),
        ("Lasso Regression (Raw)", make_pipeline(Lasso(alpha=1.0, max_iter=5000), use_engineered=False)),
        ("Polynomial deg=2 + Ridge (Raw)", make_pipeline(Ridge(alpha=10.0), use_engineered=False, poly_degree=2)),
        ("Linear Regression (Engineered)", make_pipeline(LinearRegression(), use_engineered=True)),
        ("Decision Tree (Raw)", make_pipeline(DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE), use_engineered=False)),
        ("Random Forest (Raw)", make_pipeline(RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1), use_engineered=False)),
        ("Extra Trees (Raw)", make_pipeline(ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1), use_engineered=False)),
        ("Gradient Boosting (Raw)", make_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE), use_engineered=False)),
        ("HistGradientBoosting (Raw)", make_pipeline(HistGradientBoostingRegressor(random_state=RANDOM_STATE), use_engineered=False)),
        ("XGBoost (Raw)", make_pipeline(XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0), use_engineered=False)),
        ("LightGBM (Raw)", make_pipeline(LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1), use_engineered=False)),
        ("Gradient Boosting (Engineered)", make_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE), use_engineered=True)),
        ("XGBoost (Engineered)", make_pipeline(XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0), use_engineered=True)),
        ("LightGBM (Engineered)", make_pipeline(LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1), use_engineered=True)),
    ]

    baseline_rows = []
    for name, pipe in candidates:
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        pipe.fit(X_train, y_train)
        pred_test = pipe.predict(X_test)
        test_m = eval_metrics(y_test, pred_test, n_features=X_train.shape[1])
        baseline_rows.append(
            {
                "model": name,
                "stage": "Baseline",
                "cv_r2_mean": round(float(cv_res["test_r2"].mean()), 4),
                "cv_r2_std": round(float(cv_res["test_r2"].std()), 4),
                "cv_rmse_mean": round(float(-cv_res["test_rmse"].mean()), 2),
                "cv_mae_mean": round(float(-cv_res["test_mae"].mean()), 2),
                "test_r2": test_m["r2"],
                "test_adj_r2": test_m["adj_r2"],
                "test_rmse": test_m["rmse"],
                "test_mae": test_m["mae"],
                "test_mape_pct": test_m["mape_pct"],
            }
        )

    # 2. Hyperparameter Tuning on top model families
    tuning_configs = [
        (
            "Ridge (Tuned, Engineered)",
            make_pipeline(Ridge(), use_engineered=True),
            {"model__alpha": [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]},
            "grid",
        ),
        (
            "Lasso (Tuned, Engineered)",
            make_pipeline(Lasso(max_iter=10000), use_engineered=True),
            {"model__alpha": [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]},
            "grid",
        ),
        (
            "Polynomial deg=2 + Ridge (Tuned, Engineered)",
            make_pipeline(Ridge(), use_engineered=True, poly_degree=2),
            {"model__alpha": [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]},
            "grid",
        ),
        (
            "Polynomial deg=2 + Ridge (Tuned)",
            make_pipeline(Ridge(), use_engineered=False, poly_degree=2),
            {"model__alpha": [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]},
            "grid",
        ),
        (
            "Random Forest (Tuned, Raw)",
            make_pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1), use_engineered=False),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [4, 5, 6, 8, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [2, 4, 6, 8],
                "model__max_features": [1.0, "sqrt"],
            },
            "random",
        ),
        (
            "Gradient Boosting (Tuned, Raw)",
            make_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE), use_engineered=False),
            {
                "model__n_estimators": [100, 150, 200, 300],
                "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
                "model__max_depth": [2, 3, 4],
                "model__min_samples_leaf": [3, 5, 10, 15],
                "model__subsample": [0.8, 0.9, 1.0],
            },
            "random",
        ),
        (
            "Gradient Boosting (Tuned, Engineered)",
            make_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE), use_engineered=True),
            {
                "model__n_estimators": [100, 150, 200, 300],
                "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
                "model__max_depth": [2, 3, 4],
                "model__min_samples_leaf": [3, 5, 10, 15],
                "model__subsample": [0.8, 0.9, 1.0],
            },
            "random",
        ),
        (
            "XGBoost (Tuned, Raw)",
            make_pipeline(XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0), use_engineered=False),
            {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
                "model__max_depth": [2, 3, 4, 5],
                "model__min_child_weight": [1, 3, 5, 8],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
                "model__reg_alpha": [0.0, 0.1, 1.0],
                "model__reg_lambda": [1.0, 5.0, 10.0],
            },
            "random",
        ),
        (
            "XGBoost (Tuned, Engineered)",
            make_pipeline(XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0), use_engineered=True),
            {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
                "model__max_depth": [2, 3, 4, 5],
                "model__min_child_weight": [1, 3, 5, 8],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
                "model__reg_alpha": [0.0, 0.1, 1.0],
                "model__reg_lambda": [1.0, 5.0, 10.0],
            },
            "random",
        ),
        (
            "LightGBM (Tuned, Raw)",
            make_pipeline(LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1), use_engineered=False),
            {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
                "model__num_leaves": [7, 15, 25, 31],
                "model__max_depth": [3, 4, 5, -1],
                "model__min_child_samples": [10, 15, 20, 30],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__reg_lambda": [0.0, 1.0, 5.0],
            },
            "random",
        ),
        (
            "LightGBM (Tuned, Engineered)",
            make_pipeline(LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1), use_engineered=True),
            {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
                "model__num_leaves": [7, 15, 25, 31],
                "model__max_depth": [3, 4, 5, -1],
                "model__min_child_samples": [10, 15, 20, 30],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__reg_lambda": [0.0, 1.0, 5.0],
            },
            "random",
        ),
    ]

    tuned_rows = []
    best_estimators = {}
    best_params_map = {}

    for name, pipe, param_grid, mode in tuning_configs:
        if mode == "grid":
            search = GridSearchCV(
                pipe,
                param_grid=param_grid,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                pipe,
                param_distributions=param_grid,
                n_iter=40,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
                random_state=RANDOM_STATE,
                refit=True,
            )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        cv_res = cross_validate(best_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        pred_test = best_pipe.predict(X_test)
        test_m = eval_metrics(y_test, pred_test, n_features=X_train.shape[1])

        tuned_rows.append(
            {
                "model": name,
                "stage": "Tuned",
                "cv_r2_mean": round(float(cv_res["test_r2"].mean()), 4),
                "cv_r2_std": round(float(cv_res["test_r2"].std()), 4),
                "cv_rmse_mean": round(float(-cv_res["test_rmse"].mean()), 2),
                "cv_mae_mean": round(float(-cv_res["test_mae"].mean()), 2),
                "test_r2": test_m["r2"],
                "test_adj_r2": test_m["adj_r2"],
                "test_rmse": test_m["rmse"],
                "test_mae": test_m["mae"],
                "test_mape_pct": test_m["mape_pct"],
            }
        )
        best_estimators[name] = best_pipe
        best_params_map[name] = search.best_params_

    # 3. Stacking Ensemble combining top tuned diverse families
    stack_est = StackingRegressor(
        estimators=[
            ("ridge_eng", best_estimators["Ridge (Tuned, Engineered)"]),
            ("gbr_raw", best_estimators["Gradient Boosting (Tuned, Raw)"]),
            ("xgb_eng", best_estimators["XGBoost (Tuned, Engineered)"]),
            ("rf_raw", best_estimators["Random Forest (Tuned, Raw)"]),
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 20)),
        cv=5,
        n_jobs=-1,
    )
    cv_res_stack = cross_validate(stack_est, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    stack_est.fit(X_train, y_train)
    pred_stack = stack_est.predict(X_test)
    stack_m = eval_metrics(y_test, pred_stack, n_features=X_train.shape[1])
    stack_name = "Stacking Ensemble (Ridge+GBR+XGB+RF)"
    tuned_rows.append(
        {
            "model": stack_name,
            "stage": "Tuned",
            "cv_r2_mean": round(float(cv_res_stack["test_r2"].mean()), 4),
            "cv_r2_std": round(float(cv_res_stack["test_r2"].std()), 4),
            "cv_rmse_mean": round(float(-cv_res_stack["test_rmse"].mean()), 2),
            "cv_mae_mean": round(float(-cv_res_stack["test_mae"].mean()), 2),
            "test_r2": stack_m["r2"],
            "test_adj_r2": stack_m["adj_r2"],
            "test_rmse": stack_m["rmse"],
            "test_mae": stack_m["mae"],
            "test_mape_pct": stack_m["mape_pct"],
        }
    )
    best_estimators[stack_name] = stack_est
    best_params_map[stack_name] = {"final_estimator": f"RidgeCV(alpha={float(stack_est.final_estimator_.alpha_):.4f})"}

    all_df = pd.DataFrame(baseline_rows + tuned_rows).sort_values(
        by=["cv_rmse_mean", "test_rmse"], ascending=[True, True]
    )
    all_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    # Select best model strictly by lowest 5-fold CV RMSE (to avoid test-set selection bias)
    tuned_df = pd.DataFrame(tuned_rows).sort_values(by="cv_rmse_mean", ascending=True)
    winner_name = tuned_df.iloc[0]["model"]
    winner_pipe = best_estimators[winner_name]
    joblib.dump(winner_pipe, OUT_DIR / "best_medibuddy_model.joblib")

    y_pred_test = winner_pipe.predict(X_test)
    residuals = y_test - y_pred_test

    # Permutation importance on raw input features (works uniformly for raw or engineered pipelines)
    perm = permutation_importance(
        winner_pipe, X_test, y_test, n_repeats=30, random_state=RANDOM_STATE, scoring="r2", n_jobs=-1
    )
    perm_df = pd.DataFrame(
        {
            "feature": raw_cols,
            "importance_mean": perm.importances_mean.round(4),
            "importance_std": perm.importances_std.round(4),
        }
    ).sort_values(by="importance_mean", ascending=False)

    # Plots
    # 1. Model Comparison (CV R2 and Test RMSE for top/key models)
    plot_models = all_df.drop_duplicates(subset=["model"]).sort_values("cv_r2_mean", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    colors = ["#1f77b4" if s == "Baseline" else "#2ca02c" for s in plot_models["stage"]]
    axes[0].barh(plot_models["model"], plot_models["cv_r2_mean"], color=colors)
    axes[0].set_xlabel("5-Fold CV R² Score")
    axes[0].set_title("Model Comparison: Cross-Validated R² (Higher is Better)")
    axes[0].set_xlim(0.65, 0.92)
    for idx, val in enumerate(plot_models["cv_r2_mean"]):
        axes[0].text(val + 0.003, idx, f"{val:.4f}", va="center", fontsize=8)

    axes[1].barh(plot_models["model"], plot_models["test_rmse"], color=colors)
    axes[1].set_xlabel("Test Set RMSE (INR)")
    axes[1].set_title("Model Comparison: Held-Out Test RMSE (Lower is Better)")
    axes[1].set_yticks([])
    for idx, val in enumerate(plot_models["test_rmse"]):
        axes[1].text(val + 80, idx, f"INR {val:,.0f}", va="center", fontsize=8)
    fig.savefig(FIG_DIR / "ml_model_comparison.png")
    plt.close(fig)

    # 2. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    scatter_df = X_test.copy()
    scatter_df["actual"] = y_test
    scatter_df["predicted"] = y_pred_test
    sns.scatterplot(data=scatter_df, x="actual", y="predicted", hue="smoker", alpha=0.8, ax=ax)
    lims = [0, max(y_test.max(), y_pred_test.max()) * 1.05]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"Actual vs Predicted Charges — {winner_name}")
    ax.set_xlabel("Actual Charges (INR)")
    ax.set_ylabel("Predicted Charges (INR)")
    ax.legend()
    fig.savefig(FIG_DIR / "ml_actual_vs_predicted.png")
    plt.close(fig)

    # 3. Residual diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(x=y_pred_test, y=residuals, hue=X_test["smoker"], alpha=0.8, ax=axes[0])
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes[0].set_title(f"Residuals vs Predicted — {winner_name}")
    axes[0].set_xlabel("Predicted Charges (INR)")
    axes[0].set_ylabel("Residual (Actual - Predicted, INR)")
    sns.histplot(residuals, bins=30, kde=True, color="#4c72b0", ax=axes[1])
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_title("Distribution of Test Residuals")
    axes[1].set_xlabel("Residual (INR)")
    fig.savefig(FIG_DIR / "ml_residuals_diagnostics.png")
    plt.close(fig)

    # 4. Feature importance
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=perm_df, x="importance_mean", y="feature", hue="feature", legend=False, ax=ax)
    ax.set_title(f"Permutation Feature Importance (Test R² Drop) — {winner_name}")
    ax.set_xlabel("Mean Decrease in R²")
    ax.set_ylabel("Input Feature")
    fig.savefig(FIG_DIR / "ml_feature_importance.png")
    plt.close(fig)

    summary = {
        "total_raw_rows": int(len(df)),
        "duplicate_feature_rows_removed": int(dup_mask.sum()),
        "duplicate_policy_ids_involved": dup_rows["policy_no"].tolist(),
        "modeling_rows": int(len(df_clean)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "winner_model": winner_name,
        "winner_best_params": best_params_map[winner_name],
        "winner_cv_metrics": tuned_df.iloc[0].to_dict(),
        "winner_test_metrics": eval_metrics(y_test, y_pred_test, n_features=X_train.shape[1]),
        "all_tuned_best_params": best_params_map,
        "permutation_importance": perm_df.to_dict("records"),
        "all_models": all_df.to_dict("records"),
    }

    with open(OUT_DIR / "ml_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Winner: {winner_name}")
    print("Test Metrics:", summary["winner_test_metrics"])
    print("\nTop 8 models by CV RMSE:")
    print(all_df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()

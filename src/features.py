from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd


class InsuranceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-grounded interaction features without target leakage."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        smoker_num = (df["smoker"] == "yes").astype(float)
        obese_num = (df["bmi"] >= 30.0).astype(float)
        df["obese"] = obese_num
        df["smoker_x_bmi"] = smoker_num * df["bmi"]
        df["smoker_x_obese"] = smoker_num * obese_num
        df["smoker_x_age"] = smoker_num * df["age"]
        df["age_sq"] = df["age"] ** 2
        return df

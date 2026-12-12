"""CLI & importable inference helper for the MediBuddy insurance charge predictor."""

import argparse
from pathlib import Path
import sys

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import features  # noqa: F401  # Needed for joblib unpickling of InsuranceFeatureEngineer

MODEL_PATH = ROOT / "outputs" / "best_medibuddy_model.joblib"


def predict_charges(
    age: int,
    sex: str,
    bmi: float,
    children: int,
    smoker: str,
    region: str,
    model_path: Path = MODEL_PATH,
) -> float:
    model = joblib.load(model_path)
    row = pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex.lower().strip(),
                "bmi": float(bmi),
                "children": int(children),
                "smoker": smoker.lower().strip(),
                "region": region.lower().strip(),
            }
        ]
    )
    return float(model.predict(row)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict MediBuddy insurance charges (INR)")
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--sex", choices=["male", "female"], required=True)
    parser.add_argument("--bmi", type=float, required=True)
    parser.add_argument("--children", type=int, required=True)
    parser.add_argument("--smoker", choices=["yes", "no"], required=True)
    parser.add_argument("--region", choices=["northeast", "northwest", "southeast", "southwest"], required=True)
    args = parser.parse_args()

    pred = predict_charges(
        age=args.age,
        sex=args.sex,
        bmi=args.bmi,
        children=args.children,
        smoker=args.smoker,
        region=args.region,
    )
    print(f"Predicted Policy Charges: INR {pred:,.2f}")


if __name__ == "__main__":
    main()

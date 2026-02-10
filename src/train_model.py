"""Train a CO₂ absorption prediction model on amine data.

This script reads a CSV file containing amine structures and their
experimentally measured CO₂ absorption rates (log10 transformed).  It
computes RDKit‑based features using :mod:`co2_dashboard.src.featurize`,
trains a RandomForest regressor, and writes the resulting model and
feature schema to the ``models`` directory.  It also calculates a 75th
percentile threshold on the training targets to support a simple
``Good``/``Bad`` classification in the dashboard.

Usage
-----

Run the script from the project root like this::

    python -m co2_dashboard.src.train_model --data path/to/IA22+OPERA.csv --output co2_dashboard/models

The ``--data`` argument should point to a CSV file with at least two
columns:

* ``std_smiles`` – canonical SMILES for each amine.
* ``CompRate_ylog`` – log10 of the experimental absorption rate.

Any rows with missing SMILES or target values will be skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.ensemble import RandomForestRegressor

# Support running as a script: python src/train_model.py ...
if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from src.featurize import featurize_smiles
else:
    from .featurize import featurize_smiles

# Silence RDKit warnings during batch featurization
RDLogger.DisableLog("rdApp.warning")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CO₂ absorption model")
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument(
        "--data",
        type=str,
        help="CSV file with columns std_smiles and CompRate_ylog",
    )
    data_group.add_argument(
        "--csv",
        type=str,
        help="Alias for --data",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models",
        help="Directory to write pretrained_model.joblib and feature_schema.json",
    )
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=500,
        help="Number of trees in the random forest",
    )
    args = parser.parse_args()

    data_arg = args.data or args.csv
    data_path = Path(data_arg)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    df = pd.read_csv(data_path)
    if "std_smiles" not in df.columns or "CompRate_ylog" not in df.columns:
        raise ValueError("CSV must contain std_smiles and CompRate_ylog columns")

    # Filter rows with valid smiles and target
    valid_rows = []
    targets = []
    for _, row in df.iterrows():
        smiles = str(row["std_smiles"]).strip()
        target = row["CompRate_ylog"]
        if not smiles or pd.isna(target):
            continue
        try:
            feats = featurize_smiles(smiles)
        except Exception:
            continue  # skip invalid smiles
        valid_rows.append(feats)
        targets.append(float(target))

    if not valid_rows:
        raise RuntimeError("No valid rows found in dataset")

    X = pd.DataFrame(valid_rows)
    y = pd.Series(targets, name="CompRate_ylog")

    # Train random forest
    model = RandomForestRegressor(
        n_estimators=args.n_estimators,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X.values, y.values)

    # Compute 75th percentile threshold on training predictions
    pred_train = model.predict(X.values)
    threshold = float(np.quantile(pred_train, 0.75))

    # Save model and schema
    import joblib  # deferred import to avoid cost if module unused
    model_path = output_dir / "pretrained_model.joblib"
    joblib.dump(model, model_path)

    schema_path = output_dir / "feature_schema.json"
    with schema_path.open("w") as f:
        json.dump({"features": list(X.columns)}, f, indent=2)

    threshold_path = output_dir / "good_threshold.json"
    with threshold_path.open("w") as f:
        json.dump({"threshold": threshold}, f, indent=2)

    print(f"Wrote model to {model_path}")
    print(f"Wrote feature schema to {schema_path}")
    print(f"Wrote Good/Bad threshold to {threshold_path}")


if __name__ == "__main__":
    main()

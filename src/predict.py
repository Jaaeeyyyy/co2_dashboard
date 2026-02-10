"""Model loading and prediction utilities for the CO₂ absorption dashboard.

This module defines a :class:`Predictor` class that encapsulates
loading the pretrained random‑forest regressor, applying the same
feature schema used during training, and computing predictions and
binary labels (``Good`` vs. ``Bad``) based on a precomputed
threshold.  It uses the feature generator from :mod:`co2_dashboard.src.featurize`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

import joblib
import numpy as np
import pandas as pd

from .featurize import featurize_smiles


class Predictor:
    """Load a pretrained model and feature schema for inference.

    Parameters
    ----------
    model_path : str or Path
        Path to a joblib‑serialised scikit‑learn regressor (e.g.
        ``pretrained_model.joblib``).
    schema_path : str or Path
        Path to a JSON file containing a list of feature names in
        training order (``{"features": [...]} ``).
    threshold_path : str or Path
        Path to a JSON file containing the threshold used to classify
        compounds as Good or Bad (``{"threshold": value}``).
    """

    def __init__(self, model_path: str | Path, schema_path: str | Path, threshold_path: str | Path) -> None:
        model_path = Path(model_path)
        schema_path = Path(schema_path)
        threshold_path = Path(threshold_path)

        self.model = joblib.load(model_path)

        with schema_path.open("r") as f:
            schema_data = json.load(f)
        features: List[str] = schema_data["features"] if isinstance(schema_data, dict) else schema_data
        self.features = list(features)

        with threshold_path.open("r") as f:
            self.threshold = float(json.load(f)["threshold"])
        # Backwards-compatible alias used in some docs/debug snippets
        self.good_threshold = self.threshold

    def _featurize(self, smiles: Iterable[str]) -> pd.DataFrame:
        """Vectorise a list of SMILES into a DataFrame with the learned schema.

        Invalid SMILES are filtered out silently and will not appear in the
        returned frame.  Callers should align the resulting predictions with
        the input list if they need to report failures.
        """
        rows = []
        for smi in smiles:
            try:
                row = featurize_smiles(smi)
            except Exception:
                row = None
            rows.append(row)
        # Filter out failures
        valid_indices = [i for i, r in enumerate(rows) if r is not None]
        valid_rows = [rows[i] for i in valid_indices]
        if not valid_rows:
            return pd.DataFrame(columns=self.features)
        X = pd.DataFrame(valid_rows)
        # Ensure all expected columns are present; fill missing with 0
        for col in self.features:
            if col not in X.columns:
                X[col] = 0.0
        X = X[self.features]  # reorder
        return X

    def predict(self, smiles: str | Iterable[str]) -> np.ndarray:
        """Predict the log CO₂ absorption rate for one or many SMILES.

        Parameters
        ----------
        smiles : str or Iterable[str]
            A single SMILES string or a sequence of SMILES strings.

        Returns
        -------
        np.ndarray
            An array of predicted log10 absorption rates, one per valid
            input.  If a SMILES is invalid, its corresponding entry will
            be NaN.
        """
        single_input = False
        if isinstance(smiles, str):
            single_input = True
            smi_list = [smiles]
        else:
            smi_list = list(smiles)
        # Featurize
        X = self._featurize(smi_list)
        # If no valid rows
        if X.empty:
            return np.full(len(smi_list), np.nan)
        # Predict
        y_pred = self.model.predict(X.values)
        # Build full output with NaNs for invalid rows
        preds = np.full(len(smi_list), np.nan)
        valid_indices = X.index.tolist()
        for i, j in enumerate(valid_indices):
            preds[j] = y_pred[i]
        return preds if not single_input else preds[0]

    def classify(self, predicted_rate: float | np.ndarray) -> str | List[str]:
        """Classify a predicted rate as Good or Bad based on threshold.

        Parameters
        ----------
        predicted_rate : float or np.ndarray
            The predicted log10 absorption rate(s).

        Returns
        -------
        str or List[str]
            ``"Good"`` if the value(s) meet or exceed the threshold,
            otherwise ``"Bad"``.  Invalid (NaN) predictions return
            ``"Invalid"``.
        """
        def label_one(val: float) -> str:
            if np.isnan(val):
                return "Invalid"
            return "Good" if val >= self.threshold else "Bad"
        if isinstance(predicted_rate, np.ndarray):
            return [label_one(v) for v in predicted_rate]
        else:
            return label_one(float(predicted_rate))

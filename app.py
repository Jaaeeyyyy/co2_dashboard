"""Streamlit dashboard for CO₂ absorption prediction of tertiary amines.

This application allows a user to input a SMILES string representing a
tertiary amine and receive a prediction of its log10 CO₂ absorption
rate, along with a simple Good/Bad classification relative to the
training set.  It performs a basic structural validation to ensure
that the molecule is indeed a tertiary amine, computes RDKit
descriptors on the fly, and invokes a pretrained random‑forest
regressor loaded from the ``models`` directory.

To train the model, run ``python -m src.train_model --data <csv>``
before launching this dashboard.  The resulting files must reside
under ``models/`` with names ``pretrained_model.joblib``,
``feature_schema.json`` and ``good_threshold.json``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors  # Draw is optional (may require X11 libs)

# Support running via "streamlit run app.py"
if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from src.predict import Predictor
    from src.validate import is_tertiary_amine
    from src.similarity import top_n_similar
else:
    from .src.predict import Predictor
    from .src.validate import is_tertiary_amine
    from .src.similarity import top_n_similar


@st.cache_resource
def _resolve_model_dir() -> Path | None:
    """Pick the most recent model directory if multiple exist."""
    env_dir = os.getenv("CO2_MODEL_DIR")
    if env_dir:
        path = Path(env_dir).expanduser()
        return path

    root = Path(__file__).parent
    candidates = [
        root / "models",
        root / "co2_dashboard" / "models",
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        return None
    if len(existing) == 1:
        return existing[0]

    def newest_timestamp(path: Path) -> float:
        threshold_file = path / "good_threshold.json"
        model_file = path / "pretrained_model.joblib"
        ts = 0.0
        if threshold_file.exists():
            ts = max(ts, threshold_file.stat().st_mtime)
        if model_file.exists():
            ts = max(ts, model_file.stat().st_mtime)
        return ts

    return max(existing, key=newest_timestamp)


def load_predictor() -> Predictor | None:
    """Load the pretrained model and return a Predictor instance.

    Returns ``None`` if any of the required files are missing.
    """
    model_dir = _resolve_model_dir()
    if model_dir is None:
        return None
    model_path = model_dir / "pretrained_model.joblib"
    schema_path = model_dir / "feature_schema.json"
    thresh_path = model_dir / "good_threshold.json"
    if not (model_path.exists() and schema_path.exists() and thresh_path.exists()):
        return None
    try:
        pred = Predictor(model_path, schema_path, thresh_path)
        return pred
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None


@st.cache_resource
def load_reference_smiles() -> pd.DataFrame:
    """Load the reference amines used to compute percentile threshold.

    The dashboard uses this list to report the most similar compounds
    to a user input.  If the file is missing, returns an empty
    DataFrame.
    """
    data_path = Path(__file__).parent / "data" / "base_24_amines.csv"
    if not data_path.exists():
        return pd.DataFrame(columns=["name", "smiles"])
    df = pd.read_csv(data_path)
    cols = [c.lower() for c in df.columns]
    # normalise column names
    name_col = None
    smiles_col = None
    for i, c in enumerate(cols):
        if c in {"name", "compound", "compound_name"}:
            name_col = df.columns[i]
        if c in {"smiles", "std_smiles"}:
            smiles_col = df.columns[i]
    if smiles_col is None:
        return pd.DataFrame(columns=["name", "smiles"])
    if name_col is None:
        name_col = smiles_col
    ref_df = df[[name_col, smiles_col]].copy()
    ref_df.columns = ["name", "smiles"]
    return ref_df


def compute_base_prediction_stats(
    predictor: Predictor, data_path: Path, n_rows: int = 200
) -> dict | None:
    """Compute basic prediction stats for a sample of the training dataset."""
    if not data_path.exists():
        return None
    try:
        df = pd.read_csv(data_path)
    except Exception:
        return None
    if "std_smiles" not in df.columns:
        return None
    smiles = df["std_smiles"].dropna().astype(str).head(n_rows).tolist()
    if not smiles:
        return None
    try:
        preds = predictor.predict(smiles)
    except Exception:
        return None
    preds = np.asarray(preds, dtype=float)
    preds = preds[~np.isnan(preds)]
    if preds.size == 0:
        return None
    return {
        "count": int(preds.size),
        "min": float(preds.min()),
        "max": float(preds.max()),
        "q75": float(np.quantile(preds, 0.75)),
    }


def main() -> None:
    st.set_page_config(page_title="CO₂ Absorption Predictor", layout="wide")
    st.title("CO₂ Absorption Predictor for Tertiary Amines")
    st.write(
        "Enter a tertiary amine in SMILES format to estimate its log10 "
        "CO₂ absorption rate.  The model was trained on a set of known amines "
        "and uses RDKit descriptors to make fast, approximate predictions."
    )
    apply_polarity_bonus = st.checkbox(
        "Apply polarity bonus (recommended for underpowered models)",
        value=True,
        help="Adds a small boost per H-bond donor (e.g., OH groups) before Good/Bad classification.",
    )

    predictor = load_predictor()
    if predictor is None:
        st.warning(
            "Model files are missing. Please train a model using ``python -m src.train_model`` "
            "and ensure ``pretrained_model.joblib``, ``feature_schema.json`` and "
            "``good_threshold.json`` are present in ``models/`` (or set ``CO2_MODEL_DIR``)."
        )
        return

    # Input widgets
    with st.form("input_form"):
        name = st.text_input("Compound name (optional)")
        smiles = st.text_input("SMILES", help="Enter a valid SMILES representation of a tertiary amine.")
        submitted = st.form_submit_button("Predict")

    if submitted:
        # Basic validation
        if not smiles:
            st.error("Please enter a SMILES string.")
            return
        if not is_tertiary_amine(smiles):
            st.error(
                "The provided structure does not appear to contain a tertiary amine (nitrogen bonded to three carbons)."
            )
            return
        # Predict
        try:
            pred_value = predictor.predict(smiles)
        except Exception as e:
            st.error(f"Failed to compute prediction: {e}")
            return
        if isinstance(pred_value, float):
            pred_log_rate = pred_value
        else:
            pred_log_rate = float(pred_value)
        hbd = 0
        bonus = 0.0
        adjusted_pred = pred_log_rate
        if apply_polarity_bonus:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                hbd = int(Descriptors.NumHDonors(mol))
                bonus = min(hbd, 3) * 0.08
                adjusted_pred = pred_log_rate + bonus

        classification = predictor.classify(adjusted_pred)
        st.session_state["last_prediction"] = pred_log_rate
        st.session_state["last_adjusted_prediction"] = adjusted_pred
        st.subheader("Prediction")
        col1, col2 = st.columns(2)
        col1.metric("Model prediction (log10)", f"{pred_log_rate:.3f}")
        col2.metric("Adjusted prediction (log10)", f"{adjusted_pred:.3f}")
        if classification == "Good":
            st.success("Good candidate for CO₂ absorption")
        elif classification == "Bad":
            st.warning("Likely poor CO₂ absorber")
        else:
            st.error("Invalid prediction")

        # Show molecule depiction (optional; may fail on minimal Linux images)
        try:
            from rdkit.Chem import Draw
        except Exception:
            Draw = None
        if Draw is not None:
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    img = Draw.MolToImage(mol, size=(300, 300))
                    st.image(img, caption="Input structure")
            except Exception:
                pass

        # Similarity search
        ref_df = load_reference_smiles()
        if not ref_df.empty:
            sims = top_n_similar(smiles, ref_df["smiles"], n=5)
            st.subheader("Most similar training compounds")
            for smi, sim in sims:
                # find name if available
                name_match = ref_df.loc[ref_df["smiles"] == smi, "name"].iloc[0]
                st.write(f"{name_match} (SMILES: {smi}) – similarity {sim:.2f}")

    with st.expander("Debug"):
        model_dir = _resolve_model_dir()
        st.write("Model dir:", str(model_dir) if model_dir else "(not found)")
        st.write("Good threshold:", predictor.threshold)
        last_pred = st.session_state.get("last_prediction")
        last_adj = st.session_state.get("last_adjusted_prediction")
        if last_pred is None:
            st.write("Prediction: (submit a SMILES to populate)")
        else:
            st.write("Prediction:", float(last_pred))
        if last_adj is not None:
            st.write("Adjusted prediction:", float(last_adj))
        if apply_polarity_bonus:
            st.write("Rule: Good if adjusted prediction >= threshold (higher is better).")
        else:
            st.write("Rule: Good if predicted value >= threshold (higher is better).")
        st.write("Scale hint: if trained on CompRate_ylog, values are log10.")
        if apply_polarity_bonus and last_pred is not None:
            st.write("Polarity bonus: enabled (0.08 per H-bond donor, capped at 3).")

        data_path = Path(__file__).parent / "data" / "IA22+OPERA.csv"
        if st.button("Run diagnostics"):
            stats = compute_base_prediction_stats(predictor, data_path, n_rows=50)
            st.session_state["base_pred_stats"] = stats
        stats = st.session_state.get("base_pred_stats")
        if stats is None and "base_pred_stats" in st.session_state:
            st.write("Base preds: unavailable (missing file or no valid rows).")
        elif stats:
            st.write("Base preds min/max:", f"{stats['min']:.3f} / {stats['max']:.3f}")
            st.write("Base preds 75%:", f"{stats['q75']:.3f}")

    # Footer / debug
    with st.expander("Model details"):
        st.write("Number of input features:", len(predictor.features))
        st.write("Good/Bad threshold (log10 rate):", predictor.threshold)

if __name__ == "__main__":
    main()

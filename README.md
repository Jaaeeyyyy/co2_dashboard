# CO2 Absorption Prediction Dashboard

A Streamlit dashboard that predicts the log10 CO2 absorption rate of tertiary amines from SMILES strings. It validates the input structure, computes RDKit descriptors and fingerprints, and uses a pretrained random-forest model to estimate absorption. The app also classifies each compound as a Good or Bad absorber relative to the training distribution.

**What this project tells you**

A compound is labeled **Good** when its predicted log10 absorption rate meets or exceeds a threshold learned from the training set. Otherwise it is labeled **Bad**. The dashboard optionally adds a small polarity bonus before this comparison to reward additional H-bond donors.

**How Good/Bad is decided**

1. The input SMILES is checked to ensure it contains a tertiary amine nitrogen (N bonded to three carbons).
2. RDKit features are computed on the fly.
3. A pretrained RandomForest regressor predicts the log10 absorption rate.
4. If the polarity bonus is enabled, the prediction is increased by `0.08 * HBD`, capped at 3 H-bond donors.
5. The final value is compared to the threshold saved in `models/good_threshold.json`.
6. If `prediction >= threshold`, the compound is labeled **Good**; otherwise **Bad**.

**Model and technique**

- Model: scikit-learn `RandomForestRegressor` with `n_estimators=500`.
- Features: RDKit scalar descriptors plus a 2048-bit Morgan fingerprint (radius 2).
- Similarity context: Tanimoto similarity on Morgan fingerprints to find the closest training compounds.

**Data used**

- Training file: `data/IA22+OPERA.csv`.
- Required columns are `std_smiles` (canonical SMILES) and `CompRate_ylog` (log10 CO2 absorption rate).
- The training script ignores rows with missing SMILES or targets and skips invalid SMILES.

**Train a model**

```bash
python -m src.train_model --data data/IA22+OPERA.csv --output models
```

This writes three files required by the dashboard:

- `models/pretrained_model.joblib`
- `models/feature_schema.json`
- `models/good_threshold.json`

You can also store these files in `co2_dashboard/models` or set `CO2_MODEL_DIR` to point to a different location.

**Run the dashboard**

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Optional similarity list**

If you add `data/base_24_amines.csv` with columns like `name` and `smiles`, the dashboard will show the top-5 most similar training compounds for additional context.

**Project structure**

- `app.py`: Streamlit UI and prediction workflow.
- `src/featurize.py`: RDKit descriptor and fingerprint generation.
- `src/train_model.py`: model training and threshold creation.
- `src/predict.py`: model loading and inference utilities.
- `src/validate.py`: tertiary amine validation.
- `src/similarity.py`: Tanimoto similarity search.
- `data/IA22+OPERA.csv`: training data.
- `models/`: trained model artifacts.

**Limitations**

- The model is a lightweight baseline and is only intended for tertiary amines.
- Predictions are approximate; use them for screening, not as definitive experimental values.

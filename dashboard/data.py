"""Artifact-backed analytics. Never fit, overwrite, or adjust a saved model."""
from pathlib import Path
import joblib
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/fraud_model.pkl"
X_TEST_PATH = ROOT / "data/processed/X_test.csv"
Y_TEST_PATH = ROOT / "data/processed/y_test.csv"
RAW_PATH = ROOT / "data/raw/creditcard.csv"
SCALER_PATH = ROOT / "models/scaler.pkl"

@st.cache_resource
def load_model(model_revision):
    try:
        return joblib.load(MODEL_PATH)
    except (EOFError, pickle.UnpicklingError, KeyError, AttributeError) as error:
        raise ValueError("The saved model artifact could not be read. Restore a compatible model file.") from error

@st.cache_data
def evaluate(model_revision, data_revision):
    model = load_model(model_revision)
    X = pd.read_csv(X_TEST_PATH)
    y = pd.read_csv(Y_TEST_PATH).squeeze(axis="columns")
    names = list(getattr(model, "feature_names_in_", X.columns))
    if len(names) != model.n_features_in_ or set(names) != set(X.columns):
        raise ValueError("Test features do not match the saved model.")
    if len(X) != len(y) or set(y) != {0, 1}:
        raise ValueError("Test rows must align with binary labels and include both classes.")
    X = X.loc[:, names]
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Test features must contain only finite numbers.")
    fraud_index = list(model.classes_).index(1)
    return X, y, model.predict(X), model.predict_proba(X)[:, fraud_index]

def artifact_revision(path):
    return path.stat().st_mtime_ns if path.is_file() else None

def load_context(data_revision):
    return _load_context(data_revision, artifact_revision(RAW_PATH), artifact_revision(SCALER_PATH))

@st.cache_data
def _load_context(data_revision, raw_revision, scaler_revision):
    """Reproduce the original deterministic split; attach context only on full parity."""
    if raw_revision is None or scaler_revision is None:
        return None, "Raw amount/time context unavailable; standardized features remain available."
    try:
        raw = pd.read_csv(RAW_PATH).drop_duplicates()
        _, test = train_test_split(raw, test_size=0.2, random_state=42, stratify=raw["Class"])
        scaler = joblib.load(SCALER_PATH)
        features = test.drop(columns=["Class", "Time", "Amount"]).copy()
        for original in ("Amount", "Time"):
            features[f"{original}_scaled"] = (test[original] - raw[original].mean()) / raw[original].std(ddof=0)
        features = features.loc[:, scaler.feature_names_in_]
        stored = pd.read_csv(X_TEST_PATH)
        labels = pd.read_csv(Y_TEST_PATH).squeeze(axis="columns")
        transformed = pd.DataFrame(scaler.transform(features), columns=features.columns)
        if (list(stored.columns) != list(transformed.columns) or stored.shape != transformed.shape
                or not np.allclose(stored, transformed, rtol=1e-7, atol=1e-8)
                or not np.array_equal(labels, test["Class"])):
            return None, "Raw data could not be reconciled to the saved test rows. Euro amounts and hourly trends are withheld."
        result = test[["Time", "Amount"]].reset_index(drop=True)
        result["Hour"] = result["Time"] / 3600
        return result, "Raw context verified against every saved test feature and label using the original split and scaler. Time is elapsed since the first source transaction, not a calendar timestamp."
    except (ValueError, OSError, KeyError, AttributeError, EOFError, pickle.UnpicklingError) as error:
        return None, f"Raw context unavailable ({type(error).__name__}); standardized features remain available."

def metrics(y, predicted, scores):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(total=len(y), fraud=int(np.sum(np.asarray(y) == 1)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), alerts=int(tp + fp),
                precision=precision_score(y, predicted, zero_division=0), recall=recall_score(y, predicted, zero_division=0),
                f1=f1_score(y, predicted, zero_division=0), auc=roc_auc_score(y, scores) if len(np.unique(y)) == 2 else None)

def parse_transaction(raw, columns):
    try:
        values = [float(value.strip()) for value in raw.split(",")]
    except ValueError as error:
        raise ValueError("Use comma-separated numbers with a dot for decimals.") from error
    if len(values) != len(columns):
        raise ValueError(f"{len(columns)} values required; received {len(values)}.")
    if not np.isfinite(values).all():
        raise ValueError("All values must be finite numbers; NaN and infinity are not accepted.")
    return pd.DataFrame([values], columns=columns)

def predict_transaction(model, transaction):
    return int(model.predict(transaction)[0]), float(model.predict_proba(transaction)[0, list(model.classes_).index(1)])

def transaction_frame(X, y, predicted, scores, context):
    result = pd.DataFrame({"Test row": np.arange(len(X)), "Actual": np.where(y == 1, "Fraud", "Legitimate"),
                           "Prediction": np.where(predicted == 1, "Flagged", "Legitimate"), "Fraud score": scores})
    if context is not None:
        result = pd.concat([result, context[["Hour", "Amount"]]], axis=1)
    return result

def hourly_summary(frame, bin_hours=2):
    work = frame.assign(Hour=np.floor(frame["Hour"] / bin_hours) * bin_hours, Fraud=frame["Actual"].eq("Fraud").astype(int))
    end = int(np.floor(frame["Hour"].max() / bin_hours) * bin_hours)
    result = work.groupby("Hour").agg(Transactions=("Actual", "size"), Fraud=("Fraud", "sum"))
    result = result.reindex(np.arange(0, end + bin_hours, bin_hours), fill_value=0).reset_index()
    result["Fraud rate"] = result["Fraud"].div(result["Transactions"].replace(0, np.nan))
    return result

def histogram(values, labels, bins=32):
    """Shared bins and class-normalized proportions, retaining all values."""
    edges = np.histogram_bin_edges(values, bins=bins)
    rows = []
    for label in ("Legitimate", "Fraud"):
        subset = np.asarray(values)[np.asarray(labels) == label]
        counts, _ = np.histogram(subset, bins=edges)
        for left, right, count in zip(edges[:-1], edges[1:], counts):
            rows.append({"From": left, "To": right, "Class": label, "Count": int(count), "Share": count / len(subset) if len(subset) else 0})
    return pd.DataFrame(rows)

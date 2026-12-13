"""Pemuatan artefak (di-cache) dan perhitungan turunan untuk dashboard."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils.preprocessing import age_group

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DATA = ROOT / "data"

REQUIRED = [
    DATA / "clean_data.csv",
    *[ART / name for name in (
        "model.joblib", "metadata.json", "cv_results.csv", "test_results.csv", "ranking.csv",
        "oof_grid.csv.gz", "oof_tuned.csv.gz", "test_proba.csv.gz", "bootstrap_ci.csv",
        "repeated_cv.csv", "permutation_importance.csv", "lr_odds.csv",
    )],
]

MODEL_NAMES = {
    "LR": "Logistic Regression", "DT": "Decision Tree", "RF": "Random Forest",
    "KNN": "K-Nearest Neighbors", "XGB": "XGBoost",
}
STRATEGY_ORDER = ["Baseline", "ClassWeight", "RandomOS", "SMOTE", "Borderline-SMOTE", "ADASYN"]
FEATURE_LABELS = {
    "age": "Usia", "gender": "Gender", "hypertension": "Hipertensi", "heart_disease": "Penyakit jantung",
    "ever_married": "Pernah menikah", "work_type": "Jenis pekerjaan", "Residence_type": "Tipe tempat tinggal",
    "avg_glucose_level": "Rata-rata glukosa", "bmi": "BMI", "smoking_status": "Status merokok",
}
CATEGORY_LABELS = {"hypertension": {0: "Tidak", 1: "Ya"}, "heart_disease": {0: "Tidak", 1: "Ya"}}

# Bin glukosa & BMI hanya untuk tampilan EDA (tidak dipakai model)
GLUCOSE_BINS = ([0, 100, 140, 200, np.inf], ["<100", "100 - <140", "140 - <200", "200+"])
BMI_BINS = ([0, 18.5, 25, 30, np.inf], ["<18.5", "18.5 - <25", "25 - <30", "30+"])
BMI_MISSING_LABEL = "Tidak tercatat"


def missing_artifacts():
    return [str(p.relative_to(ROOT)) for p in REQUIRED if not p.exists()]


def category_column(df, feature):
    """Ubah satu fitur menjadi kategori siap tampil (numerik dikelompokkan)."""
    if feature == "age":
        return age_group(df["age"]).astype(str)
    if feature == "avg_glucose_level":
        return pd.cut(df[feature], bins=GLUCOSE_BINS[0], labels=GLUCOSE_BINS[1], right=False).astype(str)
    if feature == "bmi":
        binned = pd.cut(df[feature], bins=BMI_BINS[0], labels=BMI_BINS[1], right=False)
        return binned.astype(object).where(df[feature].notna(), BMI_MISSING_LABEL).astype(str)
    if feature in CATEGORY_LABELS:
        return df[feature].map(CATEGORY_LABELS[feature])
    return df[feature].astype(str)


def prevalence_table(df, feature):
    """n, jumlah stroke, dan prevalensi per kategori."""
    from utils.preprocessing import AGE_LABELS
    table = (
        pd.DataFrame({"category": category_column(df, feature), "stroke": df["stroke"]})
        .groupby("category")["stroke"].agg(n="size", stroke="sum").reset_index()
    )
    table["prevalence"] = table["stroke"] / table["n"] * 100
    orders = {
        "age": AGE_LABELS, "avg_glucose_level": GLUCOSE_BINS[1],
        "bmi": BMI_BINS[1] + [BMI_MISSING_LABEL],
    }
    if feature in orders:
        rank = {label: i for i, label in enumerate(orders[feature])}
        return table.sort_values("category", key=lambda s: s.map(rank)).reset_index(drop=True)
    return table.sort_values("n", ascending=False).reset_index(drop=True)


def confusion_and_metrics(y_true, proba, threshold):
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    def safe(a, b):
        return a / b if b else 0.0

    precision, recall = safe(tp, tp + fp), safe(tp, tp + fn)
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Accuracy": safe(tp + tn, len(y)), "Precision": precision, "Recall": recall,
        "Specificity": safe(tn, tn + fp),
        "F1": safe(2 * precision * recall, precision + recall),
        "F2": safe(5 * precision * recall, 4 * precision + recall),
        "MCC": safe(tp * tn - fp * fn, denom),
    }


@st.cache_data(show_spinner="Memuat data...")
def load_tables():
    tables = {
        "data": pd.read_csv(DATA / "clean_data.csv"),
        "meta": json.loads((ART / "metadata.json").read_text(encoding="utf-8")),
    }
    for key in ("cv_results", "test_results", "ranking", "bootstrap_ci", "repeated_cv",
                "permutation_importance", "lr_odds"):
        tables[key] = pd.read_csv(ART / f"{key}.csv")
    for key in ("oof_grid", "oof_tuned", "test_proba"):
        tables[key] = pd.read_csv(ART / f"{key}.csv.gz")
    nemenyi = ART / "nemenyi.csv"
    tables["nemenyi"] = pd.read_csv(nemenyi, index_col=0) if nemenyi.exists() else None
    check = ART / "verification.json"
    tables["verification"] = json.loads(check.read_text(encoding="utf-8")) if check.exists() else {}
    return tables


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    return joblib.load(ART / "model.joblib")

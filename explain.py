"""Shapley value eksak (interventional SHAP) pada 10 fitur asli.

Semua 2^10 = 1.024 koalisi dievaluasi terhadap sampel latar dari data training,
sehingga: base value + jumlah kontribusi = skor model untuk observasi tersebut.
"""
from math import factorial

import numpy as np
import pandas as pd
import streamlit as st

from utils.preprocessing import FEATURES


def shapley_values(predict, row, background):
    """predict: DataFrame -> array skor. row: dict fitur. background: DataFrame."""
    m, b = len(FEATURES), len(background)
    masks = ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1).astype(bool)
    columns = {}
    for j, name in enumerate(FEATURES):
        base = background[name].to_numpy()
        tiled = np.tile(base, len(masks))
        chosen = np.repeat(masks[:, j], b)
        value = np.full(len(tiled), row[name], dtype=base.dtype if base.dtype == object else float)
        columns[name] = np.where(chosen, value, tiled)
    scores = np.asarray(predict(pd.DataFrame(columns))).reshape(len(masks), b).mean(axis=1)

    sizes = masks.sum(axis=1)
    weight = np.array([factorial(s) * factorial(m - s - 1) / factorial(m) if s < m else 0.0
                       for s in range(m + 1)])
    index = np.arange(len(masks))
    phi = {}
    for j, name in enumerate(FEATURES):
        without = index[~masks[:, j]]
        phi[name] = float(np.sum(weight[sizes[without]] * (scores[without | (1 << j)] - scores[without])))
    return float(scores[0]), phi


def background_sample(data, n=100):
    train = data[data["split"] == "train"]
    return train[FEATURES].sample(min(n, len(train)), random_state=42).reset_index(drop=True)


@st.cache_data(show_spinner="Menghitung kontribusi fitur...")
def explain(row_items, _pipeline, _data):
    row = dict(row_items)
    if row["bmi"] is None or pd.isna(row["bmi"]):
        row["bmi"] = float(_pipeline.named_steps["impute"].transform(pd.DataFrame([row]))["bmi"].iloc[0])
    return shapley_values(lambda X: _pipeline.predict_proba(X)[:, 1], row, background_sample(_data))

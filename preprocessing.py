"""Konstanta skema dan imputer BMI yang identik dengan notebook."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Urutan kolom sama dengan X = df.drop(columns=['id', 'stroke'])
FEATURES = [
    "gender", "age", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status",
]
NUMERIC = ["age", "avg_glucose_level", "bmi"]
CATEGORICAL = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
BINARY = ["hypertension", "heart_disease"]
TARGET = "stroke"

# Kelompok usia dari notebook (dipakai untuk imputasi BMI)
AGE_BINS = [0, 2, 5, 12, 18, 30, 45, 60, float("inf")]
AGE_LABELS = ["0 - <2", "2 - <5", "5 - <12", "12 - <18", "18 - <30", "30 - <45", "45 - <60", "60+"]


def age_group(age):
    return pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=False, include_lowest=True)


class GroupMedianBMIImputer(BaseEstimator, TransformerMixin):
    """Isi BMI kosong dengan median (gender x kelompok usia) dari data training.

    Cadangan (median kelompok usia, lalu median global) hanya terpakai bila kombinasi
    gender x usia tidak ada di data training, misalnya pada input simulator.
    """

    def fit(self, X, y=None):
        data = X[["gender", "age", "bmi"]].copy()
        data["group"] = age_group(data["age"]).astype(str)
        self.pair_median_ = data.groupby(["gender", "group"])["bmi"].median().to_dict()
        self.group_median_ = data.groupby("group")["bmi"].median().to_dict()
        self.global_median_ = float(data["bmi"].median())
        return self

    def transform(self, X):
        X = X.copy()
        X["bmi"] = X["bmi"].astype(float)
        missing = X["bmi"].isna().to_numpy()
        if missing.any():
            groups = age_group(X.loc[missing, "age"]).astype(str)
            values = []
            for gender, group in zip(X.loc[missing, "gender"], groups):
                value = self.pair_median_.get((gender, group), np.nan)
                if pd.isna(value):
                    value = self.group_median_.get(group, self.global_median_)
                values.append(value)
            X.loc[missing, "bmi"] = values
        return X

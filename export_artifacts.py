"""Jalankan ulang pipeline notebook StrokeLens dan ekspor semua artefak dashboard.

Cara pakai (disarankan di Google Colab, environment yang sama dengan notebook):

    pip install scikit-posthocs
    python export_artifacts.py                      # dataset diunduh lewat kagglehub
    python export_artifacts.py --csv path/ke/healthcare-dataset-stroke-data.csv

Seed, split, pipeline, grid tuning, dan threshold mengikuti notebook apa adanya.
"""
import argparse
import json
import os
import platform
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from warnings import filterwarnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.metrics import specificity_score
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy import stats
from scipy.stats import bootstrap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, fbeta_score,
                             make_scorer, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, TunedThresholdClassifierCV,
                                     cross_val_predict, cross_val_score, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from utils.preprocessing import BINARY, CATEGORICAL, FEATURES, NUMERIC, GroupMedianBMIImputer

filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
DATA = ROOT / "data"
FINAL_MODEL = "RF"  # sama dengan `model_terbaik = "RF"` di notebook


def log(message):
    print(f"[export] {message}", flush=True)


def load_raw(csv_path):
    if csv_path is None:
        import kagglehub
        folder = kagglehub.dataset_download("fedesoriano/stroke-prediction-dataset")
        csv_path = os.path.join(folder, "healthcare-dataset-stroke-data.csv")
    return pd.read_csv(csv_path)


def make_experiment_parts(y_train):
    pre_scaled = ColumnTransformer([
        ("num", Pipeline(steps=[("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])
    pre_unscaled = ColumnTransformer([
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("bin", "passthrough", BINARY),
        ("num", "passthrough", NUMERIC),
    ], verbose_feature_names_out=False)

    spw = (y_train == 0).sum() / (y_train == 1).sum()
    models = {
        "LR": LogisticRegression(solver="liblinear", max_iter=3000, random_state=42),
        "DT": DecisionTreeClassifier(max_depth=5, random_state=42),
        "RF": RandomForestClassifier(n_estimators=200, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "XGB": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, eval_metric="logloss", random_state=42),
    }
    models_cw = {
        "LR": LogisticRegression(solver="liblinear", max_iter=3000, class_weight="balanced", random_state=42),
        "DT": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
        "RF": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42),
        "XGB": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, scale_pos_weight=spw,
                             eval_metric="logloss", random_state=42),
    }
    samplers = {
        "Baseline": "passthrough",
        "ClassWeight": "passthrough",
        "RandomOS": RandomOverSampler(random_state=42),
        "SMOTE": SMOTE(random_state=42),
        "Borderline-SMOTE": BorderlineSMOTE(random_state=42),
        "ADASYN": ADASYN(random_state=42),
    }
    return pre_scaled, pre_unscaled, models, models_cw, samplers


PARAM_GRID = {
    "LR": {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__penalty": ["l1", "l2"]},
    "DT": {"clf__max_depth": [3, 4, 5, 6, 8, 10], "clf__min_samples_leaf": [1, 5, 10, 20, 40]},
    "KNN": {"clf__n_neighbors": [5, 9, 15, 25, 41, 61], "clf__weights": ["uniform", "distance"]},
}
PARAM_RANDOM = {
    "RF": {
        "clf__n_estimators": [200, 300, 500],
        "clf__max_depth": [None, 4, 6, 8, 12],
        "clf__min_samples_leaf": [1, 3, 5, 10, 20],
        "clf__max_features": ["sqrt", "log2", 0.5],
    },
    "XGB": {
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "clf__max_depth": [2, 3, 4, 5, 6],
        "clf__n_estimators": [100, 200, 300, 500],
        "clf__subsample": [0.6, 0.8, 1.0],
        "clf__colsample_bytree": [0.6, 0.8, 1.0],
        "clf__min_child_weight": [1, 3, 5],
    },
}


def verify(cv_results, test_results, perm_df):
    """Cocokkan hasil hitung ulang dengan output yang tercetak di notebook."""
    ref_path = ROOT / "reference" / "notebook_reference.json"
    if not ref_path.exists():
        return {"available": False}
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    checked, issues = 0, []

    def compare(label, got, expected, tol):
        nonlocal checked
        checked += 1
        if abs(float(got) - float(expected)) > tol:
            issues.append({"item": label, "export": round(float(got), 4), "notebook": float(expected)})

    cv_index = cv_results.set_index(["Model", "Metode Resampling"])
    for row in ref["cv_results"]:
        key = (row["Model"], row["Metode Resampling"])
        for metric, value in row.items():
            if metric not in ("Model", "Metode Resampling"):
                compare(f"CV {key[0]}+{key[1]} {metric}", cv_index.loc[key, metric], value, 0.0015)
    test_index = test_results.set_index("Model")
    for row in ref["test_results"]:
        for metric, value in row.items():
            if metric not in ("Model", "Metode Resampling"):
                compare(f"TEST {row['Model']} {metric}", test_index.loc[row["Model"], metric], value, 0.0015)
    importance = perm_df.set_index("feature")["importance"]
    for feature, value in ref["permutation_importance"].items():
        compare(f"IMPORTANCE {feature}", importance[feature], value, 0.0015)

    return {"available": True, "checked": checked, "mismatches": issues}


def write_requirements():
    """Kunci versi library yang menentukan kompatibilitas file model."""
    lines = [
        "streamlit==1.68.0",
        "plotly>=5.24,<7",
        f"scikit-learn=={sklearn.__version__}",
        f"numpy=={np.__version__}",
        f"pandas=={pd.__version__}",
        f"joblib=={joblib.__version__}",
    ]
    (ROOT / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_zip():
    target = ROOT.parent / "strokelens_ready.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and ".git" not in path.parts:
                archive.write(path, Path("strokelens") / path.relative_to(ROOT))
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="Path CSV stroke (opsional)")
    args = parser.parse_args()
    ART.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)

    # ---------- Data & split (notebook) ----------
    df = load_raw(args.csv)
    log(f"Dataset: {df.shape[0]} baris, {df.shape[1]} kolom")
    X = df.drop(columns=["id", "stroke"])[FEATURES]
    y = df["stroke"]
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    imputer = GroupMedianBMIImputer().fit(X_train_raw)
    X_train, X_test = imputer.transform(X_train_raw), imputer.transform(X_test_raw)

    clean = df[FEATURES + ["stroke"]].copy()
    clean["bmi_missing"] = clean["bmi"].isna().astype(int)
    clean["split"] = np.where(clean.index.isin(X_train.index), "train", "test")
    clean.to_csv(DATA / "clean_data.csv", index=False)

    # ---------- Eksperimen 29 kombinasi ----------
    pre_scaled, pre_unscaled, models, models_cw, samplers = make_experiment_parts(y_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "pr_auc": "average_precision", "roc_auc": "roc_auc", "accuracy": "accuracy",
        "recall": "recall", "precision": "precision",
        "specificity": make_scorer(specificity_score), "f1": "f1",
        "f2": make_scorer(fbeta_score, beta=2), "mcc": make_scorer(matthews_corrcoef),
    }
    pipelines, rows = {}, []
    oof_grid = {"y_true": y_train.to_numpy()}
    for name in models:
        for strategy in samplers:
            if strategy == "ClassWeight":
                if name not in models_cw:
                    continue
                model = models_cw[name]
            else:
                model = models[name]
            prep = pre_scaled if name in ["LR", "KNN"] else pre_unscaled
            pipe = ImbPipeline([("prep", prep), ("sampler", samplers[strategy]), ("clf", model)])
            pipelines[(name, strategy)] = pipe
            scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            row = {"Model": name, "Metode Resampling": strategy}
            row.update({metric: scores["test_" + metric].mean() for metric in scoring})
            rows.append(row)
            oof_grid[f"{name}|{strategy}"] = cross_val_predict(
                pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
            log(f"{name} + {strategy}: PR-AUC={row['pr_auc']:.3f} Recall={row['recall']:.3f}")
    cv_results = pd.DataFrame(rows)
    cv_results.to_csv(ART / "cv_results.csv", index=False)
    pd.DataFrame(oof_grid).to_csv(ART / "oof_grid.csv.gz", index=False, float_format="%.8f")

    # ---------- Tuning, threshold, evaluasi ----------
    best_idx = cv_results.groupby("Model")["pr_auc"].idxmax()
    best_strategy = cv_results.loc[best_idx].set_index("Model")["Metode Resampling"].to_dict()

    tuned = {}
    for name in ["LR", "DT", "KNN"]:
        search = GridSearchCV(pipelines[(name, best_strategy[name])], PARAM_GRID[name],
                              scoring="average_precision", cv=cv, n_jobs=-1)
        tuned[name] = search.fit(X_train, y_train)
        log(f"Tuning {name}: {search.best_params_}")
    for name in ["RF", "XGB"]:
        search = RandomizedSearchCV(pipelines[(name, best_strategy[name])], PARAM_RANDOM[name],
                                    n_iter=25, scoring="average_precision", cv=cv, n_jobs=-1,
                                    random_state=42)
        tuned[name] = search.fit(X_train, y_train)
        log(f"Tuning {name}: {search.best_params_}")

    f2 = make_scorer(fbeta_score, beta=2)
    thresholded = {}
    for name in tuned:
        model = TunedThresholdClassifierCV(tuned[name].best_estimator_, scoring=f2, cv=cv,
                                           store_cv_results=True, n_jobs=-1)
        thresholded[name] = model.fit(X_train, y_train)
        log(f"Threshold {name}: {model.best_threshold_:.3f}")

    oof_tuned = {"y_true": y_train.to_numpy()}
    test_proba = {"y_true": y_test.to_numpy()}
    ranking_rows, test_rows = [], []
    for name in tuned:
        threshold = float(thresholded[name].best_threshold_)
        oof = cross_val_predict(tuned[name].best_estimator_, X_train, y_train, cv=cv,
                                method="predict_proba", n_jobs=-1)[:, 1]
        oof_pred = oof >= threshold
        oof_tuned[name] = oof
        ranking_rows.append({
            "Model": name,
            "PR-AUC": average_precision_score(y_train, oof),
            "ROC-AUC": roc_auc_score(y_train, oof),
            "F2": fbeta_score(y_train, oof_pred, beta=2),
            "MCC": matthews_corrcoef(y_train, oof_pred),
            "Metode Resampling": best_strategy[name],
            "Threshold": threshold,
        })
        proba = thresholded[name].predict_proba(X_test)[:, 1]
        pred = thresholded[name].predict(X_test)
        test_proba[name] = proba
        test_rows.append({
            "Model": name, "Metode Resampling": best_strategy[name], "Threshold": threshold,
            "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred), "Specificity": specificity_score(y_test, pred),
            "F1": f1_score(y_test, pred), "F2": fbeta_score(y_test, pred, beta=2),
            "MCC": matthews_corrcoef(y_test, pred),
            "PR-AUC": average_precision_score(y_test, proba), "ROC-AUC": roc_auc_score(y_test, proba),
        })
    test_results = pd.DataFrame(test_rows)
    test_results.to_csv(ART / "test_results.csv", index=False)
    pd.DataFrame(ranking_rows).to_csv(ART / "ranking.csv", index=False)
    pd.DataFrame(oof_tuned).to_csv(ART / "oof_tuned.csv.gz", index=False, float_format="%.10f")
    pd.DataFrame(test_proba).to_csv(ART / "test_proba.csv.gz", index=False, float_format="%.10f")

    # ---------- Bootstrap CI (notebook) ----------
    log("Bootstrap 2.000 resampling...")
    ci_rows = []
    y_array = y_test.to_numpy()
    for name in tuned:
        thr = float(thresholded[name].best_threshold_)
        functions = {
            "PR-AUC": lambda t, p: average_precision_score(t, p),
            "Recall": lambda t, p: recall_score(t, p >= thr),
            "F2": lambda t, p: fbeta_score(t, p >= thr, beta=2),
            "MCC": lambda t, p: matthews_corrcoef(t, p >= thr),
        }
        for metric, function in functions.items():
            interval = bootstrap((y_array, test_proba[name]), function, paired=True, vectorized=False,
                                 n_resamples=2000, random_state=42, method="percentile").confidence_interval
            ci_rows.append({"Model": name, "Metric": metric, "Value": function(y_array, test_proba[name]),
                            "Low": interval.low, "High": interval.high})
    pd.DataFrame(ci_rows).to_csv(ART / "bootstrap_ci.csv", index=False)

    # ---------- Uji statistik (repeated CV) ----------
    log("Repeated CV 5x5 + uji Friedman...")
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    folds = pd.DataFrame({
        name: cross_val_score(tuned[name].best_estimator_, X_train, y_train, cv=rcv,
                              scoring="average_precision", n_jobs=-1)
        for name in tuned
    })
    folds.to_csv(ART / "repeated_cv.csv", index=False)
    chi2, p_value = stats.friedmanchisquare(*[folds[c] for c in folds.columns])
    try:
        import scikit_posthocs as sp
        sp.posthoc_nemenyi_friedman(folds).to_csv(ART / "nemenyi.csv")
    except ImportError:
        log("scikit-posthocs tidak terpasang: tabel Nemenyi dilewati")

    # ---------- Interpretasi ----------
    perm = permutation_importance(tuned[FINAL_MODEL].best_estimator_, X_test, y_test,
                                  scoring="average_precision", n_repeats=30, random_state=42, n_jobs=-1)
    perm_df = pd.DataFrame({"feature": X_test.columns, "importance": perm.importances_mean,
                            "std": perm.importances_std}).sort_values("importance", ascending=False)
    perm_df.to_csv(ART / "permutation_importance.csv", index=False)

    lr = tuned["LR"].best_estimator_
    pd.DataFrame({
        "term": lr.named_steps["prep"].get_feature_names_out(),
        "koefisien": lr.named_steps["clf"].coef_[0],
        "odds_ratio": np.exp(lr.named_steps["clf"].coef_[0]),
    }).to_csv(ART / "lr_odds.csv", index=False)

    # ---------- Artefak model: imputer + preprocessing + classifier ----------
    fitted = thresholded[FINAL_MODEL].estimator_
    final_pipeline = Pipeline([
        ("impute", imputer),
        ("prep", fitted.named_steps["prep"]),
        ("clf", fitted.named_steps["clf"]),
    ])
    np.testing.assert_allclose(final_pipeline.predict_proba(X_test_raw)[:, 1], test_proba[FINAL_MODEL])
    threshold = float(thresholded[FINAL_MODEL].best_threshold_)
    joblib.dump({
        "pipeline": final_pipeline, "threshold": threshold, "model_name": FINAL_MODEL,
        "strategy": best_strategy[FINAL_MODEL], "features": FEATURES,
        "best_params": tuned[FINAL_MODEL].best_params_,
    }, ART / "model.joblib", compress=3)

    verification = verify(cv_results, test_results, perm_df)
    (ART / "verification.json").write_text(json.dumps(verification, indent=1), encoding="utf-8")

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "rows_raw": int(len(df)),
        "rows_clean": int(len(clean)),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "missing": {c: int(v) for c, v in df.drop(columns="id").isna().sum().items()},
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "train_stroke": int(y_train.sum()), "test_stroke": int(y_test.sum()),
        "friedman": {"chi2": float(chi2), "p_value": float(p_value)},
        "final_model": FINAL_MODEL,
    }
    (ART / "metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    write_requirements()

    if verification.get("available"):
        log(f"Verifikasi vs notebook: {verification['checked']} angka dicek, "
            f"{len(verification['mismatches'])} berbeda")
        for item in verification["mismatches"][:15]:
            log(f"  {item}")
    archive = make_zip()
    log(f"Selesai. Paket siap unggah: {archive}")
    log(f"Pilih Python {sys.version_info.major}.{sys.version_info.minor} saat deploy di Streamlit Cloud.")


if __name__ == "__main__":
    main()

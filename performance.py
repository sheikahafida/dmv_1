"""Halaman 3: perbandingan classifier dan strategi imbalance."""
import numpy as np
import pandas as pd
import streamlit as st

from utils import charts as C
from utils import data as D
from utils import illustrations as art
from utils.styles import (confusion_matrix, esc, hero, kpi, observation, panel_title, score_cards,
                          table)

METRICS = {"Recall": "recall", "PR-AUC": "pr_auc", "MCC": "mcc", "F2": "f2", "F1-Score": "f1",
           "ROC-AUC": "roc_auc", "Precision": "precision", "Specificity": "specificity",
           "Accuracy": "accuracy"}
SOURCE_TEST = "Model tuned · Test set"
SOURCE_OOF = "Model tuned · CV out-of-fold (training)"
SOURCE_GRID = "Grid eksperimen · CV out-of-fold (training)"


def set_value(key, value):
    st.session_state[key] = value


def render(tables):
    cv, test, meta = tables["cv_results"], tables["test_results"], tables["meta"]
    final = meta["final_model"]
    best = test.set_index("Model").loc[final]

    hero("Model Performance", "Perbandingan Model & Imbalance Handling",
         f"{cv['Model'].nunique()} classifier dan {cv['Metode Resampling'].nunique()} strategi imbalance, "
         f"{len(cv)} kombinasi (KNN tidak memiliki class weight).",
         [(f"Terpilih: {D.MODEL_NAMES[final]} + {best['Metode Resampling']}", "warn"),
          (f"Threshold {best['Threshold']:.3f}", ""), (f"Test set n = {meta['test_rows']:,}", "")],
         ring=(best["Recall"], "recall (test)"))

    check = tables["verification"]
    if check.get("available"):
        if check["mismatches"]:
            st.warning(f"{len(check['mismatches'])} dari {check['checked']} angka hasil export berbeda dari "
                       "output notebook (biasanya karena versi library). Detail: artifacts/verification.json.")
        else:
            st.caption(f"✔ {check['checked']} angka cocok dengan output notebook.")

    cards = st.columns(4)
    for column, (name, tint, note) in zip(cards, [
            ("Recall", "yellow", "Stroke yang terdeteksi"), ("Precision", "white", "Prediksi stroke yang benar"),
            ("F2", "aqua", "Menekankan recall"), ("MCC", "green", "Memakai 4 sel matriks")]):
        with column:
            kpi(f"{name} (test)", f"{best[name]:.3f}", note, tint, art.kpi_gauge(best[name]))

    main, side = st.columns([2.2, 1], gap="medium")
    with main:
        with st.container(key="card_heat"):
            panel_title("Heatmap Model × Strategi Imbalance",
                        "Rata-rata 5-fold CV pada training · hyperparameter awal · threshold 0,5")
            metric = st.selectbox("Metrik", list(METRICS), key="perf_metric")
            pivot = cv.pivot(index="Model", columns="Metode Resampling", values=METRICS[metric])
            pivot = pivot.reindex(index=[m for m in D.MODEL_NAMES if m in pivot.index],
                                  columns=D.STRATEGY_ORDER)
            C.show(C.heatmap(pivot, metric), "perf_heat")
            st.download_button("Unduh seluruh metrik (CSV)", cv.to_csv(index=False),
                               "strokelens_cv_results.csv", "text/csv")
    with side:
        with st.container(key="card_why"):
            panel_title("Mengapa bukan Accuracy?", "Contoh nyata dari eksperimen")
            trap = cv.sort_values(["accuracy", "recall"], ascending=[False, True]).iloc[0]
            observation("Accuracy tertinggi",
                        f"{trap['Model']} + {trap['Metode Resampling']}: accuracy {trap['accuracy']:.3f}, "
                        f"tetapi recall {trap['recall']:.3f} dan MCC {trap['mcc']:.3f}.", "warn")
            column = METRICS[metric]
            top = cv.loc[cv[column].idxmax()]
            observation(f"{metric} tertinggi (grid)",
                        f"{top['Model']} + {top['Metode Resampling']} = {top[column]:.3f}; "
                        f"recall {top['recall']:.3f}, precision {top['precision']:.3f}.", "good")
            observation("Trade-off utama",
                        "Menaikkan recall pada data ini menambah alarm palsu: precision tetap rendah karena "
                        "kasus stroke jarang.")

    with st.container(key="card_test"):
        panel_title("Model Setelah Tuning: Evaluasi Test Set",
                    "Strategi terbaik per model (PR-AUC CV), threshold dari CV training dengan kriteria F2")
        rows = []
        for r in test.to_dict("records"):
            name = f'<span class="badge {"hi" if r["Model"] == final else ""}">{esc(r["Model"])}</span>'
            rows.append([name, esc(r["Metode Resampling"])] + [
                f"{r[k]:.3f}" for k in ["Threshold", "Recall", "Precision", "Specificity", "F1", "F2",
                                        "MCC", "PR-AUC", "ROC-AUC", "Accuracy"]])
        table(["Model", "Strategi", "Thr", "Recall", "Precision", "Specificity", "F1", "F2", "MCC",
               "PR-AUC", "ROC-AUC", "Accuracy"], rows)

        with st.expander("Kriteria pemilihan model (CV training)"):
            ranking = tables["ranking"].set_index("Model")
            keys = ["PR-AUC", "F2", "MCC"]
            ranks = ranking[keys].rank(ascending=False)
            view = ranking[keys + ["ROC-AUC"]].copy()
            view["Rata-rata peringkat (PR-AUC, F2, MCC)"] = ranks.mean(axis=1)
            st.dataframe(view.round(4), width="stretch")
            leader = view["Rata-rata peringkat (PR-AUC, F2, MCC)"].idxmin()
            st.info(f"{D.MODEL_NAMES[final]} dipilih karena F2 dan MCC CV tertinggi. "
                    + (f"Catatan: bila memakai rata-rata peringkat PR-AUC, F2, dan MCC, urutan pertama adalah "
                       f"{D.MODEL_NAMES[leader]}. Selaraskan narasi kriteria di laporan."
                       if leader != final else ""))
        with st.expander("Ketidakpastian dan uji statistik"):
            ci = tables["bootstrap_ci"].copy()
            ci["text"] = ci.apply(lambda r: f"{r['Value']:.3f} [{r['Low']:.3f}, {r['High']:.3f}]", axis=1)
            st.markdown("**Bootstrap 95% CI pada test set (2.000 resampling)**")
            st.dataframe(ci.pivot(index="Model", columns="Metric", values="text"), width="stretch")
            f = meta["friedman"]
            p_text = "< 0.0001" if f["p_value"] < 1e-4 else f"= {f['p_value']:.4f}"
            st.markdown(f"**Friedman (PR-AUC, repeated CV 5×5):** χ² = {f['chi2']:.3f}, p {p_text}")
            if tables["nemenyi"] is not None:
                st.markdown("p-value post-hoc Nemenyi")
                st.dataframe(tables["nemenyi"].round(4), width="stretch")

    evaluation_panel(tables)


def evaluation_panel(tables):
    with st.container(key="card_eval"):
        panel_title("Panel Evaluasi Model & Threshold Simulator",
                    "Geser threshold untuk melihat trade-off. Hasil eksperimen tersimpan tidak berubah.")
        a, b, c = st.columns([1.6, 1, 1])
        source = a.selectbox("Sumber prediksi", [SOURCE_TEST, SOURCE_OOF, SOURCE_GRID], key="eval_source")
        models = [m for m in D.MODEL_NAMES if m in tables["cv_results"]["Model"].unique()]
        model = b.selectbox("Model", models, index=models.index(tables["meta"]["final_model"]),
                            key="eval_model", format_func=D.MODEL_NAMES.get)
        if source == SOURCE_GRID:
            available = [s for s in D.STRATEGY_ORDER if f"{model}|{s}" in tables["oof_grid"].columns]
            strategy = c.selectbox("Strategi", available, key=f"eval_strategy_{model}")
            frame, column, reference = tables["oof_grid"], f"{model}|{strategy}", 0.5
        else:
            row = tables["test_results"].set_index("Model").loc[model]
            strategy, reference = row["Metode Resampling"], float(row["Threshold"])
            c.text_input("Strategi (dari tuning)", strategy, disabled=True, key=f"eval_fixed_{model}")
            frame = tables["test_proba"] if source == SOURCE_TEST else tables["oof_tuned"]
            column = model

        y, proba = frame["y_true"].to_numpy(), frame[column].to_numpy()
        key = f"thr_{source}_{model}_{strategy}"
        st.session_state.setdefault(key, float(reference))
        slider_col, button_col = st.columns([4, 1], vertical_alignment="bottom")
        threshold = slider_col.slider("Threshold", 0.0, 1.0, step=0.001, format="%.3f", key=key)
        button_col.button("Kembali ke acuan", key=f"reset_{key}", on_click=set_value,
                          args=(key, float(reference)), width="stretch")
        # slider membulatkan ke 3 desimal; di posisi acuan pakai threshold presisi penuh
        effective = reference if abs(threshold - reference) < 0.001 else threshold

        m = D.confusion_and_metrics(y, proba, effective)
        from sklearn.metrics import average_precision_score, roc_auc_score
        score_cards([(k, f"{m[k]:.3f}") for k in ["Recall", "Precision", "Specificity", "F1", "F2", "MCC", "Accuracy"]]
                    + [("PR-AUC", f"{average_precision_score(y, proba):.3f}"),
                       ("ROC-AUC", f"{roc_auc_score(y, proba):.3f}")])
        left, right = st.columns([1, 1.25], gap="medium")
        with left:
            confusion_matrix(m)
            base = D.confusion_and_metrics(y, proba, reference)
            st.caption(f"Dibanding threshold acuan: FP {m['FP'] - base['FP']:+d}, FN {m['FN'] - base['FN']:+d}.")
        with right:
            grid = np.linspace(0, 1, 201)
            values = [D.confusion_and_metrics(y, proba, t) for t in grid]
            curves = pd.DataFrame(values)
            C.show(C.threshold_curves(grid, {"Recall": curves["Recall"], "Precision": curves["Precision"],
                                             "F2": curves["F2"]}, effective, reference), "eval_curve")
        if source == SOURCE_TEST:
            st.caption("⚠ Simulasi pada test set hanya ilustrasi. Threshold penelitian ditentukan dari CV training, "
                       "bukan dipilih dari test set.")
        elif source == SOURCE_GRID:
            st.caption("Metrik di sini digabung dari seluruh prediksi out-of-fold, sehingga bisa sedikit berbeda "
                       "dari rata-rata per fold pada heatmap.")

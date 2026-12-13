"""Halaman 5: simulasi klasifikasi berbasis input."""
import pandas as pd
import streamlit as st

from utils import charts as C
from utils import data as D
from utils import illustrations as art
from utils.explain import explain
from utils.preprocessing import FEATURES
from utils.styles import esc, hero, html, panel_title, table

YES_NO = {0: "Tidak", 1: "Ya"}


def render(tables):
    data = tables["data"]
    model = D.load_model()
    name = D.MODEL_NAMES[model["model_name"]]
    test = tables["test_results"].set_index("Model").loc[model["model_name"]]
    train = data[data["split"] == "train"]

    hero("Patient Simulator", "Simulasi Klasifikasi Interaktif",
         "Demonstrasi model untuk edukasi dan penelitian. Bukan alat diagnosis.",
         [(f"{name} + {model['strategy']}", ""), (f"Threshold {model['threshold']:.3f}", ""),
          ("Bukan diagnosis medis", "warn")])

    def options(column):
        return sorted(train[column].unique())

    def mode_index(column):
        return options(column).index(train[column].mode().iloc[0])

    def bounds(column):
        return float(train[column].min()), float(train[column].max())

    form_col, result_col = st.columns([1.25, 1], gap="medium")
    with form_col:
        with st.container(key="card_form"):
            panel_title("Profil Input", "Rentang dan kategori sama dengan data training")
            with st.form("simulator", border=False):
                st.markdown("**Demografi**")
                a, b = st.columns(2)
                low, high = bounds("age")
                age = a.number_input("Usia (tahun)", low, high, float(train["age"].median()), 1.0)
                gender = b.selectbox("Gender", options("gender"), index=mode_index("gender"))
                residence = a.selectbox("Residence type", options("Residence_type"), index=mode_index("Residence_type"))
                married = b.selectbox("Ever married", options("ever_married"), index=mode_index("ever_married"))
                st.markdown("**Kondisi Kesehatan**")
                a, b = st.columns(2)
                hypertension = a.selectbox("Hypertension", [0, 1], format_func=YES_NO.get)
                heart = b.selectbox("Heart disease", [0, 1], format_func=YES_NO.get)
                low, high = bounds("bmi")
                bmi = a.number_input("BMI", low, high, float(train["bmi"].median()), 0.1)
                low, high = bounds("avg_glucose_level")
                glucose = b.number_input("Average glucose level", low, high,
                                         float(train["avg_glucose_level"].median()), 1.0)
                unknown_bmi = a.checkbox("BMI tidak diketahui (diimputasi)")
                st.markdown("**Gaya Hidup / Sosial**")
                a, b = st.columns(2)
                work = a.selectbox("Work type", options("work_type"), index=mode_index("work_type"))
                smoking = b.selectbox("Smoking status", options("smoking_status"), index=mode_index("smoking_status"))
                submitted = st.form_submit_button("Klasifikasikan", type="primary", width="stretch")
        if submitted:
            st.session_state["sim_row"] = {
                "gender": gender, "age": float(age), "hypertension": int(hypertension),
                "heart_disease": int(heart), "ever_married": married, "work_type": work,
                "Residence_type": residence, "avg_glucose_level": float(glucose),
                "bmi": None if unknown_bmi else float(bmi), "smoking_status": smoking,
            }

    row = st.session_state.get("sim_row")
    with result_col:
        if row is None:
            with st.container(key="card_waiting"):
                html(f'<div style="text-align:center"><div style="width:130px;margin:auto">'
                     f'{art.img(art.kpi_brain(), alt="")}</div><b>Isi profil lalu klik Klasifikasikan</b></div>')
            disclaimer()
            return
        frame = pd.DataFrame([row])[FEATURES]
        frame["bmi"] = frame["bmi"].astype(float)
        with st.spinner("Menjalankan model..."):
            score = float(model["pipeline"].predict_proba(frame)[0, 1])
        positive = score >= model["threshold"]
        title = "Class 1: Stroke" if positive else "Class 0: Non-Stroke"
        icon = art.kpi_brain() if positive else art.kpi_heart()
        relation = "≥" if positive else "<"
        html(f"""<div class="result {'pos' if positive else 'neg'}"><div class="icon">{art.img(icon, alt="")}</div>
        <div>Kelas prediksi model</div><div class="cls">{'⚠ ' if positive else ''}{title}</div>
        <div>Model Score <b>{score:.3f}</b> {relation} threshold <b>{model['threshold']:.3f}</b></div></div>""")
        with st.container(key="card_model"):
            panel_title("Informasi Model")
            table(["Item", "Nilai"], [
                ["Model", esc(name)], ["Strategi imbalance", esc(model["strategy"])],
                ["Threshold (CV training, F2)", f"{model['threshold']:.3f}"],
                ["Recall / Precision (test)", f"{test['Recall']:.3f} / {test['Precision']:.3f}"],
            ])
            st.caption("Model Score belum dikalibrasi (memakai class weight), jadi bukan persentase risiko. "
                       f"Pada test set, sekitar {test['Precision']:.0%} prediksi Class 1 benar-benar berlabel stroke.")
        disclaimer()

    base, phi = explain(tuple(row.items()), model["pipeline"], data)
    ordered = sorted(phi, key=lambda f: abs(phi[f]), reverse=True)
    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        with st.container(key="card_contrib"):
            panel_title("Faktor Paling Memengaruhi Hasil Ini",
                        f"SHAP relatif terhadap base value {base:.3f}; positif = menaikkan skor")
            top = ordered[:6]
            C.show(C.horizontal_bars(
                [D.FEATURE_LABELS[f] for f in top], [phi[f] for f in top],
                [C.YELLOW if phi[f] > 0 else C.TEAL for f in top], "Kontribusi terhadap skor",
                text=[f"{phi[f]:+.3f}" for f in top], height=320), "sim_shap")
    with right:
        with st.container(key="card_context"):
            panel_title("Konteks Populasi Dataset", "Prevalensi stroke pada kelompok yang serupa per variabel")
            overall = data["stroke"].mean() * 100
            rows = []
            for feature in ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "smoking_status"]:
                value = float("nan") if row[feature] is None else row[feature]
                category = D.category_column(pd.DataFrame({feature: [value]}), feature).iloc[0]
                summary = D.prevalence_table(data, feature).set_index("category")
                if category not in summary.index:
                    continue
                item = summary.loc[category]
                tone = "hi" if item["prevalence"] > overall else ""
                mark = "▲ " if item["prevalence"] > overall else ""
                rows.append([esc(D.FEATURE_LABELS[feature]), esc(category),
                             f'<span class="badge {tone}">{mark}{item["prevalence"]:.1f}%</span>',
                             f'{int(item["n"]):,}'])
            table(["Variabel", "Kelompok Anda", "Prevalensi", "n"], rows)
            st.caption(f"Prevalensi seluruh dataset: {overall:.1f}%. Angka ini deskriptif, bukan risiko individu.")


def disclaimer():
    html("""<div class="disclaimer"><b>⚠ Disclaimer medis</b><br>
    StrokeLens adalah alat edukasi dan penelitian. Hasilnya <b>bukan diagnosis</b>, bukan estimasi risiko klinis,
    dan tidak menunjukkan tingkat keparahan. Dataset hanya memiliki label biner 0/1. Untuk keluhan kesehatan,
    hubungi tenaga medis. Gejala mendadak seperti wajah mencong, lengan lemah, atau bicara pelo adalah keadaan
    darurat: segera ke IGD.</div>""")

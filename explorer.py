"""Halaman 2: eksplorasi karakteristik pasien."""
import math

import streamlit as st

from utils import charts as C
from utils import data as D
from utils.preprocessing import AGE_LABELS, FEATURES, age_group
from utils.styles import esc, hero, observation, panel_title, table

FILTERS = {
    "flt_age_group": ("Age group", "age_group"), "flt_gender": ("Gender", "gender"),
    "flt_hypertension": ("Hypertension", "hypertension"), "flt_heart": ("Heart disease", "heart_disease"),
    "flt_smoking": ("Smoking status", "smoking_status"),
}
COUNT, PREVALENCE = "Stroke Count", "Stroke Prevalence (%)"


def age_limits(df):
    return int(math.floor(df["age"].min())), int(math.ceil(df["age"].max()))


def init_state(df):
    """Buat nilai awal dan pertahankan pilihan saat berpindah halaman."""
    defaults = {key: [] for key in FILTERS}
    defaults.update({"flt_age_range": age_limits(df), "exp_feature": "age", "exp_metric": PREVALENCE})
    for key, value in defaults.items():
        st.session_state[key] = st.session_state.get(key, value)


def reset_filters(df):
    for key in FILTERS:
        st.session_state[key] = []
    st.session_state["flt_age_range"] = age_limits(df)


def filtered(df):
    view = df.assign(age_group=age_group(df["age"]).astype(str))
    low, high = st.session_state["flt_age_range"]
    if (low, high) != age_limits(df):
        view = view[(view["age"] >= low) & (view["age"] <= high)]
    for key, (_, column) in FILTERS.items():
        if st.session_state[key]:
            view = view[view[column].isin(st.session_state[key])]
    return view


def render(tables):
    df = tables["data"]
    hero("Data Explorer", "Eksplorasi Karakteristik Pasien",
         "Bandingkan volume kasus dan prevalensi stroke antar kelompok, lengkap dengan ukuran tiap kelompok.",
         [(f"{len(df):,} observasi", ""), (f"{len(FEATURES)} variabel", ""), ("Deskriptif, bukan kausal", "warn")])

    with st.container(key="card_filters"):
        panel_title("Subgroup Cross-Filters", "Kosongkan pilihan berarti semua kategori")
        options = {
            "flt_age_group": AGE_LABELS, "flt_gender": sorted(df["gender"].unique()),
            "flt_hypertension": [0, 1], "flt_heart": [0, 1],
            "flt_smoking": sorted(df["smoking_status"].unique()),
        }
        for column, (key, (label, _)) in zip(st.columns(5), FILTERS.items()):
            with column:
                if key in ("flt_hypertension", "flt_heart"):
                    st.multiselect(label, options[key], key=key, placeholder="Semua",
                                   format_func=lambda v: "Ya" if v == 1 else "Tidak")
                else:
                    st.multiselect(label, options[key], key=key, placeholder="Semua")
        feature_col, metric_col, reset_col = st.columns([1.4, 1.6, 0.8], vertical_alignment="bottom")
        feature_col.selectbox("Variabel", FEATURES, key="exp_feature", format_func=D.FEATURE_LABELS.get)
        metric_col.radio("Metrik", [PREVALENCE, COUNT], key="exp_metric", horizontal=True)
        reset_col.button("Reset Filter", key="reset_explorer", on_click=reset_filters, args=(df,), width="stretch")

    view = filtered(df)
    if view.empty:
        st.warning("Tidak ada observasi untuk kombinasi filter ini. Klik Reset Filter.")
        return

    feature, metric = st.session_state["exp_feature"], st.session_state["exp_metric"]
    label = D.FEATURE_LABELS[feature]
    summary = D.prevalence_table(view, feature)
    overall = view["stroke"].mean() * 100
    hover = [f"{r.category}<br>{int(r.stroke)} stroke dari n = {int(r.n):,}<br>Prevalensi {r.prevalence:.2f}%"
             for r in summary.itertuples()]

    main, side = st.columns([2.1, 1], gap="medium")
    with main:
        with st.container(key="card_chart"):
            panel_title(f"{metric} menurut {label}",
                        f"n = {len(view):,} observasi · {int(view['stroke'].sum())} stroke · "
                        f"prevalensi kelompok terfilter {overall:.2f}%")
            if metric == COUNT:
                values, color, axis = summary["stroke"], C.YELLOW, "Jumlah kasus stroke"
                text = [f"{int(r.stroke)}<br>n={int(r.n):,}" for r in summary.itertuples()]
            else:
                values, color, axis = summary["prevalence"], C.TEAL, "Prevalensi stroke (%)"
                text = [f"{r.prevalence:.1f}%<br>n={int(r.n):,}" for r in summary.itertuples()]
            figure = C.bars(summary["category"], values, text, color, axis, hover, 410)
            if metric == PREVALENCE:
                figure.add_hline(y=overall, line=dict(color=C.INK, dash="dash", width=1),
                                 annotation_text=f"rata-rata {overall:.1f}%")
            C.show(figure, "exp_bar")
            if feature in ("avg_glucose_level", "bmi"):
                st.caption("Pengelompokan glukosa/BMI hanya untuk tampilan; model memakai nilai numerik asli.")

        if feature in ("age", "avg_glucose_level", "bmi"):
            with st.container(key="card_dist"):
                panel_title(f"Sebaran {label} per kelas", "Persentase di dalam masing-masing kelas")
                import plotly.graph_objects as go
                figure = go.Figure()
                for value, name, color in [(0, "Non-Stroke (0)", C.TEAL), (1, "Stroke (1)", C.YELLOW)]:
                    series = view.loc[view["stroke"] == value, feature].dropna()
                    figure.add_trace(go.Histogram(x=series, name=f"{name}, n={len(series):,}", nbinsx=30,
                                                  histnorm="percent", marker_color=color, opacity=0.72))
                figure.update_layout(barmode="overlay")
                figure = C.style(figure, 280)
                figure.update_xaxes(title=label)
                figure.update_yaxes(title="% dalam kelas")
                C.show(figure, "exp_hist")

    with side:
        with st.container(key="card_table"):
            panel_title("Ringkasan Kelompok", "Badge kuning: di atas rata-rata filter")
            rows = []
            for r in summary.itertuples():
                tone = "hi" if r.prevalence > overall else ""
                mark = "▲ " if r.prevalence > overall else ""
                rows.append([esc(r.category), f"{int(r.n):,}", f"{int(r.stroke)}",
                             f'<span class="badge {tone}">{mark}{r.prevalence:.1f}%</span>'])
            table(["Kategori", "n", "Stroke", "Prevalensi"], rows)
            st.download_button("Unduh CSV", summary.to_csv(index=False), f"strokelens_{feature}.csv",
                               "text/csv", width="stretch")
        with st.container(key="card_note"):
            panel_title("Cara Membaca")
            observation("Count ≠ risiko kelompok",
                        "Count mengikuti ukuran kelompok. Untuk membandingkan antar kelompok, gunakan prevalensi.")
            observation("Korelasi, bukan sebab-akibat",
                        "Pola di sini belum dikontrol terhadap usia atau faktor lain.", "warn")
            small = summary[summary["n"] < 30]
            if len(small):
                observation("Kelompok kecil",
                            "n < 30, prevalensinya tidak stabil: " + ", ".join(small["category"]) + ".", "warn")

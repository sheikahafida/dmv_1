"""Halaman 1: ringkasan dataset dan temuan."""
import streamlit as st

from utils import charts as C
from utils import data as D
from utils import illustrations as art
from utils.preprocessing import FEATURES
from utils.styles import esc, hero, kpi, observation, panel_title, table


def render(tables):
    df, meta = tables["data"], tables["meta"]
    total = len(df)
    positive = int(df["stroke"].sum())
    negative = total - positive
    rate = positive / total

    hero("Overview", "Ringkasan Data Stroke",
         "Evaluating Stroke Classification Performance through Different Class-Imbalance Handling Strategies.",
         [(f"{total:,} observasi", ""), (f"{len(FEATURES)} prediktor", ""),
          (f"Rasio kelas 1 : {negative / positive:.1f}", "warn")],
         ring=(rate, "kelas Stroke (1)"))

    main, side = st.columns([2.2, 1], gap="medium")
    with main:
        left, right = st.columns(2, gap="small")
        with left:
            kpi("Total Observasi", f"{total:,}", "Dataset setelah cleaning", "aqua", art.kpi_patients())
            kpi("Non-Stroke (0)", f"{negative:,}", "Kelas mayoritas", "green", art.kpi_heart(), f"{1 - rate:.1%}")
        with right:
            kpi("Kasus Stroke (1)", f"{positive:,}", "Kelas minoritas (positif)", "yellow", art.kpi_brain(), f"{rate:.1%}")
            kpi("Jumlah Prediktor", str(len(FEATURES)), "Kolom id tidak dipakai", "white", art.kpi_features())

        with st.container(key="card_class"):
            panel_title("Distribusi Kelas Target", "Jumlah dan persentase tiap kelas")
            donut, bar = st.columns([1.15, 1])
            with donut:
                C.show(C.class_donut(negative, positive), "ov_donut")
            with bar:
                C.show(C.bars(["Non-Stroke (0)", "Stroke (1)"], [negative, positive],
                              [f"{negative:,} ({1 - rate:.1%})", f"{positive:,} ({rate:.1%})"],
                              [C.TEAL, C.YELLOW], "Jumlah observasi",
                              [f"Non-Stroke: {negative:,}", f"Stroke: {positive:,}"], 320), "ov_bar")

        with st.container(key="card_quality"):
            panel_title("Data Quality & Preprocessing", "Kondisi data mentah dan data siap model")
            bmi_missing = meta["missing"]["bmi"]
            table(["Pemeriksaan", "Sebelum", "Sesudah", "Penanganan"], [
                ["Jumlah baris", f"{meta['rows_raw']:,}", f"{meta['rows_clean']:,}", "Tidak ada baris dihapus"],
                ["Missing BMI", f"{bmi_missing:,}", "0", "Median gender × kelompok usia (dari training)"],
                ["Missing kolom lain", f"{sum(meta['missing'].values()) - bmi_missing:,}", "0", "Tidak perlu"],
                ["Baris duplikat", f"{meta['duplicate_rows']:,}", "0" if meta["duplicate_rows"] == 0 else "-", "Diperiksa"],
                ["ID duplikat", f"{meta['duplicate_ids']:,}", "-", "id hanya identifier"],
                ["Gender 'Other'", f"{int((df['gender'] == 'Other').sum()):,}", "Dipertahankan", "One-Hot Encoding"],
                ["Smoking 'Unknown'", f"{int((df['smoking_status'] == 'Unknown').sum()):,}", "Dipertahankan", "Kategori tersendiri"],
            ])
            st.caption(f"Split stratified 80/20: {meta['train_rows']:,} training ({meta['train_stroke']} stroke) "
                       f"dan {meta['test_rows']:,} testing ({meta['test_stroke']} stroke). "
                       "Resampling hanya pada fold training.")

    with side:
        with st.container(key="card_obs"):
            panel_title("Key Observations", "Dihitung langsung dari data")
            observation("Kelas sangat timpang",
                        f"Ada {negative / positive:.1f} observasi Non-Stroke untuk setiap 1 kasus Stroke.", "warn")
            observation("Accuracy bisa menyesatkan",
                        f"Menebak semua sebagai Non-Stroke sudah memberi accuracy {1 - rate:.1%}, "
                        "tetapi recall 0%. Karena itu Recall, F2, MCC, dan PR-AUC perlu dibaca.", "warn")
            stroke_age = df.loc[df["stroke"] == 1, "age"].median()
            other_age = df.loc[df["stroke"] == 0, "age"].median()
            observation("Usia membedakan paling jelas",
                        f"Median usia kelompok Stroke {stroke_age:.0f} tahun, Non-Stroke {other_age:.0f} tahun.")
            by_missing = df.groupby("bmi_missing")["stroke"].mean() * 100
            if 1 in by_missing.index:
                observation("BMI kosong tidak acak",
                            f"Prevalensi stroke pada BMI kosong {by_missing[1]:.1f}% vs "
                            f"{by_missing[0]:.1f}% pada BMI tercatat.")
            observation("PR-AUC dibaca terhadap prevalensi",
                        f"Model acak memiliki PR-AUC sekitar {rate:.3f}; nilai model perlu dibandingkan dengan angka ini.",
                        "good")

        with st.container(key="card_top"):
            panel_title("Prevalensi Tertinggi", "Per kondisi/kelompok, dengan denominator")
            rows = []
            for feature in ["age", "avg_glucose_level", "heart_disease", "hypertension", "smoking_status"]:
                summary = D.prevalence_table(df, feature)
                top = summary.loc[summary["prevalence"].idxmax()]
                rows.append([esc(D.FEATURE_LABELS[feature]), f'<span class="badge">{esc(top["category"])}</span>',
                             f'{top["prevalence"]:.1f}%', f'{int(top["n"]):,}'])
            table(["Variabel", "Kelompok", "Prevalensi", "n"], rows)

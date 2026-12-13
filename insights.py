"""Halaman 4: kontribusi fitur dan interpretasi model."""
import streamlit as st

from utils import charts as C
from utils import data as D
from utils.explain import explain
from utils.preprocessing import FEATURES
from utils.styles import esc, hero, observation, panel_title, table


def render(tables):
    data, meta = tables["data"], tables["meta"]
    model = D.load_model()
    name = D.MODEL_NAMES[model["model_name"]]
    perm = tables["permutation_importance"]

    hero("Feature Insights", "Kontribusi Fitur & Interpretasi",
         f"Fitur mana yang dipakai {name} untuk membedakan kelas, secara global dan per observasi.",
         [(f"{name} + {model['strategy']}", ""), ("Test set, 30 pengulangan", ""),
          ("Predictive contribution ≠ causal effect", "warn")])

    main, side = st.columns([2.2, 1], gap="medium")
    with main:
        with st.container(key="card_perm"):
            panel_title("Global: Permutation Importance",
                        "Penurunan PR-AUC test saat satu fitur diacak (mean ± std)")
            colors = [C.TEAL if i < 3 and v > 0 else C.AQUA for i, v in enumerate(perm["importance"])]
            C.show(C.horizontal_bars([D.FEATURE_LABELS[f] for f in perm["feature"]], perm["importance"],
                                     colors, "Penurunan PR-AUC", errors=perm["std"],
                                     text=[f"{v:.4f}" for v in perm["importance"]]), "ins_perm")
    with side:
        with st.container(key="card_perm_note"):
            panel_title("Key Observations")
            top = perm.iloc[:3]
            observation("Tiga teratas", ", ".join(
                f"{D.FEATURE_LABELS[r.feature]} ({r.importance:.3f})" for r in top.itertuples()) + ".", "good")
            noisy = perm[(perm["importance"].abs() <= perm["std"])]
            if len(noisy):
                observation("Tidak terbedakan dari nol (|mean| ≤ std)",
                            ", ".join(D.FEATURE_LABELS[f] for f in noisy["feature"]) + ".")
            observation("Wajib diingat",
                        "Predictive contribution ≠ causal effect. Importance menggambarkan perilaku model ini "
                        "pada data ini, bukan penyebab stroke.", "warn")

    test_rows = data[data["split"] == "test"].reset_index(drop=True)
    with st.container(key="card_local"):
        panel_title("Local Explanation: SHAP",
                    "Shapley value eksak pada 10 fitur, latar 100 sampel training. Dihitung oleh dashboard "
                    "(SHAP tidak ada di notebook).")
        a, b = st.columns([1, 1.4])
        group = a.radio("Kelompok sampel test", ["Stroke (1)", "Non-Stroke (0)"], horizontal=True, key="ins_group")
        pool = test_rows[test_rows["stroke"] == (1 if group.startswith("Stroke") else 0)]
        choice = b.selectbox(
            "Observasi", list(pool.index), key=f"ins_obs_{group}",
            format_func=lambda i: f"Sampel {i + 1}: usia {pool.at[i, 'age']:g}, {pool.at[i, 'gender']}, "
                                  f"glukosa {pool.at[i, 'avg_glucose_level']:.1f}")
        row = {f: pool.at[choice, f] for f in FEATURES}
        base, phi = explain(tuple(row.items()), model["pipeline"], data)
        ordered = sorted(phi, key=lambda f: abs(phi[f]), reverse=True)
        final = base + sum(phi.values())

        left, right = st.columns([1.9, 1], gap="medium")
        with left:
            C.show(C.waterfall(base, [f"{D.FEATURE_LABELS[f]} = {_show(f, row[f])}" for f in ordered],
                               [phi[f] for f in ordered], final), "ins_water")
            st.caption("Kuning menaikkan skor, teal menurunkan skor. Tanda +/- juga tertulis pada tiap batang.")
        with right:
            predicted = int(final >= model["threshold"] - 1e-9)
            observation("Hasil sampel",
                        f"Skor model {final:.3f} vs threshold {model['threshold']:.3f} → prediksi Class {predicted}; "
                        f"label aktual Class {int(pool.at[choice, 'stroke'])}.",
                        "warn" if predicted else "")
            table(["Fitur", "Arah", "Kontribusi"], [
                [esc(D.FEATURE_LABELS[f]), "▲ naik" if phi[f] > 0 else "▼ turun" if phi[f] < 0 else "–",
                 f"{phi[f]:+.3f}"] for f in ordered[:5]])

    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(key="card_odds"):
            panel_title("Pembanding: Koefisien Logistic Regression",
                        "Model LR tuned (penalti L1); fitur numerik distandardisasi")
            odds = tables["lr_odds"]
            odds = odds[odds["koefisien"].abs() > 1e-8].sort_values("koefisien", key=abs, ascending=False)
            labels = odds["term"].str.replace(r"^(num|cat|bin)__", "", regex=True)
            C.show(C.horizontal_bars(labels, odds["koefisien"],
                                     [C.LEAF if v > 0 else C.TEAL for v in odds["koefisien"]], "Koefisien",
                                     text=[f"OR {v:.2f}" for v in odds["odds_ratio"]]), "ins_odds")
            st.caption("Koefisien nol (dihapus L1) tidak ditampilkan.")
    with right:
        with st.container(key="card_selection"):
            panel_title("Feature Selection Comparison")
            observation("Belum ada di notebook",
                        "Notebook tidak membandingkan seluruh fitur dengan subset fitur, sehingga tidak ada angka "
                        "yang ditampilkan di sini. Semua model memakai 10 prediktor.", "warn")
            st.caption(f"Importance dihitung pada test set ({meta['test_rows']:,} observasi, "
                       f"{meta['test_stroke']} stroke). Jangan memakainya untuk memilih fitur lalu "
                       "mengevaluasi ulang pada test set yang sama.")


def _show(feature, value):
    if feature in ("hypertension", "heart_disease"):
        return "Ya" if value == 1 else "Tidak"
    if feature in ("age", "avg_glucose_level", "bmi"):
        return "kosong" if value != value else f"{value:g}"
    return str(value)

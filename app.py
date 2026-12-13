"""StrokeLens - dashboard penelitian klasifikasi stroke pada data tidak seimbang."""
import streamlit as st

from utils import data as D
from utils.styles import html, inject_css
from views import explorer, insights, overview, performance, simulator

st.set_page_config(page_title="StrokeLens • Research Dashboard", page_icon="🩺", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

PAGES = {
    "Overview": (":material/dashboard:", overview.render),
    "Data Explorer": (":material/query_stats:", explorer.render),
    "Model Performance": (":material/leaderboard:", performance.render),
    "Feature Insights": (":material/lightbulb:", insights.render),
    "Patient Simulator": (":material/stethoscope:", simulator.render),
}


def go_to(page):
    st.session_state["page"] = page


def setup_screen(missing):
    st.title("StrokeLens belum memiliki artefak")
    st.info("Jalankan `python export_artifacts.py` (lihat README), lalu commit folder `artifacts/` dan `data/`.")
    st.write("File yang belum ada:")
    st.code("\n".join(missing))


def main():
    missing = D.missing_artifacts()
    if missing:
        setup_screen(missing)
        return
    tables = D.load_tables()
    st.session_state.setdefault("page", "Overview")
    explorer.init_state(tables["data"])

    with st.sidebar:
        html('<div class="brand"><div class="brand-mark">🫀</div><div><b>StrokeLens</b>'
             '<span>Research Dashboard</span></div></div>')
        for name, (icon, _) in PAGES.items():
            st.button(name, key=f"nav_{name}", icon=icon, width="stretch",
                      type="primary" if st.session_state["page"] == name else "secondary",
                      on_click=go_to, args=(name,))
        st.divider()
        st.caption("KONTROL GLOBAL")
        low, high = explorer.age_limits(tables["data"])
        st.slider("Rentang usia (Data Explorer)", low, high, key="flt_age_range")
        st.button("Reset filter", key="reset_all", icon=":material/restart_alt:", width="stretch",
                  on_click=explorer.reset_filters, args=(tables["data"],))
        st.caption("Filter hanya memengaruhi eksplorasi data, tidak mengubah hasil eksperimen model.")

    PAGES[st.session_state["page"]][1](tables)


main()

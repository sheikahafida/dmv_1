"""CSS dan komponen HTML (hero, kartu KPI, panel, badge)."""
import html as html_lib

import streamlit as st

from utils import illustrations as art

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family:'Inter','Source Sans Pro',sans-serif;}
.stApp {background:#F7FAF9; color:#263638;}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"] {display:none !important;}
[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:2.2rem; padding-bottom:3rem; max-width:1320px;}

section[data-testid="stSidebar"] {background:#57909A;}
section[data-testid="stSidebar"][aria-expanded="true"] {min-width:268px !important; max-width:268px !important;}
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#FFFFFF !important;}
section[data-testid="stSidebar"] .stButton button {justify-content:flex-start; border:0; border-radius:12px; background:transparent; color:#FFFFFF; font-weight:600;}
section[data-testid="stSidebar"] .stButton button:hover {background:rgba(255,255,255,.16); color:#FFFFFF;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {background:#FFFFFF; color:#2F6670;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] p {color:#2F6670 !important;}
.brand {display:flex; gap:10px; align-items:center; margin-bottom:14px;}
.brand-mark {width:38px; height:38px; border-radius:12px; background:#FFFFFF; display:flex; align-items:center; justify-content:center; font-size:20px;}
.brand b {color:#FFFFFF; font-size:1.15rem; display:block; line-height:1.1;}
.brand span {color:#FFFFFF; font-size:.72rem; letter-spacing:.08em; text-transform:uppercase;}

[class*="st-key-card"] {background:#FFFFFF; border-radius:16px; box-shadow:0 4px 18px rgba(38,54,56,.07); padding:18px 20px;}

.hero {display:flex; justify-content:space-between; gap:18px; background:#57909A; border-radius:20px; padding:26px 30px; margin-bottom:20px; overflow:hidden;}
.hero-text {flex:1.5; color:#FFFFFF;}
.hero-text .crumb {font-size:.78rem; opacity:.9;}
.hero-text h1 {color:#FFFFFF; font-size:2rem; line-height:1.18; margin:8px 0; padding:0; font-weight:800;}
.hero-text p {color:#FFFFFF; font-size:.93rem; max-width:560px; margin:0 0 14px;}
.tag {display:inline-block; background:#FFFFFF; color:#263638; border-radius:999px; padding:5px 12px; font-size:.76rem; font-weight:600; margin:0 6px 6px 0;}
.tag.warn {background:#F6D80A;}
.hero-art {flex:1; max-width:390px; position:relative; display:flex; align-items:flex-end;}
.hero-float {position:absolute; right:0; top:0; width:165px; filter:drop-shadow(0 6px 10px rgba(38,54,56,.22));}

.kpi {border-radius:16px; padding:18px 20px; display:flex; justify-content:space-between; align-items:center; gap:10px; min-height:132px; box-shadow:0 4px 18px rgba(38,54,56,.06); margin-bottom:14px;}
.kpi.aqua {background:#DDF2EE;} .kpi.green {background:#E6F3D8;} .kpi.yellow {background:#FFF6BF; border:2px solid #F6D80A;} .kpi.white {background:#FFFFFF;}
.kpi-label {font-size:.84rem; font-weight:600;}
.kpi-value {font-size:2.05rem; font-weight:800; line-height:1.15;}
.kpi-note {font-size:.76rem;}
.kpi-badge {display:inline-block; font-size:.72rem; font-weight:700; background:#FFFFFF; border-radius:999px; padding:2px 9px; margin-left:6px; vertical-align:middle; border:1px solid #D5E5E2;}
.kpi-art {width:80px; flex:none;}

.panel-title {font-weight:700; font-size:1.02rem; margin:0 0 2px;}
.panel-sub {font-size:.78rem; color:#536769; margin-bottom:10px;}
.obs {border-left:4px solid #A5DBD2; background:#F4FAF9; border-radius:10px; padding:10px 12px; margin-bottom:10px; font-size:.85rem;}
.obs.warn {border-left-color:#F6D80A; background:#FFFBE0;}
.obs.good {border-left-color:#8DC26F; background:#F3F9EC;}
.obs b {display:block; margin-bottom:2px;}
table.slim {width:100%; border-collapse:collapse; font-size:.83rem; border:0;}
table.slim th {text-align:left; color:#536769; font-weight:600; border:0; border-bottom:1px solid #DCE8E6; padding:6px 4px;}
table.slim td {border:0; border-bottom:1px solid #EEF4F3; padding:7px 4px;}
.badge {display:inline-block; border-radius:7px; padding:2px 8px; font-size:.74rem; font-weight:700; background:#DDF2EE;}
.badge.hi {background:#F6D80A;} .badge.mid {background:#B7DF8F;}

.cm {display:grid; grid-template-columns:92px 1fr 1fr; gap:8px; font-size:.78rem; text-align:center;}
.cm .h {display:flex; align-items:center; justify-content:center; font-weight:600; color:#536769;}
.cm .c {border-radius:12px; padding:14px 6px;} .cm .c b {display:block; font-size:1.55rem;}
.cm .ok {background:#DDF2EE;} .cm .err {background:#F1F4F4;} .cm .key {background:#FFF6BF; border:2px solid #F6D80A;}

.scores {display:grid; grid-template-columns:repeat(auto-fit,minmax(98px,1fr)); gap:8px; margin-bottom:12px;}
.score {background:#F4FAF9; border-radius:12px; padding:10px; text-align:center;}
.score span {font-size:.72rem; color:#536769; font-weight:600;} .score b {display:block; font-size:1.25rem;}

.result {border-radius:18px; padding:22px; text-align:center; margin-bottom:12px;}
.result.neg {background:#DDF2EE; border:2px solid #57909A;} .result.pos {background:#FFF3A3; border:3px solid #F6D80A;}
.result .cls {font-size:1.65rem; font-weight:800;} .result .icon {width:92px; margin:0 auto 6px;}
.disclaimer {background:#FFFBE0; border:1px solid #F6D80A; border-radius:14px; padding:14px 16px; font-size:.82rem;}

@media (max-width:900px) { .hero {flex-direction:column;} .hero-float {right:0;} }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def html(markup):
    """Render HTML; baris diratakan agar tidak dianggap blok kode oleh Markdown."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def esc(value):
    return html_lib.escape(str(value))


def hero(crumb, title, description, tags, ring=None):
    chips = "".join(f'<span class="tag {cls}">{esc(text)}</span>' for text, cls in tags)
    floating = ""
    if ring:
        floating = f'<div class="hero-float">{art.img(art.mini_ring(ring[0], ring[1]), alt=ring[1])}</div>'
    html(f"""<div class="hero"><div class="hero-text"><div class="crumb">StrokeLens › {esc(crumb)}</div>
    <h1>{esc(title)}</h1><p>{esc(description)}</p>{chips}</div>
    <div class="hero-art">{floating}{art.img(art.hero_scene(), alt="Ilustrasi analisis data kesehatan")}</div></div>""")


def kpi(label, value, note, tint, svg, badge=None):
    badge_html = f'<span class="kpi-badge">{esc(badge)}</span>' if badge else ""
    html(f"""<div class="kpi {tint}"><div><div class="kpi-label">{esc(label)}</div>
    <div class="kpi-value">{esc(value)}{badge_html}</div><div class="kpi-note">{esc(note)}</div></div>
    <div class="kpi-art">{art.img(svg, alt="")}</div></div>""")


def panel_title(title, subtitle=""):
    html(f'<div class="panel-title">{esc(title)}</div><div class="panel-sub">{esc(subtitle)}</div>')


def observation(title, text, tone=""):
    html(f'<div class="obs {tone}"><b>{esc(title)}</b>{esc(text)}</div>')


def table(headers, rows):
    """rows berisi HTML yang sudah aman (gunakan esc untuk teks)."""
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    html(f'<table class="slim"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def score_cards(items):
    cards = "".join(f'<div class="score"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in items)
    html(f'<div class="scores">{cards}</div>')


def confusion_matrix(m):
    html(f"""<div class="cm">
    <div class="h"></div><div class="h">Prediksi Non-Stroke (0)</div><div class="h">Prediksi Stroke (1)</div>
    <div class="h">Aktual Non-Stroke (0)</div><div class="c ok"><b>{m['TN']:,}</b>TN · benar negatif</div><div class="c err"><b>{m['FP']:,}</b>FP · alarm palsu</div>
    <div class="h">Aktual Stroke (1)</div><div class="c err"><b>{m['FN']:,}</b>FN · stroke terlewat</div><div class="c key"><b>{m['TP']:,}</b>TP · stroke terdeteksi</div>
    </div>""")

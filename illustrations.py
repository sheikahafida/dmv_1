"""Ilustrasi SVG buatan sendiri (tanpa aset eksternal), dirender sebagai data URI."""
import base64

TEAL, AQUA, LEAF, MINT, YELLOW = "#57909A", "#A5DBD2", "#8DC26F", "#B7DF8F", "#F6D80A"
INK, WHITE = "#263638", "#FFFFFF"


def img(svg, width="100%", alt=""):
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{data}" style="width:{width}" alt="{alt}">'


def _svg(viewbox, body):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}">{body}</svg>'


def hero_scene():
    """Dokter meninjau dasbor kesehatan: layar, grafik, denyut jantung, tanaman."""
    return _svg("0 -55 360 255", f"""
<circle cx="250" cy="92" r="88" fill="{AQUA}" opacity="0.22"/>
<rect x="150" y="30" width="170" height="112" rx="12" fill="{WHITE}"/>
<rect x="150" y="30" width="170" height="20" rx="10" fill="{AQUA}"/>
<circle cx="163" cy="40" r="3" fill="{TEAL}"/><circle cx="173" cy="40" r="3" fill="{LEAF}"/><circle cx="183" cy="40" r="3" fill="{YELLOW}"/>
<polyline points="162,82 186,82 194,66 204,100 213,74 220,82 250,82" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M283 92c-16-10-22-18-22-26a11 11 0 0 1 22-4 11 11 0 0 1 22 4c0 8-6 16-22 26z" fill="{LEAF}"/>
<rect x="163" y="112" width="14" height="18" rx="4" fill="{AQUA}"/><rect x="183" y="104" width="14" height="26" rx="4" fill="{AQUA}"/>
<rect x="203" y="96" width="14" height="34" rx="4" fill="{TEAL}"/><rect x="223" y="108" width="14" height="22" rx="4" fill="{AQUA}"/>
<rect x="250" y="108" width="56" height="7" rx="3.5" fill="{MINT}"/><rect x="250" y="122" width="40" height="7" rx="3.5" fill="{AQUA}"/>
<rect x="226" y="142" width="18" height="24" fill="#D7ECE8"/><rect x="204" y="164" width="62" height="7" rx="3.5" fill="#D7ECE8"/>
<rect x="20" y="172" width="326" height="8" rx="4" fill="{MINT}"/>
<path d="M62 172v-52c0-18 14-30 33-30s33 12 33 30v52z" fill="{WHITE}"/>
<path d="M85 92h20l-10 20z" fill="{AQUA}"/>
<circle cx="95" cy="66" r="23" fill="#F2B99A"/>
<path d="M71 66c-3-24 14-33 28-31 15 2 24 13 20 32-4-12-9-17-17-19-8 8-20 10-31 18z" fill="{INK}"/>
<path d="M80 100c-8 14-8 30 0 38" fill="none" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>
<circle cx="82" cy="142" r="6" fill="{YELLOW}" stroke="{INK}" stroke-width="2"/>
<path d="M112 100c4 14 4 22 2 30" fill="none" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>
<path d="M120 122c16 4 24-4 36-16" fill="none" stroke="{WHITE}" stroke-width="13" stroke-linecap="round"/>
<circle cx="159" cy="103" r="7" fill="#F2B99A"/>
<path d="M322 172v-18h22v18z" fill="{INK}" opacity="0.55"/>
<path d="M333 156c-18-2-22-18-18-28 14 4 20 14 18 28zM333 156c16-4 20-18 16-30-13 6-19 16-16 30z" fill="{LEAF}"/>
""")


def kpi_patients():
    return _svg("0 0 96 96", f"""
<circle cx="48" cy="48" r="44" fill="{WHITE}" opacity="0.75"/>
<circle cx="48" cy="34" r="12" fill="{TEAL}"/><path d="M28 74c0-14 9-22 20-22s20 8 20 22z" fill="{TEAL}"/>
<circle cx="23" cy="42" r="8" fill="{AQUA}"/><path d="M10 70c0-10 6-16 13-16 5 0 8 2 10 5-5 3-7 7-8 11z" fill="{AQUA}"/>
<circle cx="73" cy="42" r="8" fill="{AQUA}"/><path d="M86 70c0-10-6-16-13-16-5 0-8 2-10 5 5 3 7 7 8 11z" fill="{AQUA}"/>
""")


def kpi_brain():
    return _svg("0 0 96 96", f"""
<circle cx="48" cy="48" r="44" fill="{WHITE}" opacity="0.8"/>
<path d="M46 22c-8-5-20 0-19 10-8 2-11 13-4 18-4 9 4 17 12 15 2 8 9 9 11 6z" fill="{TEAL}"/>
<path d="M50 22c8-5 20 0 19 10 8 2 11 13 4 18 4 9-4 17-12 15-2 8-9 9-11 6z" fill="{AQUA}"/>
<path d="M36 36c6 0 8 4 8 8M32 54c6-2 10 1 11 6M62 34c-6 1-8 5-8 9M66 52c-6-1-10 2-11 7" fill="none" stroke="{WHITE}" stroke-width="3" stroke-linecap="round"/>
<circle cx="70" cy="68" r="17" fill="{YELLOW}" stroke="{INK}" stroke-width="2"/>
<path d="M72 56l-10 14h7l-2 11 11-15h-7z" fill="{INK}"/>
""")


def kpi_heart():
    return _svg("0 0 96 96", f"""
<circle cx="48" cy="48" r="44" fill="{WHITE}" opacity="0.75"/>
<path d="M48 76C25 62 17 50 17 38a16 16 0 0 1 31-6 16 16 0 0 1 31 6c0 12-8 24-31 38z" fill="{LEAF}"/>
<polyline points="17,48 34,48 40,36 49,62 56,44 61,48 79,48" fill="none" stroke="{WHITE}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
""")


def kpi_features():
    return _svg("0 0 96 96", f"""
<circle cx="48" cy="48" r="44" fill="#EAF6F4"/>
<g stroke="{AQUA}" stroke-width="6" stroke-linecap="round"><path d="M22 30h52M22 48h52M22 66h52"/></g>
<circle cx="60" cy="30" r="9" fill="{TEAL}"/><circle cx="34" cy="48" r="9" fill="{LEAF}"/><circle cx="52" cy="66" r="9" fill="{TEAL}"/>
""")


def kpi_gauge(fraction=0.5):
    fraction = max(0.0, min(1.0, float(fraction)))
    arc = 100.5 * fraction
    return _svg("0 0 96 96", f"""
<circle cx="48" cy="48" r="44" fill="{WHITE}" opacity="0.8"/>
<path d="M16 60a32 32 0 0 1 64 0" fill="none" stroke="{AQUA}" stroke-width="10" stroke-linecap="round"/>
<path d="M16 60a32 32 0 0 1 64 0" fill="none" stroke="{TEAL}" stroke-width="10" stroke-linecap="round" stroke-dasharray="{arc:.1f} 200"/>
<circle cx="48" cy="60" r="6" fill="{INK}"/>
<rect x="30" y="70" width="36" height="6" rx="3" fill="{MINT}"/>
""")


def mini_ring(fraction, label):
    fraction = max(0.0, min(1.0, float(fraction)))
    length = 150.8 * fraction
    return _svg("0 0 170 66", f"""
<rect width="170" height="66" rx="14" fill="{WHITE}"/>
<circle cx="35" cy="33" r="24" fill="none" stroke="{AQUA}" stroke-width="8"/>
<circle cx="35" cy="33" r="24" fill="none" stroke="{YELLOW}" stroke-width="8" stroke-dasharray="{length:.1f} 151" transform="rotate(-90 35 33)"/>
<text x="70" y="30" font-family="Inter,Arial" font-size="18" font-weight="700" fill="{INK}">{fraction * 100:.1f}%</text>
<text x="70" y="47" font-family="Inter,Arial" font-size="10" fill="{INK}">{label}</text>
""")

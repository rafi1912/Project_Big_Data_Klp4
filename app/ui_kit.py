"""Komponen tampilan BotRadar: token desain dari pitch deck, format angka Indonesia, header halaman,
kartu KPI, callout, badge level risiko, tabel berlabel manusia, dan satu template Plotly.

Modul ini tidak membaca MongoDB (itu tugas dash_data.py), sehingga fungsi format dan labelnya bisa diuji
tanpa database. Token warna tercatat juga di DESIGN.md dan .streamlit/config.toml.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
STATIC = APP_DIR / "static"
BRAND = "BotRadar"


def tab_title(page_title: str | None = None) -> str:
    """Judul tab browser: 'Level Risiko · BotRadar'; tanpa halaman cukup 'BotRadar'."""
    return f"{page_title} · {BRAND}" if page_title else BRAND

# ---------------------------------------------------------------- token (pitch deck Figma)
PRIMARY = "#1E5BD8"
INK = "#16181D"
MUTED = "#5C6066"
BORDER = "#D9DCE2"
HAIRLINE = "#F1F3F6"
PANEL = "#EEF3FD"
CHART_2 = "#8EADF0"           # seri kedua grafik
CHART_3 = "#A9AFBA"           # seri ketiga / pembanding netral
SUCCESS_BG, SUCCESS = "#E8F3EA", "#17602B"
DANGER_BG, DANGER = "#FDECEA", "#B42318"
CAUTION_BG, CAUTION = "#FDF3DC", "#7A4D00"   # pasangan kuning (theme yellowBackgroundColor / yellowTextColor)
FONT = "Manrope, sans-serif"

# Warna level risiko diambil dari slide 12 deck (tangga level risiko). Teks di atas warna ini selalu INK:
# kontrasnya >= 5,1:1 untuk semua level (putih di atas hijau L0 hanya 3,4:1, gagal AA).
LEVEL_COLOR = {"0": "#2E9E5B", "1": "#E9B949", "2": "#E8772E", "3": "#EDABAB", "4": "#D29999", "NA": "#A9AFBA"}
LEVEL_ORDER = ["0", "1", "2", "3", "4", "NA"]
# Nama level sama persis dengan synthesis.LEVELS (dicek tests/test_ui_kit.py); dipakai bila koleksi
# risk_level_definitions belum dimuat.
LEVEL_NAME = {"0": "Tidak ada indikasi", "1": "Indikasi lemah - pantau",
              "2": "Indikasi kuat tingkat akun - prioritas tinjauan manusia", "3": "Dugaan koordinasi antar-akun",
              "4": "Amplifikasi terkoordinasi", "NA": "Tidak dapat dinilai"}

# ---------------------------------------------------------------- format angka Indonesia
MINUS = "−"


def _missing(x) -> bool:
    if x is None:
        return True
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def text(x, default: str = "—") -> str:
    """Nilai teks dari MongoDB/pandas; None dan NaN menjadi `default`."""
    return default if _missing(x) or str(x) == "" else str(x)


def _id_separators(s: str) -> str:
    """'1,234.5' (format Python) -> '1.234,5' (format Indonesia); tanda minus tipografis."""
    return s.translate(str.maketrans({",": ".", ".": ",", "-": MINUS}))


def fmt_int(x) -> str:
    """Bilangan bulat dengan titik ribuan: 37438 -> '37.438'. Nilai kosong -> '—'."""
    if _missing(x):
        return "—"
    return _id_separators(f"{int(round(float(x))):,}")


def fmt_dec(x, digits: int = 3) -> str:
    """Desimal dengan koma: 0.8538 -> '0,854' (digits=3). Ribuan memakai titik."""
    if _missing(x):
        return "—"
    return _id_separators(f"{float(x):,.{digits}f}")


def fmt_pct(x, digits: int = 1, *, already_percent: bool = False) -> str:
    """Persen dengan koma desimal: 0.8538 -> '85,4%'. already_percent=True untuk nilai 0–100."""
    if _missing(x):
        return "—"
    v = float(x) if already_percent else float(x) * 100
    return _id_separators(f"{v:,.{digits}f}") + "%"


def fmt_num(x, digits: int = 3) -> str:
    """Angka statistik tanpa nol desimal yang tidak perlu: 1131.0 -> '1.131', 0.6234 -> '0,623'.
    Tidak ambigu dalam format Indonesia: titik selalu ribuan, koma selalu desimal."""
    s = fmt_dec(x, digits)
    return s.rstrip("0").rstrip(",") if "," in s else s


def fmt_signed(x, digits: int = 3) -> str:
    """Selisih bertanda: 0.012 -> '+0,012', -0.003 -> '−0,003'."""
    if _missing(x):
        return "—"
    return ("+" if float(x) >= 0 else "") + fmt_dec(x, digits)


def fmt_datetime(x) -> str:
    """Waktu ISO tanpa mikrodetik: '2026-11-05 07:41:40'."""
    if _missing(x):
        return "—"
    return pd.Timestamp(x).strftime("%Y-%m-%d %H:%M:%S")


def fmt_bool(x) -> str:
    if _missing(x):
        return "—"
    return "ya" if bool(x) else "tidak"


FORMATTERS = {
    "int": fmt_int, "dt": fmt_datetime, "bool": fmt_bool, "num3": fmt_num,
    "dec2": lambda v: fmt_dec(v, 2), "dec3": fmt_dec, "dec4": lambda v: fmt_dec(v, 4),
    "pct1": fmt_pct, "pct2": lambda v: fmt_pct(v, 2), "pctv": lambda v: fmt_pct(v, 2, already_percent=True),
}

# ---------------------------------------------------------------- nama manusia untuk kunci data
PIPELINE_NAME = {"twitter_bot_detection": "Twitter Bot Detection", "twitter_human_bots": "Twitter Human-Bots",
                 "instagram_fake_spammer": "Instagram Fake/Spammer", "facebook_spam": "Facebook Spam"}
ANALYSIS_NAME = {"twitter_real": "X (Twitter Human-Bots)", "twitter_synthetic": "X sintetis (Faker)",
                 "instagram": "Instagram", "facebook": "Facebook", "tiktok": "TikTok",
                 "twitter_bot_detection_demo": "X sintetis (demo)"}
PLATFORM_NAME = {"twitter": "X / Twitter", "instagram": "Instagram", "facebook": "Facebook", "tiktok": "TikTok"}
# peran dataset (koleksi `datasets`, docs/adr/0001–0002, 0008) -> (label, warna badge markdown)
ROLE = {"primary_result": ("Hasil utama", "blue"),
        "supporting_small_sample": ("Sampel kecil pendukung", "gray"),
        "cautionary_artefact": ("Artefak · kasus peringatan", "red"),
        "negative_control": ("Kontrol negatif", "yellow"),
        "unlabelled_indicators": ("Tanpa label · indikator saja", "gray"),
        "demo_synthetic": ("Demo sintetis", "yellow")}
# Peran yang angkanya tidak boleh tampil sebagai pencapaian (biru/hijau), apa pun vonis otomatisnya.
CAUTION_ROLES = {"cautionary_artefact", "negative_control", "demo_synthetic"}
# account_scores.suggested_action (synthesis.ACTION) -> terjemahan tindakan di risk_level_definitions
ACTION_NAME = {"none": "Tidak diantrekan", "monitor": "Pantau / sampel QA; tinjau bila kapasitas ada",
               "human_review": "Tinjauan manusia, tanpa sanksi otomatis",
               "none_not_assessable": "Tidak ada; jangan disebut 'bersih'"}
# risk_level_definitions.suggested_action (kalimat Inggris di synthesis.LEVELS) -> terjemahan per kode level
LEVEL_ACTION_NAME = {"0": "tidak masuk antrean",
                     "1": "pantau / sampel untuk QA; tinjau hanya bila kapasitas ada",
                     "2": "antrean tinjauan manusia, urut menurut skor; tidak pernah sanksi otomatis",
                     "3": "eskalasi ke analis investigasi (tetap manusia)",
                     "4": "eskalasi sebagai investigasi kampanye (tetap manusia)",
                     "NA": "tidak ada tindakan, dan jangan dilaporkan sebagai 'bersih'"}


def level_action(code, raw=None) -> str:
    """Tindakan untuk satu level dalam bahasa Indonesia; kode yang tidak dikenal memakai teks aslinya."""
    return LEVEL_ACTION_NAME.get(level_code(code), text(raw))


TIKTOK_TIER = {"priority_review": "Prioritas tinjauan", "secondary_context": "Konteks sekunder",
               "weak_signal_only": "Sinyal lemah saja",
               "no_indicator_fired": "Tidak ada indikator menyala",
               "behaviour_not_assessable": "Perilaku tidak dapat dinilai"}
EVIDENCE_NAME = {"per_post_timestamps": "Waktu unggah per postingan", "per_post_content": "Konten per postingan",
                 "interaction_or_follow_graph": "Graf interaksi / mengikuti",
                 "cross_account_target_bursts": "Lonjakan target lintas akun",
                 "shared_infrastructure": "Infrastruktur bersama"}
EVIDENCE_STATUS = {"absent": "tidak ada", "partial": "sebagian", "present": "ada"}
MODEL_NAME = {"random_forest": "Random Forest", "logistic_regression": "Logistic Regression",
              "RandomForest": "Random Forest", "LogisticRegression": "Logistic Regression",
              "GBT": "Gradient-Boosted Trees"}


def humanize(key) -> str:
    """Cadangan untuk kunci snake_case yang belum punya label: 'share_of_all_x' -> 'Share of all x'."""
    s = str(key).replace("__", " ").replace("_", " ").strip()
    return s[:1].upper() + s[1:]


def feature_label(name) -> str:
    """Nama fitur untuk grafik: akhiran tahap Spark ML (`__i` Imputer, `__x` StringIndexer, `__o` OneHotEncoder,
    lihat src/pipeline/train.py) dibuang, garis bawah jadi spasi: 'tweet_words__i' -> 'tweet words'."""
    base, _, rest = str(name).partition("__")
    extra = rest[1:].strip("_") if rest[:1] in ("i", "o", "x") else rest
    return base.replace("_", " ") + (f" = {extra}" if extra else "")


def pipeline_name(key: str) -> str:
    return PIPELINE_NAME.get(key, humanize(key))


def analysis_name(key: str) -> str:
    return ANALYSIS_NAME.get(key, humanize(key))


def role_badge(role: str | None) -> str:
    """Badge markdown untuk peran dataset, mis. ':red-badge[Artefak · kasus peringatan]'."""
    if not role:
        return ""
    label, color = ROLE.get(role, (humanize(role), "gray"))
    return f":{color}-badge[{label}]"


def level_code(value) -> str:
    """Kode level dalam bentuk teks ('0'…'4' atau 'NA'), apa pun tipe aslinya."""
    if _missing(value):
        return "NA"
    s = str(value)
    return s[:-2] if s.endswith(".0") else s


def level_label(code, name: str | None = None) -> str:
    """'2 · Indikasi kuat …' — nomor dan nama selalu tampil bersama, jadi warna tidak berdiri sendiri."""
    c = level_code(code)
    return f"{c} · {name or LEVEL_NAME.get(c, c)}"


# ---------------------------------------------------------------- urutan antrean tanpa skor model
# Tier review TikTok dari yang paling mendesak, mengikuti urutan aturan tier() di src/analysis/tiktok_pipeline.py.
TIKTOK_TIER_ORDER = ["priority_review", "secondary_context", "weak_signal_only", "no_indicator_fired",
                     "behaviour_not_assessable"]


def level_rank(code) -> int:
    """Peringkat antrean untuk kode level: 4 > 3 > 2 > 1 > 0, lalu NA (-1) paling akhir.
    NA berarti tidak dapat dinilai: bukan Level 0, tetapi juga bukan prioritas. Mengurutkan kode sebagai teks
    menaruh 'NA' di atas '1' dan '2'."""
    c = level_code(code)
    return int(c) if c.isdigit() else -1


def tier_rank(tier) -> int:
    """Posisi tier TikTok di TIKTOK_TIER_ORDER (0 = paling mendesak); tier kosong atau tak dikenal paling akhir."""
    return TIKTOK_TIER_ORDER.index(tier) if tier in TIKTOK_TIER_ORDER else len(TIKTOK_TIER_ORDER)


def sort_unscored_queue(df: pd.DataFrame) -> pd.DataFrame:
    """Antrean tanpa skor model (mis. TikTok): level tertinggi dulu dengan NA terakhir, lalu tier dari yang paling
    mendesak. Urutan stabil: akun dengan level dan tier yang sama tetap pada urutan asalnya."""
    tiers = df["tiktok_review_tier"] if "tiktok_review_tier" in df.columns else pd.Series(None, index=df.index)
    key = pd.DataFrame({"level": df["risk_level_code"].map(level_rank).to_numpy(),
                        "tier": tiers.map(tier_rank).to_numpy()})
    order = key.sort_values(["level", "tier"], ascending=[False, True], kind="stable").index
    return df.iloc[order.to_numpy()]


# ---------------------------------------------------------------- CSS (hanya yang tidak bisa diatur tema)
CSS = f"""
<style>
::selection {{ background: #CBD9F7; color: {INK}; }}
/* callout insight bergaya deck: teks tinta, ikon dan frasa :blue[] tetap biru */
[data-testid="stAlertContentInfo"] [data-testid="stMarkdownContainer"] {{ color: {INK}; }}
.kl-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:.5rem; justify-content:space-between; }}
.kl-head__left {{ display:flex; flex-wrap:wrap; align-items:center; gap:.5rem; }}
.kl-chip {{ display:inline-flex; align-items:center; padding:.2rem .75rem; border:1.5px solid {PRIMARY};
  border-radius:999px; color:{PRIMARY}; font-weight:600; font-size:.875rem; line-height:1.4; }}
.kl-src {{ display:inline-flex; align-items:center; gap:.35rem; padding:.2rem .75rem; border:1px solid {BORDER};
  border-radius:999px; color:{MUTED}; font-size:.75rem; font-weight:600; letter-spacing:.04em; text-transform:uppercase; }}
.kl-src code {{ text-transform:none; letter-spacing:0; font-size:.75rem; color:{INK}; background:none; padding:0; }}
.kl-badge {{ display:inline-flex; align-items:center; padding:.15rem .6rem; border-radius:999px;
  font-size:.8125rem; font-weight:600; line-height:1.4; }}
.kl-sub {{ border-top:2px solid {PRIMARY}; padding-top:.75rem; }}
.kl-sub p {{ margin:0; color:{MUTED}; font-size:1rem; line-height:1.55; max-width:75ch; }}
.kl-sub strong {{ color:{INK}; font-weight:700; }}
.kl-sub code, .kl-row code {{ font-size:.85em; color:{INK}; background:{HAIRLINE}; padding:.05rem .3rem; border-radius:4px; }}
.kl-ico {{ font-family:"Material Symbols Rounded"; font-weight:400; font-style:normal; font-size:1.25rem;
  line-height:1; letter-spacing:normal; text-transform:none; white-space:nowrap; direction:ltr;
  -webkit-font-smoothing:antialiased; font-feature-settings:"liga"; user-select:none; }}
.kl-kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(10.5rem, 1fr)); gap:.875rem; }}
.kl-kpi {{ border:1px solid {BORDER}; border-radius:12px; padding:1rem 1.125rem 1.05rem; background:#FFFFFF;
  display:flex; flex-direction:column; min-width:0; }}
.kl-kpi--accent {{ border:1.5px solid {PRIMARY}; }}
.kl-kpi__icon {{ width:2.25rem; height:2.25rem; border-radius:8px; background:{PANEL}; color:{PRIMARY};
  display:flex; align-items:center; justify-content:center; margin-bottom:.9rem; }}
.kl-kpi__value {{ font-size:2rem; line-height:1.1; font-weight:800; color:{PRIMARY}; letter-spacing:-.02em;
  font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }}
.kl-kpi--muted .kl-kpi__value {{ color:{INK}; }}
.kl-kpi__label {{ margin-top:.4rem; font-weight:700; color:{INK}; font-size:.9375rem; line-height:1.35; }}
.kl-kpi__cap {{ margin-top:.3rem; color:{MUTED}; font-size:.8125rem; line-height:1.4; }}
.kl-kpi__cap--down {{ color:{DANGER}; font-weight:600; }}
.kl-kpi__cap--up {{ color:{SUCCESS}; font-weight:600; }}
.kl-lvl {{ flex:none; width:2.25rem; height:2.25rem; border-radius:8px; display:flex; align-items:center;
  justify-content:center; font-weight:800; color:{INK}; font-size:.9375rem; font-variant-numeric:tabular-nums; }}
.kl-list {{ list-style:none; margin:0; padding:0; border:1px solid {BORDER}; border-radius:12px; overflow:hidden; }}
.kl-row {{ display:flex; gap:1rem; align-items:flex-start; padding:.9rem 1.1rem; border-top:1px solid {HAIRLINE}; }}
.kl-row:first-child {{ border-top:none; }}
.kl-row--focus {{ background:{PANEL}; }}
.kl-row--dim .kl-row__title {{ color:{MUTED}; }}
.kl-row__body {{ flex:1; min-width:0; }}
.kl-row__title {{ font-weight:700; color:{INK}; line-height:1.4; }}
.kl-row__meta {{ color:{MUTED}; font-size:.875rem; line-height:1.5; margin-top:.15rem; }}
.kl-row__meta strong {{ color:{INK}; font-weight:600; }}
.kl-row__side {{ flex:none; display:flex; align-items:center; gap:.5rem; }}
.kl-rank {{ flex:none; width:1.75rem; height:1.75rem; border-radius:999px; background:{PRIMARY}; color:#FFFFFF;
  font-weight:700; font-size:.8125rem; display:flex; align-items:center; justify-content:center; margin-top:.1rem; }}
.kl-rank--dim {{ background:{CHART_3}; color:{INK}; }}
.kl-facts {{ display:flex; flex-wrap:wrap; gap:.25rem 1.25rem; margin-top:.35rem; font-size:.875rem; color:{MUTED}; }}
.kl-facts b {{ color:{INK}; font-weight:700; font-variant-numeric:tabular-nums; }}
.kl-quote {{ margin-top:.5rem; font-size:.875rem; line-height:1.55; color:{INK}; }}
.kl-quote span {{ color:{MUTED}; }}
.kl-charthead {{ background:{PANEL}; border-radius:8px; padding:.5rem .875rem; display:flex; flex-wrap:wrap;
  align-items:baseline; gap:.15rem .75rem; }}
.kl-charthead b {{ color:{PRIMARY}; font-weight:700; font-size:.9375rem; line-height:1.4; }}
.kl-charthead span {{ color:{MUTED}; font-size:.8125rem; line-height:1.4; }}
@media (max-width: 640px) {{
  .kl-kpi__value {{ font-size:1.6rem; }}
  .kl-row {{ flex-wrap:wrap; }}
  .kl-row__side {{ width:100%; padding-left:3.25rem; }}
}}
</style>
"""


def inject_css():
    st.html(CSS)


# ---------------------------------------------------------------- teks sebaris (subjudul, daftar)
def inline(text: str) -> str:
    """Escape HTML lalu dukung **tebal** dan `kode` — cukup untuk subjudul dan baris daftar."""
    s = html.escape(str(text), quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


def badge_html(label: str, color: str) -> str:
    fg, bg = {"red": (DANGER, DANGER_BG), "green": (SUCCESS, SUCCESS_BG), "blue": (PRIMARY, PANEL),
              "yellow": (CAUTION, CAUTION_BG), "gray": (MUTED, HAIRLINE)}.get(color, (MUTED, HAIRLINE))
    return f'<span class="kl-badge" style="color:{fg};background:{bg}">{html.escape(label)}</span>'


def role_badge_html(role: str | None) -> str:
    if not role:
        return ""
    label, color = ROLE.get(role, (humanize(role), "gray"))
    return badge_html(label, color)


# ---------------------------------------------------------------- header halaman (pola deck)
def page_header(chip: str, title: str, subtitle: str, *, source: str | None = None, role: str | None = None):
    """Chip seksi (+ badge peran dataset) dan sumber MongoDB, judul dengan satu frasa :blue[…], garis biru,
    lalu subjudul satu kalimat. Judul tetap st.title supaya terbaca sebagai h1 (dan oleh AppTest)."""
    right = (f'<span class="kl-src"><span class="kl-ico" aria-hidden="true" style="font-size:1rem">database'
             f'</span>MongoDB · <code>{html.escape(source)}</code></span>') if source else ""
    st.html(f'<div class="kl-head"><div class="kl-head__left"><span class="kl-chip">{html.escape(chip)}</span>'
            f'{role_badge_html(role)}</div>{right}</div>')
    st.title(title, anchor=False)
    st.html(f'<div class="kl-sub"><p>{inline(subtitle)}</p></div>')


# ---------------------------------------------------------------- kartu KPI
@dataclass
class KPI:
    icon: str                 # nama Material Symbols (font bawaan Streamlit, tanpa jaringan)
    value: str                # sudah diformat (fmt_*)
    label: str
    caption: str = ""
    tone: str = ""            # "" | "accent" | "muted"
    caption_tone: str = ""    # "" | "up" | "down"


def kpi_row(items: list[KPI]):
    cards = []
    for k in items:
        cls = f"kl-kpi kl-kpi--{k.tone}" if k.tone else "kl-kpi"
        cap_cls = f"kl-kpi__cap kl-kpi__cap--{k.caption_tone}" if k.caption_tone else "kl-kpi__cap"
        cap = f'<div class="{cap_cls}">{inline(k.caption)}</div>' if k.caption else ""
        cards.append(f'<div class="{cls}"><div class="kl-kpi__icon"><span class="kl-ico" aria-hidden="true">'
                     f'{html.escape(k.icon)}</span></div><div class="kl-kpi__value">{html.escape(k.value)}</div>'
                     f'<div class="kl-kpi__label">{inline(k.label)}</div>{cap}</div>')
    st.html(f'<div class="kl-kpis">{"".join(cards)}</div>')


# ---------------------------------------------------------------- callout (alert bawaan, diwarnai tema)
def insight(body: str):
    st.info(body, icon=":material/lightbulb:")


def caution(body: str):
    st.warning(body, icon=":material/warning:")


def danger(body: str):
    st.error(body, icon=":material/report:")


def good(body: str):
    st.success(body, icon=":material/check_circle:")


def verdict(text: str, role: str | None = None):
    """Vonis train.py ('LEMAH — …', 'WASPADA — …', 'WAJAR — …') sebagai callout berwarna; teks tidak diubah.
    Pada dataset artefak/kontrol negatif, vonis WAJAR tidak diberi warna sukses (hijau): train.py hanya melihat
    metrik, tidak tahu bahwa sinyalnya berasal dari susunan file. Teksnya tetap tampil apa adanya."""
    head, sep, rest = str(text).partition(" — ")
    body = f"**{head}** — {rest}" if sep else str(text)
    if head.startswith("LEMAH"):
        st.error(body, icon=":material/gpp_bad:")
    elif head.startswith("WASPADA"):
        st.warning(body, icon=":material/warning:")
    elif role in CAUTION_ROLES:
        st.info(f"Vonis otomatis `train.py`: {body}", icon=":material/info:")
    else:
        st.success(body, icon=":material/verified:")


def dataset_caution(role: str | None, note: str | None):
    """Peringatan peran dataset di halaman itu sendiri (bukan hanya di sidebar), dengan teks catatan apa adanya."""
    if role not in CAUTION_ROLES:
        return
    label = ROLE.get(role, (humanize(role),))[0]
    body = f"**{label}** — {note}" if note else f"**{label}**"
    (st.error if role == "cautionary_artefact" else st.warning)(body, icon=":material/report:")


# ---------------------------------------------------------------- tabel
@dataclass
class Col:
    label: str
    fmt: object = ""          # kunci FORMATTERS, "level", fungsi nilai -> teks, atau "" (teks apa adanya)
    help: str | None = None
    width: str | int | None = None  # "small" | "medium" | "large" | piksel


def level_cell_style(code) -> str:
    c = level_code(code)
    return f"background-color: {LEVEL_COLOR.get(c, CHART_3)}; color: {INK}; font-weight: 600"


def table(df: pd.DataFrame, columns: dict[str, Col], *, height: int | str = "auto", dim_rows=None,
          styles: dict | None = None):
    """st.dataframe dengan label kolom Indonesia, format angka Indonesia, dan sel level berwarna.
    Sel kosong ditulis '—' (placeholder Streamlit; display value Styler tidak dipakai untuk nilai kosong)."""
    sty, config = styled_table(df, columns, dim_rows=dim_rows, styles=styles)
    st.dataframe(sty, column_config=config, hide_index=True, width="stretch", height=height, placeholder="—")


def styled_table(df: pd.DataFrame, columns: dict[str, Col], *, dim_rows=None, styles: dict | None = None):
    """(pandas Styler, column_config) untuk table(); dipisah supaya bisa diuji tanpa Streamlit.

    Format dilakukan lewat pandas Styler: tampilan memakai teks Indonesia, sedangkan nilai di belakangnya tetap
    angka sehingga pengurutan kolom tetap benar. Kolom fmt="level" berisi kode level; teksnya diganti
    level_label() dan selnya diwarnai LEVEL_COLOR. dim_rows: urutan bool — baris True ditulis abu-abu.
    styles: {kolom: fungsi nilai -> CSS} untuk sel yang warnanya membawa arti (selalu bersama teksnya).
    """
    cols = [c for c in columns if c in df.columns]
    view = df[cols].reset_index(drop=True)
    # Satu panggilan Styler.format untuk semua kolom: panggilan berikutnya dengan dict akan mengembalikan
    # kolom yang tidak disebut ke format bawaan pandas (6 desimal).
    formatters, levels = {}, []
    for c in cols:
        f = columns[c].fmt
        if f == "level":
            levels.append(c)
            formatters[c] = level_label
        elif callable(f):
            formatters[c] = f
        else:
            formatters[c] = FORMATTERS.get(f, text)
    sty = view.style.format(formatters)
    for c in levels:
        sty = sty.map(level_cell_style, subset=[c])
    for c, fn in (styles or {}).items():
        if c in cols:
            sty = sty.map(fn, subset=[c])
    if dim_rows is not None:
        dim = pd.Series(list(dim_rows), dtype=bool)
        rest = [c for c in cols if c not in levels and c not in (styles or {})]   # sel bermakna tetap berwarna
        sty = sty.apply(lambda r: [f"background-color: {HAIRLINE}; color: {MUTED}" if dim.iloc[r.name] else ""
                                   for _ in r], axis=1, subset=rest)
    numeric = {"int", "dec2", "dec3", "dec4", "pct1", "pct2", "pctv", "num3"}
    config = {c: st.column_config.Column(columns[c].label, help=columns[c].help, width=columns[c].width,
                                         alignment="right" if columns[c].fmt in numeric else None)
              for c in cols}
    return sty, config


# ---------------------------------------------------------------- grafik (satu template Plotly)
_AXIS = dict(gridcolor=HAIRLINE, linecolor=BORDER, zerolinecolor=BORDER, tickcolor=BORDER,
             tickfont=dict(color=MUTED, size=12), title=dict(font=dict(color=MUTED, size=12)),
             automargin=True)
TEMPLATE = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=INK, size=13),
    title=dict(font=dict(family=FONT, color=INK, size=15, weight=700), x=0, xanchor="left", y=.98,
               yanchor="top", pad=dict(l=4)),
    colorway=[PRIMARY, CHART_2, CHART_3, MUTED, LEVEL_COLOR["1"]],
    paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    separators=",.",                       # koma desimal, titik ribuan
    xaxis=_AXIS, yaxis=_AXIS,
    legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", title=dict(text=""),
                font=dict(color=MUTED, size=12), bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=8, r=8, t=64, b=8),
    hoverlabel=dict(font=dict(family=FONT, size=12, color=INK), bgcolor="#FFFFFF", bordercolor=BORDER),
    bargap=.28,
))
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d", "toImage"]}


def chart(fig: go.Figure, *, height: int = 360, container=None):
    """Judul grafik digambar sebagai bilah panel bergaya deck di atas grafik (bukan judul Plotly), sehingga
    membungkus dengan rapi di layar sempit dan tidak bertabrakan dengan legenda."""
    title = fig.layout.title.text
    subtitle = fig.layout.title.subtitle.text if fig.layout.title.subtitle else None
    fig.update_layout(template=TEMPLATE, height=height, title=None, margin_t=8)
    target = container or st
    if title:
        sub = f"<span>{html.escape(subtitle)}</span>" if subtitle else ""
        target.html(f'<div class="kl-charthead"><b>{html.escape(title)}</b>{sub}</div>')
    target.plotly_chart(fig, theme=None, width="stretch", config=PLOTLY_CONFIG)


ID_MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def month_label(ym: str) -> str:
    """'2020-01' -> 'Jan 2020' (nama bulan Indonesia)."""
    y, m = str(ym).split("-")[:2]
    return f"{ID_MONTHS[int(m) - 1]} {y}"


# ---------------------------------------------------------------- navigasi (dipakai streamlit_app.py & test)
@dataclass(frozen=True)
class NavPage:
    title: str
    file: str                 # relatif terhadap app/
    url_path: str
    icon: str
    group: str


NAV = [
    NavPage("Arsitektur & Data Lake", "views/arsitektur.py", "arsitektur", ":material/account_tree:", "Sistem"),
    NavPage("Kualitas Data", "views/kualitas_data.py", "kualitas-data", ":material/fact_check:",
            "Pipeline per dataset"),
    NavPage("EDA", "views/eda.py", "eda", ":material/query_stats:", "Pipeline per dataset"),
    NavPage("Model & Evaluasi", "views/model_evaluasi.py", "model-evaluasi", ":material/model_training:",
            "Pipeline per dataset"),
    NavPage("Streaming (simulasi)", "views/streaming.py", "streaming", ":material/stream:", "Pipeline per dataset"),
    NavPage("Antrean Review Moderator", "views/antrean_moderator.py", "antrean-moderator", ":material/checklist:",
            "Moderasi & sintesis"),
    NavPage("Level Risiko", "views/level_risiko.py", "level-risiko", ":material/stacked_bar_chart:",
            "Moderasi & sintesis"),
    NavPage("Perbandingan Lintas Platform", "views/lintas_platform.py", "lintas-platform",
            ":material/compare_arrows:", "Moderasi & sintesis"),
]
PIPELINE_GROUP = "Pipeline per dataset"

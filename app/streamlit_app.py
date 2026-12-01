"""Dashboard Streamlit — BotRadar, sistem Big Data deteksi akun bot/spam media sosial (Kelompok 4).
Jalankan:  streamlit run app/streamlit_app.py

Dashboard HANYA membaca MongoDB (Spark -> MongoDB -> dashboard). Isinya ditulis oleh
src/pipeline/load_mongo.py (hasil ingest/process/train, dipanggil run_all.sh), src/pipeline/stream.py (skor streaming),
src/analysis/synthesis.py (level risiko & perbandingan lintas platform), atau scripts/seed_demo.py (demo).
Tidak ada cadangan berupa file: bila MongoDB tidak terjangkau, halaman berhenti dengan instruksi.
Database yang diisi seed_demo.py bertanda `meta`/`demo_seed`: setiap halaman lalu diawali banner "Mode demo".

File ini hanya kerangka: tema, koneksi, banner demo, navigasi berkelompok, dan pemilih dataset. Isi setiap
halaman ada di app/views/; komponen tampilan, ilustrasi, dan format angka Indonesia di app/ui_kit.py.
Judul <title> awal dan meta tag di HTML yang dikirim Streamlit diatur scripts/patch_streamlit_head.py.
"""
import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
for p in (ROOT / "src", APP):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import dash_data as dd  # noqa: E402
import ui_kit as ui  # noqa: E402

# Judul ini dipasang JavaScript Streamlit. HTML awal (dibaca pratinjau tautan/mesin pencari) berjudul "Streamlit"
# sampai scripts/patch_streamlit_head.py dijalankan di venv yang melayani situs, mis. ExecStartPre= di systemd.
st.set_page_config(page_title=ui.tab_title(), page_icon=str(ui.STATIC / "favicon.png"), layout="wide")
ui.inject_css()
st.logo(str(ui.STATIC / "botradar-logo.svg"), size="large", icon_image=str(ui.STATIC / "botradar-mark.svg"))

try:
    db = dd.connect()
except Exception as e:                    # noqa: BLE001 - pesan apa pun, tanggapannya sama
    ui.state_art("spot-goal-pipeline", offline=True)
    st.error(f"**MongoDB tidak dapat dihubungi** ({type(e).__name__}). Dashboard hanya membaca MongoDB "
             "dan tidak memakai file hasil sebagai cadangan. Nyalakan MongoDB dari root repo:\n\n"
             f"```bash\n{dd.START_CMD}\n```\n\nPastikan `.env` berisi user/password yang sama (lihat `.env.example`), "
             "lalu isi datanya: `python scripts/seed_demo.py` (demo tanpa Kaggle) atau jalur lengkap "
             "(`bash run_all.sh`, pipeline analisis, `python src/analysis/synthesis.py`).", icon=":material/cloud_off:")
    st.stop()

demo = dd.demo_marker()
if demo:                                  # banner di atas SETIAP halaman selama database berisi data demo
    when = demo.get("seeded_at")
    st.info("**Mode demo** — isi MongoDB ini berasal dari `scripts/seed_demo.py`"
            + (f" (diisi {when:%Y-%m-%d %H:%M} UTC)" if when else "")
            + ": hanya dataset **sintetis** `twitter_bot_detection` (username buatan Faker) dan **agregat hasil "
            "analisis tanpa identitas akun**.", icon=":material/science:")
    # Label expander sudah menyatakan peringatannya; isinya kalimat lengkap + perintah run lengkap.
    with st.expander("Data nyata belum tampil di mode demo · langkah run lengkap", icon=":material/terminal:"):
        st.markdown("Hasil batch dataset nyata, antrean moderator untuk akun nyata, dan skor streaming dataset lain "
                    "baru muncul setelah run lengkap: `python scripts/download_datasets.py` → `bash run_all.sh` → "
                    "pipeline analisis (`src/analysis/*_pipeline.py`) → `python src/analysis/synthesis.py` (lihat README).")

# ---------------------------------------------------------------- navigasi berkelompok
pages, groups = {}, {}
for n in ui.NAV:
    page = st.Page(APP / n.file, title=n.title, icon=n.icon, url_path=n.url_path, default=n is ui.NAV[0])
    pages[n.url_path] = page
    groups.setdefault(n.group, []).append(page)
current = st.navigation(groups)
st.set_page_config(page_title=ui.tab_title(current.title))      # tab: "Level Risiko · BotRadar"
on_pipeline_page = any(n.url_path == current.url_path and n.group == ui.PIPELINE_GROUP for n in ui.NAV)

# ---------------------------------------------------------------- pemilih dataset (hanya halaman pipeline)
if on_pipeline_page:
    ready = dd.pipeline_ready()
    info = dd.pipeline_info()
    if ready:
        roles = dd.roles_by_kaggle()
        kept = st.session_state.get("_dataset_kept")
        main = next((k for k in ready if roles.get(info.get(k, {}).get("kaggle", "")) == "primary_result"), None)
        start = kept if kept in ready else main if main else ready[0]   # hasil utama dulu, bukan urutan abjad
        st.sidebar.selectbox(
            "Dataset pipeline", ready, key=dd.DATASET_KEY, index=ready.index(start),
            format_func=ui.pipeline_name,
            help="Halaman Kualitas Data, EDA, Model & Evaluasi, dan Streaming menampilkan satu dataset pipeline "
                 "batch.")
        ds = st.session_state[dd.DATASET_KEY]
        st.session_state["_dataset_kept"] = ds          # tetap terpilih setelah membuka halaman lain
        role = roles.get(info.get(ds, {}).get("kaggle", ""))
        platform = info.get(ds, {}).get("platform")
        st.sidebar.markdown(" ".join(b for b in (f":gray-badge[{platform}]" if platform else "", ui.role_badge(role))
                                     if b))
        if info.get(ds, {}).get("note") and role not in ui.CAUTION_ROLES:   # peringatan tampil di halaman
            st.sidebar.caption(info[ds]["note"])
    else:
        st.session_state.pop(dd.DATASET_KEY, None)

    st.sidebar.divider()
st.sidebar.caption(f":material/database: Data dibaca dari MongoDB `{db.name}`  \n"
                   "Teknologi Big Data · SV IPB · Kelompok\u00a04")

current.run()

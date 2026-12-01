"""Akses MongoDB untuk dashboard (hanya membaca). Dipakai oleh streamlit_app.py dan setiap halaman di views/.

Tidak ada cadangan berupa file: bila MongoDB tidak terjangkau, streamlit_app.py berhenti dengan instruksi.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import common
import ui_kit as ui
from pipeline.load_mongo import DEMO_MARKER_ID, META_COLLECTION

START_CMD = "docker compose -f deploy/mongodb/docker-compose.yml --env-file .env up -d"
NO_PIPELINE = ("Belum ada hasil pipeline batch di MongoDB. Jalankan `bash run_all.sh` (memuat hasil ke MongoDB "
               "di langkah terakhir) atau `python scripts/seed_demo.py` untuk data demo.")
NO_SYNTHESIS = ("Belum ada hasil sintesis di MongoDB. Jalankan pipeline analisis lalu `python src/analysis/synthesis.py`, "
                "atau `python scripts/seed_demo.py` untuk data demo.")
DATASET_KEY = "dataset"          # session_state: dataset pipeline yang dipilih di sidebar


@st.cache_resource(show_spinner=False)
def connect():
    client, db = common.get_mongo(timeout_ms=2500)
    client.admin.command("ping")          # gagal di sini = MongoDB mati / kredensial salah
    return db


def find(coll, query=None, sort=None, limit=0) -> pd.DataFrame:
    cur = connect()[coll].find(query or {}, {"_id": 0})
    if sort:
        cur = cur.sort(sort)
    if limit:
        cur = cur.limit(limit)
    return pd.DataFrame(list(cur))


def one(coll, query):
    return connect()[coll].find_one(query, {"_id": 0})


def need(ok: bool, msg: str):
    """Keadaan kosong: jelaskan langkah yang mengisi data, lalu hentikan halaman."""
    if not ok:
        ui.state_art("spot-goal-pipeline")
        st.info(msg, icon=":material/inbox:")
        st.stop()


def demo_marker():
    return connect()[META_COLLECTION].find_one({"_id": DEMO_MARKER_ID})


def pipeline_info() -> dict:
    """Konfigurasi dataset pipeline batch (koleksi pipeline_datasets), per kunci dataset."""
    df = find("pipeline_datasets")
    return {r["dataset"]: r for r in df.to_dict("records")} if len(df) else {}


def pipeline_ready() -> list:
    return sorted(connect()["pipeline_dq"].distinct("dataset"))


def roles_by_kaggle() -> dict:
    """Peran dataset dari koleksi `datasets` (sintesis), dipetakan lewat slug Kaggle supaya dataset pipeline
    batch (mis. facebook_spam) mendapat badge peran yang sama dengan dataset analisis (facebook)."""
    out = {}
    for d in connect()["datasets"].find({}, {"_id": 0, "source": 1, "dataset_role": 1}):
        slug = str(d.get("source") or "").removeprefix("kaggle:").strip().split(" ")[0]
        if slug and d.get("dataset_role"):
            out[slug] = d["dataset_role"]
    return out


def roles_by_dataset() -> dict:
    """Peran dataset analisis (koleksi `datasets`), per kunci dataset (twitter_real, facebook, …)."""
    return {d["dataset"]: d.get("dataset_role") for d in connect()["datasets"].find({}, {"_id": 0, "dataset": 1,
                                                                                        "dataset_role": 1})}


def dataset_verdict(dataset) -> str | None:
    d = connect()["datasets"].find_one({"dataset": dataset}, {"_id": 0, "verdict": 1})
    return (d or {}).get("verdict")


def current_dataset():
    """(kunci dataset, konfigurasinya, peran) dari pilihan di sidebar; berhenti bila belum ada hasil pipeline."""
    ds = st.session_state.get(DATASET_KEY)
    need(ds is not None, NO_PIPELINE)
    cfg = pipeline_info().get(ds, {})
    role = roles_by_kaggle().get(cfg.get("kaggle", ""))
    return ds, cfg, role


def level_names() -> dict:
    """Nama level dari risk_level_definitions (kode -> name_id)."""
    return {d["code"]: d.get("name_id") for d in connect()["risk_level_definitions"].find({}, {"_id": 0})}

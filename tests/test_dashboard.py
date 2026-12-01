"""Setiap halaman dashboard dijalankan headless (streamlit AppTest) terhadap database demo.

Butuh MongoDB yang terjangkau (MONGO_URI, atau .env + compose); bila tidak ada, test dilewati.
CI menyediakan service container mongo:7.0. Memakai database sementara yang dihapus setelahnya,
jadi database lain di server yang sama tidak tersentuh.
"""
import importlib.util
import os
import re
import sys

import pytest

import common

pytest.importorskip("streamlit")
pytest.importorskip("scipy")
sys.path.insert(0, str(common.ROOT / "app"))
import ui_kit  # noqa: E402

APP = str(common.ROOT / "app" / "streamlit_app.py")
TEST_DB = "klp4_test_dashboard"
PAGES = {n.title: n.file for n in ui_kit.NAV}          # judul di navigasi -> file halaman (relatif ke app/)


def _seed_module():
    spec = importlib.util.spec_from_file_location("seed_demo", common.ROOT / "scripts" / "seed_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def demo_db():
    from pymongo import MongoClient

    with pytest.MonkeyPatch.context() as mp:
        for k, v in {k: v for k, v in os.environ.items() if k.startswith("MONGO")}.items():
            mp.setenv(k, v)                      # dipulihkan otomatis setelah modul selesai
        common.load_env()
        if not (os.environ.get("MONGO_URI") or os.environ.get("MONGO_INITDB_ROOT_USERNAME")):
            # tanpa konfigurasi eksplisit jangan menyentuh MongoDB apa pun yang kebetulan ada di 27017
            pytest.skip("MongoDB belum dikonfigurasi: set MONGO_URI atau isi .env (lihat .env.example)")
        mp.setenv("MONGO_DB", TEST_DB)
        client = MongoClient(common.mongo_uri(), serverSelectionTimeoutMS=1500)
        try:
            client[TEST_DB].list_collection_names()          # butuh autentikasi, bukan sekadar ping
        except Exception as e:
            pytest.skip(f"MongoDB tidak terjangkau/ditolak ({type(e).__name__}): cek MONGO_URI atau .env")
        client.drop_database(TEST_DB)
        counts = _seed_module().seed(client[TEST_DB])
        yield counts
        client.drop_database(TEST_DB)
        client.close()


def _run(page=None):
    """Jalankan app; `page` = judul halaman di navigasi (st.navigation), dibuka lewat file halamannya."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    if page:
        at.switch_page(PAGES[page]).run()     # ValueError bila halaman tidak terdaftar di st.navigation
    return at


def test_demo_seed_contains_every_dashboard_collection(demo_db):
    for coll in ("pipeline_dq", "pipeline_metrics", "pipeline_eda_sample", "stream_scores", "account_scores",
                 "risk_level_summary", "risk_level_definitions", "datasets", "concept_comparison", "model_metrics"):
        assert demo_db[coll] > 0, coll


def test_navigation_lists_all_pages(demo_db):
    assert list(PAGES) == ["Arsitektur & Data Lake", "Kualitas Data", "EDA", "Model & Evaluasi",
                           "Streaming (simulasi)", "Antrean Review Moderator", "Level Risiko",
                           "Perbandingan Lintas Platform"]
    at = _run()
    assert not at.exception
    assert at.title and "Arsitektur" in at.title[0].value               # halaman default


@pytest.mark.parametrize("page", list(PAGES))
def test_every_page_renders_from_mongodb(demo_db, page):
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert at.title and at.title[0].value
    assert not any("MongoDB tidak dapat dihubungi" in e.value for e in at.error)
    # database demo: banner "Mode demo" adalah elemen info pertama di setiap halaman
    assert at.info and at.info[0].value.startswith("**Mode demo**")
    assert "scripts/seed_demo.py" in at.info[0].value


def test_dataset_selector_only_on_pipeline_pages(demo_db):
    at = _run("Kualitas Data")
    assert [s.value for s in at.sidebar.selectbox] == ["twitter_bot_detection"]
    # dataset sintetis = kontrol negatif: peringatannya tampil di halaman, bukan hanya di sidebar
    assert any(w.value.startswith("**Kontrol negatif**") for w in at.warning)
    assert not _run("Level Risiko").sidebar.selectbox


def test_moderator_queue_threshold_and_evidence_gate(demo_db):
    at = _run("Antrean Review Moderator")
    # akun demo gagal evidence gate: semuanya NA (bukan Level 0) dan pesannya tetap tampil sebagai error
    assert at.multiselect[0].value == ["NA"]
    assert any("gagal evidence gate" in e.value and "bukan Level 0" in e.value for e in at.error)
    assert at.select_slider[0].value == 0.5
    at.select_slider[0].set_value(0.9).run()
    assert not at.exception and at.select_slider[0].value == 0.9


def test_unscored_queue_lists_level_1_before_na(demo_db):
    """Dataset tanpa skor model (bentuk TikTok): antrean diurutkan level tertinggi dulu, NA terakhir."""
    from pymongo import MongoClient

    db = MongoClient(common.mongo_uri(), serverSelectionTimeoutMS=1500)[TEST_DB]
    rows = [("NA", "weak_signal_only"), ("1", "secondary_context"), ("0", "no_indicator_fired"),
            ("NA", "behaviour_not_assessable"), ("1", "priority_review"), ("0", "weak_signal_only")]
    db["account_scores"].insert_many([
        {"account_uid": f"unscored_fixture_{i}", "dataset": "unscored_fixture", "platform": "tiktok",
         "dataset_role": "unlabelled_indicators", "source_ref": str(i), "label": None, "rf_p_inauthentic": None,
         "risk_level_code": code, "risk_level_basis": "indicator_rule", "suggested_action": "none",
         "tiktok_review_tier": tier} for i, (code, tier) in enumerate(rows)])
    try:
        at = _run("Antrean Review Moderator")
        at.selectbox(key="queue_dataset").set_value("unscored_fixture").run()
        assert not at.exception
        assert sorted(at.multiselect[0].value) == ["0", "1", "NA"]          # tanpa Level 2: semua level terpilih
        codes = at.dataframe[0].value["risk_level_code"].tolist()
        assert codes == ["1", "1", "0", "0", "NA", "NA"]
    finally:
        db["account_scores"].delete_many({"dataset": "unscored_fixture"})
        db.client.close()


def _row_total_messages(at):
    """Pesan info/success/warning yang menyebut total baris atau ambang jumlah baris (tidak ada lagi ambang)."""
    pattern = re.compile(r"Total baris|100[.,]?000|\bminimum\b", re.IGNORECASE)
    return [m.value for m in [*at.info, *at.success, *at.warning] if pattern.search(m.value)]


def test_architecture_page_has_no_row_minimum_in_demo_mode(demo_db):
    at = _run("Arsitektur & Data Lake")
    assert at.info and at.info[0].value.startswith("**Mode demo**")    # status demo tetap terlihat
    assert _row_total_messages(at) == []


def test_unreachable_mongodb_stops_with_start_command(demo_db, monkeypatch):
    monkeypatch.setenv("MONGO_URI", "mongodb://127.0.0.1:1/")
    at = _run()
    assert not at.exception
    assert len(at.error) == 1 and "docker compose -f deploy/mongodb/docker-compose.yml" in at.error[0].value
    assert not at.title                          # berhenti: tidak ada halaman yang digambar dari file


def test_full_load_removes_the_demo_banner(demo_db):
    """Pemuat run lengkap (load_mongo.py, dipanggil run_all.sh) menghapus penanda demo. Harus test terakhir:
    database sementara ini tidak lagi berstatus demo sesudahnya."""
    from pipeline import load_mongo
    from pymongo import MongoClient

    db = MongoClient(common.mongo_uri(), serverSelectionTimeoutMS=1500)[TEST_DB]
    assert db[load_mongo.META_COLLECTION].count_documents({"_id": load_mongo.DEMO_MARKER_ID}) == 1
    load_mongo.main("twitter_bot_detection")                       # pemuatan sungguhan, bukan simulasi
    assert db[load_mongo.META_COLLECTION].count_documents({}) == 0
    assert db["account_scores"].count_documents({"dataset_role": "demo_synthetic"}) == 0
    at = _run("Arsitektur & Data Lake")
    assert not at.exception
    assert not any("Mode demo" in i.value for i in at.info)
    assert _row_total_messages(at) == []
    db.client.close()

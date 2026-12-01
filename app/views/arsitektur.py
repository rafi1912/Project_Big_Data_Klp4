"""Halaman 1 — Arsitektur & Data Lake."""
import pandas as pd
import streamlit as st

import dash_data as dd
import ui_kit as ui

db = dd.connect()
info = dd.pipeline_info()

ui.hero()
ui.page_header("Sistem · Arsitektur", "Arsitektur sistem :blue[Big Data]",
               "Spark memproses (batch + streaming), **MongoDB menyajikan**. Dashboard ini hanya membaca MongoDB; "
               "tabel Power BI adalah ekspor CSV dari data yang sama.", source="pipeline_ingest_manifests")

# Diagram atas-ke-bawah pada ukuran aslinya (tidak diperkecil agar muat), di samping kartu angka. Lapisan diberi
# warna menurut perannya: sumber (abu), proses Spark (panel biru), penyimpanan (putih), lapisan penyajian MongoDB
# (biru penuh), konsumen (putih bergaris biru).
diagram, numbers = st.columns([1.05, 1], gap="large")
diagram.graphviz_chart(f"""
digraph G {{ rankdir=TB; bgcolor="transparent"; pad=0.05; nodesep=0.22; ranksep=0.26;
  node [shape=box, style="rounded,filled", fontname="Manrope", fontsize=13, margin="0.14,0.06", penwidth=1.3,
        color="{ui.BORDER}", fillcolor="#FFFFFF", fontcolor="{ui.INK}"];
  edge [color="{ui.CHART_3}", arrowsize=0.7, penwidth=1.2];
  src [label="Kaggle\\n(data/landing)", fillcolor="{ui.HAIRLINE}"];
  ing [label="Ingestion\\nSpark batch + manifest sha256", fillcolor="{ui.PANEL}", color="{ui.CHART_2}"];
  lake [label="Bronze / Silver / Gold\\nParquet"];
  ml  [label="Modeling\\nSpark MLlib", fillcolor="{ui.PANEL}", color="{ui.CHART_2}"];
  st_ [label="Streaming scoring\\nStructured Streaming", fillcolor="{ui.PANEL}", color="{ui.CHART_2}"];
  ana [label="Pipeline analisis per platform\\n+ sintesis level risiko (Spark)", fillcolor="{ui.PANEL}",
       color="{ui.CHART_2}"];
  mg  [label="MongoDB\\nlapisan penyajian", fillcolor="{ui.PRIMARY}", color="{ui.PRIMARY}", fontcolor="#FFFFFF"];
  ui  [label="Dashboard\\nStreamlit", color="{ui.PRIMARY}"];
  pbi [label="Ekspor Power BI\\n(CSV)", color="{ui.PRIMARY}"];
  src->ing->lake->ml->st_; src->ana; lake->mg; ml->mg; st_->mg; ana->mg; mg->ui; mg->pbi; }}
""")

with numbers:
    man = dd.find("pipeline_ingest_manifests")
    dd.need(len(man) > 0, dd.NO_PIPELINE)
    rows = [{"dataset": r["dataset"], "platform": info.get(r["dataset"], {}).get("platform"),
             "file": ", ".join(f["name"] for f in r["files"]), "baris": sum(f["rows"] for f in r["files"]),
             "kaggle": info.get(r["dataset"], {}).get("kaggle")} for r in man.to_dict("records")]
    t = pd.DataFrame(rows)
    t["nama"] = t["dataset"].map(ui.pipeline_name)
    collections = sorted(db.list_collection_names())
    ui.kpi_row([
        ui.KPI("inventory_2", ui.fmt_int(len(t)), "dataset di zona bronze", "satu entri manifest per dataset"),
        ui.KPI("table_rows", ui.fmt_int(t["baris"].sum()), "baris di zona bronze",
               "jumlah dari kolom Baris di tabel bawah", tone="accent"),
        ui.KPI("description", ui.fmt_int(sum(len(r["files"]) for r in man.to_dict("records"))), "file sumber",
               "tercatat dengan sha256"),
        ui.KPI("database", ui.fmt_int(len(collections)), "koleksi MongoDB", f"database `{db.name}`"),
    ])

st.subheader("Isi data lake (zona bronze)", anchor=False)
ui.table(t, {"nama": ui.Col("Dataset", width=180), "dataset": ui.Col("Kunci dataset", width=190),
             "platform": ui.Col("Platform", width=100), "file": ui.Col("File sumber", width=200),
             "baris": ui.Col("Baris", "int", width=90), "kaggle": ui.Col("Sumber Kaggle")})

with st.expander("Isi MongoDB · jumlah dokumen per koleksi", icon=":material/database:"):
    counts = pd.DataFrame([{"koleksi": c, "dokumen": db[c].estimated_document_count()} for c in collections])
    ui.table(counts, {"koleksi": ui.Col("Koleksi"), "dokumen": ui.Col("Dokumen", "int")})

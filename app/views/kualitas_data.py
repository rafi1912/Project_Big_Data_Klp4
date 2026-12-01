"""Halaman 2 — Kualitas Data (per dataset pipeline)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dash_data as dd
import ui_kit as ui

ds, cfg, role = dd.current_dataset()
dq = dd.one("pipeline_dq", {"dataset": ds})

ui.page_header("Pipeline · Kualitas data", f"Kualitas data · :blue[{ui.pipeline_name(ds)}]",
               "Dari file mentah (bronze) ke baris bersih (silver): duplikat dan baris tanpa label dibuang, "
               "nilai kosong diukur per kolom.", source="pipeline_dq", art="spot-data-stack", role=role)
ui.dataset_caution(role, cfg.get("note"))

ui.kpi_row([
    ui.KPI("table_rows", ui.fmt_int(dq["rows_raw"]), "baris mentah", "zona bronze"),
    ui.KPI("content_copy", ui.fmt_int(dq["duplicate_rows_removed"]), "duplikat dibuang", tone="muted"),
    ui.KPI("label_off", ui.fmt_int(dq["rows_without_label_removed"]), "tanpa label dibuang", tone="muted"),
    ui.KPI("check_circle", ui.fmt_int(dq["rows_clean"]), "baris bersih (silver)", "dipakai untuk pemodelan",
           tone="accent"),
])

left, right = st.columns(2, gap="large")
n0, n1 = dq["label_counts"].get("0", 0), dq["label_counts"].get("1", 0)
fig = go.Figure(go.Bar(x=["0 · bukan bot/spam", "1 · bot/spam"], y=[n0, n1], marker_color=[ui.CHART_3, ui.PRIMARY],
                       text=[ui.fmt_int(n0), ui.fmt_int(n1)], textposition="outside", cliponaxis=False,
                       hovertemplate="%{x}: %{y:,d} baris<extra></extra>"))
fig.update_layout(title="Distribusi label", yaxis_title="baris", yaxis_tickformat=",d", showlegend=False)
ui.chart(fig, container=left)

nulls = pd.Series(dq["null_pct_by_column"], dtype=float).sort_values()
nulls = nulls[nulls > 0]
with right:
    if len(nulls):
        fig = go.Figure(go.Bar(x=nulls.values, y=nulls.index, orientation="h", marker_color=ui.PRIMARY,
                               hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
        fig.update_layout(title="% nilai kosong per kolom", xaxis_title="% kosong", xaxis_ticksuffix="%")
        ui.chart(fig)
    else:
        ui.good("Tidak ada nilai kosong pada kolom fitur.")

raw = " · ".join(f"{k} = {ui.fmt_int(v)}" for k, v in dq["label_raw_values"].items())
st.markdown(f"**Kolom label:** `{dq['label_column']}` · **nilai asli label:** {raw} "
            "→ verifikasi pemetaan ke 0/1 sesuai dokumentasi dataset.")
if dq["leakage_suspects"]:
    ui.danger("Fitur dengan korelasi sangat tinggi terhadap label (dikeluarkan dari model): "
              + ", ".join(f"`{f}`" for f in dq["leakage_suspects"]))
else:
    ui.good("Tidak ada fitur dengan korelasi mencurigakan (|r| ≥ ambang) terhadap label.")
if dq["duplicate_record_ids"]:
    ui.caution(f"{ui.fmt_int(dq['duplicate_record_ids'])} ID rekaman berulang — pertimbangkan split per-akun.")

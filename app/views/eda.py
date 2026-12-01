"""Halaman 3 — EDA (per dataset pipeline)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import dash_data as dd
import ui_kit as ui

CLASS = {0: "bukan bot/spam", 1: "bot/spam"}
CLASS_COLOR = {"bukan bot/spam": ui.CHART_3, "bot/spam": ui.PRIMARY}

ds, cfg, role = dd.current_dataset()
dq = dd.one("pipeline_dq", {"dataset": ds})
ui.page_header("Pipeline · EDA", f"Eksplorasi data · :blue[{ui.pipeline_name(ds)}]",
               "Sebaran setiap fitur menurut kelas, korelasinya dengan label, dan jumlah rekaman per bulan.",
               source="pipeline_eda_sample", art="spot-goal-features", role=role)
ui.dataset_caution(role, cfg.get("note"))

sample = dd.find("pipeline_eda_sample", {"dataset": ds})
dd.need(len(sample) > 0, "Sampel EDA belum dimuat untuk dataset ini.")
feats = [f for f in dq["numeric_features"] if f in sample.columns]
f = st.columns([1, 2])[0].selectbox("Fitur", feats, format_func=ui.feature_label,
                                    help="Fitur numerik yang dipakai model; dua grafik di bawah mengikuti pilihan ini.")
sample["kelas"] = sample["label"].map(CLASS)
a, b = st.columns(2, gap="large")
fig = px.histogram(sample, x=f, color="kelas", barmode="overlay", opacity=.65, nbins=40,
                   color_discrete_map=CLASS_COLOR, category_orders={"kelas": list(CLASS.values())})
fig.update_layout(title=f"Distribusi {ui.feature_label(f)}", xaxis_title=ui.feature_label(f), yaxis_title="rekaman",
                  yaxis_tickformat=",d")
ui.chart(fig, container=a)
fig = px.box(sample, x="kelas", y=f, color="kelas", color_discrete_map=CLASS_COLOR,
             category_orders={"kelas": list(CLASS.values())})
fig.update_layout(title=f"Sebaran {ui.feature_label(f)} per kelas", xaxis_title="", yaxis_title=ui.feature_label(f),
                  showlegend=False)
ui.chart(fig, container=b)

corr = pd.Series(dq["corr_with_label"], dtype=float).dropna().sort_values()
fig = go.Figure(go.Bar(x=corr.values, y=[ui.feature_label(c) for c in corr.index], orientation="h",
                       marker_color=[ui.PRIMARY if v >= 0 else ui.CHART_2 for v in corr.values],
                       hovertemplate="%{y}: r = %{x:.4f}<extra></extra>"))
fig.update_layout(title="Korelasi tiap fitur dengan label", xaxis_title="r (Pearson)")
ui.chart(fig, height=max(280, 34 * len(corr) + 90))
st.caption("Korelasi mendekati 0 untuk semua fitur berarti fitur tidak membedakan kelas.")

fs = dd.find("pipeline_feature_stats", {"dataset": ds})
if len(fs):
    st.subheader("Statistik fitur per kelas", anchor=False)
    fs["kelas"] = fs["label"].map(lambda v: f"{v} · {CLASS.get(v, v)}")
    fs["fitur"] = fs["feature"].map(ui.feature_label)
    ui.table(fs, {"fitur": ui.Col("Fitur"), "kelas": ui.Col("Kelas"), "mean": ui.Col("Rata-rata", "num3"),
                  "std": ui.Col("Simpangan baku", "num3"), "median": ui.Col("Median", "num3"),
                  "min": ui.Col("Min", "num3"), "max": ui.Col("Maks", "num3")})

mc = dd.find("pipeline_monthly_counts", {"dataset": ds})
if len(mc):
    mc = mc.sort_values("month")
    mc["kelas"] = mc["label"].map(CLASS)
    mc["bulan"] = mc["month"].map(ui.month_label)
    fig = px.line(mc, x="bulan", y="count", color="kelas", color_discrete_map=CLASS_COLOR, markers=True,
                  category_orders={"kelas": list(CLASS.values())})
    fig.update_traces(hovertemplate="%{x}: %{y:,d} rekaman<extra></extra>", marker_size=5)
    fig.update_layout(title="Jumlah rekaman per bulan", xaxis_title="", yaxis_title="rekaman", yaxis_tickformat=",d",
                      xaxis_type="category", xaxis_dtick=6, xaxis_tickangle=0)
    ui.chart(fig)

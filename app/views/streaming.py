"""Halaman 5 — Streaming scoring (simulasi, per dataset pipeline)."""
import time

import plotly.graph_objects as go
import streamlit as st

import dash_data as dd
import ui_kit as ui

ds, cfg, role = dd.current_dataset()
ui.page_header("Pipeline · Streaming", f"Streaming scoring · :blue[{ui.pipeline_name(ds)}]",
               "Micro-batch akun (dari data uji, disimulasikan oleh `simulate_feed.py`) diberi skor oleh "
               "`stream.py` (Spark Structured Streaming) dan ditulis ke MongoDB `stream_scores`. "
               "Di produksi sumbernya Kafka.", source="stream_scores", art="spot-timeline", role=role)
ui.dataset_caution(role, cfg.get("note"))
s = dd.find("stream_scores", {"dataset": ds})
dd.need(len(s) > 0, "Belum ada skor streaming di MongoDB. Jalankan:\n\n```bash\npython src/pipeline/simulate_feed.py "
                    f"{ds} --reset --batches 5 --size 200 --interval 3 &\npython src/pipeline/stream.py {ds}\n```")
thr = cfg.get("alert_threshold", 0.8)

ui.kpi_row([
    ui.KPI("person_search", ui.fmt_int(len(s)), "akun diberi skor"),
    ui.KPI("view_week", ui.fmt_int(s["batch_id"].nunique()), "micro-batch"),
    ui.KPI("notifications", ui.fmt_int(s["alert"].sum()), f"alert (skor ≥ {ui.fmt_dec(thr, 1)})", tone="accent"),
    ui.KPI("speed", ui.fmt_dec(s["prob_bot"].mean()), "rata-rata skor bot"),
])

per = (s.groupby("batch_id").agg(akun=("record_id", "count"), alert=("alert", "sum"), skor=("prob_bot", "mean"))
       .reset_index())
per["alert_rate"] = per["alert"] / per["akun"]
a, b = st.columns(2, gap="large")
fig = go.Figure(go.Scatter(x=per["batch_id"], y=per["alert_rate"], mode="lines+markers",
                           line=dict(color=ui.PRIMARY, width=2.5), marker=dict(size=8),
                           customdata=per[["alert", "akun"]],
                           hovertemplate="batch %{x}: %{y:.1%} (%{customdata[0]:,d} dari %{customdata[1]:,d})"
                                         "<extra></extra>"))
fig.update_layout(title="Proporsi alert per micro-batch", xaxis_title="micro-batch", yaxis_tickformat=".0%",
                  xaxis_dtick=1, yaxis_range=[0, max(0.05, float(per["alert_rate"].max()) * 1.2)])
ui.chart(fig, container=a)
fig = go.Figure(go.Histogram(x=s["prob_bot"], xbins=dict(start=0, end=1, size=0.02), marker_color=ui.CHART_2,
                             hovertemplate="skor %{x}: %{y:,d} akun<extra></extra>"))
fig.add_vline(x=thr, line=dict(color=ui.PRIMARY, dash="dash", width=1.5),
              annotation=dict(text=f"ambang alert {ui.fmt_dec(thr, 1)}", font=dict(color=ui.PRIMARY, size=12)),
              annotation_position="top left")
fig.update_layout(title="Distribusi skor bot", xaxis_title="skor bot (prob_bot)", yaxis_title="akun",
                  xaxis_range=[0, 1], yaxis_tickformat=",d")
ui.chart(fig, container=b)

if "label" in s.columns and s["label"].notna().any() and s["alert"].sum() > 0:
    prec = s.loc[s.alert == 1, "label"].mean()
    ui.insight(f"Precision alert terhadap kunci jawaban simulasi: **{ui.fmt_dec(prec)}** "
               f"(base rate bot = {ui.fmt_dec(s['label'].mean())}). Jika ≈ base rate, alert tidak informatif.")

st.subheader("Alert terbaru", anchor=False)
alerts = s[s.alert == 1].sort_values("scored_at", ascending=False).head(50)
if alerts.empty:
    st.caption(f"Belum ada alert: tidak ada akun dengan skor ≥ {ui.fmt_dec(thr, 1)} di stream dataset ini.")
else:
    ui.table(alerts, {"scored_at": ui.Col("Waktu skor", "dt"), "batch_id": ui.Col("Micro-batch", "int", width="small"),
                      "record_id": ui.Col("ID rekaman"), "username_ref": ui.Col("Username (ref.)"),
                      "prob_bot": ui.Col("Skor bot", "dec3"), "label": ui.Col("Label simulasi", "int", width="small")})
if st.toggle("Perbarui otomatis tiap 5 detik"):
    time.sleep(5)
    st.rerun()

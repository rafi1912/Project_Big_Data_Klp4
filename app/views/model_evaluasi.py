"""Halaman 4 — Model & Evaluasi (per dataset pipeline)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import dash_data as dd
import ui_kit as ui

ds, cfg, role = dd.current_dataset()
ui.page_header("Pipeline · Model", f"Model & evaluasi · :blue[{ui.pipeline_name(ds)}]",
               "Model terbaik dipilih pada data validasi; kartu metrik di bawah dihitung pada data uji.",
               source="pipeline_metrics", art="spot-goal-classification", role=role)
ui.dataset_caution(role, cfg.get("note"))
mt = dd.one("pipeline_metrics", {"dataset": ds})
dd.need(mt is not None, "Model belum dilatih untuk dataset ini.")
ui.verdict(mt["verdict"], role)

t = mt["test"]
base = mt["baseline_majority_accuracy"]
lift = t["accuracy"] - base
# Angka biru = hasil yang bisa dipercaya. Vonis LEMAH (tanpa sinyal), WASPADA (curiga leakage), atau dataset
# artefak/kontrol negatif -> tinta.
trusted = str(mt["verdict"]).startswith("WAJAR") and role not in ui.CAUTION_ROLES
tone = "" if trusted else "muted"
ui.kpi_row([
    ui.KPI("insights", ui.fmt_dec(mt["test_auc"]), "ROC-AUC (uji)", "0,5 = tebakan acak",
           tone="accent" if trusted else "muted"),
    ui.KPI("target", ui.fmt_dec(t["accuracy"]), "Akurasi", f"{ui.fmt_signed(lift)} vs baseline",
           tone=tone, caption_tone=("up" if lift > 0 else "down") if trusted else ""),
    ui.KPI("filter_alt", ui.fmt_dec(t["precision_bot"]), "Precision bot", tone=tone),
    ui.KPI("search", ui.fmt_dec(t["recall_bot"]), "Recall bot", tone=tone),
    ui.KPI("balance", ui.fmt_dec(t["f1_bot"]), "F1 bot", tone=tone),
])
st.caption(f"Model terbaik (dipilih pada data validasi): **{ui.MODEL_NAME.get(mt['best_model'], mt['best_model'])}** · "
           f"train/val/uji = {ui.fmt_int(mt['n_train'])}/{ui.fmt_int(mt['n_val'])}/{ui.fmt_int(mt['n_test'])} · "
           f"baseline mayoritas = {ui.fmt_dec(base)}")

a, b = st.columns(2, gap="large")
z = [[t["tn"], t["fp"]], [t["fn"], t["tp"]]]
cm = go.Figure(go.Heatmap(z=z, x=["Prediksi: bukan", "Prediksi: bot"], y=["Aktual: bukan", "Aktual: bot"],
                          text=[[ui.fmt_int(v) for v in r] for r in z], texttemplate="%{text}",
                          textfont=dict(size=16, family=ui.FONT), colorscale=[[0, ui.PANEL], [1, ui.PRIMARY]],
                          showscale=False, xgap=3, ygap=3, hovertemplate="%{y} · %{x}: %{text}<extra></extra>"))
cm.update_layout(title="Confusion matrix (data uji)", yaxis_autorange="reversed")
cm.update_xaxes(showgrid=False)
cm.update_yaxes(showgrid=False)
ui.chart(cm, container=a)

roc = dd.find("pipeline_roc", {"dataset": ds})
fr = go.Figure(go.Scatter(x=roc.get("fpr"), y=roc.get("tpr"), mode="lines", name="model",
                          line=dict(color=ui.PRIMARY, width=2.5),
                          hovertemplate="FPR %{x:.3f} · TPR %{y:.3f}<extra></extra>"))
fr.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="tebakan acak",
                        line=dict(color=ui.CHART_3, dash="dash", width=1.5), hoverinfo="skip"))
fr.update_layout(title="Kurva ROC", xaxis_title="False positive rate", yaxis_title="True positive rate")
ui.chart(fr, container=b)

st.subheader("Perbandingan model", anchor=False)
models = pd.DataFrame(mt["models"]).T.rename_axis("model").reset_index()
models["nama"] = models["model"].map(lambda m: ui.MODEL_NAME.get(m, m) + (" · terpilih" if m == mt["best_model"]
                                                                          else ""))
ui.table(models, {"nama": ui.Col("Model"), "val_auc": ui.Col("ROC-AUC validasi", "dec4"),
                  "test_auc": ui.Col("ROC-AUC uji", "dec4")})

a, b = st.columns(2, gap="large")
imp = dd.find("pipeline_feature_importance", {"dataset": ds})
if len(imp):
    imp = imp.sort_values("importance")
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"].map(ui.feature_label), orientation="h",
                           marker_color=ui.PRIMARY, customdata=imp["feature"],
                           hovertemplate="%{y} (%{customdata}): %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Fitur paling berpengaruh", xaxis_title="importance")
    ui.chart(fig, container=a)
pr = dd.find("pipeline_test_predictions", {"dataset": ds})
if len(pr):
    pr["kelas"] = pr["label"].map({0: "bukan bot/spam", 1: "bot/spam"})
    fig = px.histogram(pr, x="prob_bot", color="kelas", barmode="overlay", opacity=.65, nbins=40,
                       color_discrete_map={"bukan bot/spam": ui.CHART_3, "bot/spam": ui.PRIMARY},
                       category_orders={"kelas": ["bukan bot/spam", "bot/spam"]})
    fig.update_layout(title="Skor bot di data uji per kelas", xaxis_title="skor bot (prob_bot)",
                      yaxis_title="akun", yaxis_tickformat=",d")
    ui.chart(fig, container=b)

with st.expander("Detail fitur & keterbatasan", icon=":material/info:"):
    def names(xs):
        return ", ".join(f"`{x}`" for x in xs) if xs else "—"
    st.markdown(f"- **Fitur numerik:** {names(mt['features_numeric'])}\n"
                f"- **Fitur kategorikal:** {names(mt['features_categorical'])}\n"
                f"- **Kolom dilewati (kardinalitas tinggi):** {names(mt['features_skipped'])}\n"
                f"- **Dikeluarkan (indikasi leakage):** {names(mt['leakage_excluded'])}")
    st.write("Skor model adalah sinyal bantu untuk review manusia, bukan dasar tunggal untuk menghukum akun.")

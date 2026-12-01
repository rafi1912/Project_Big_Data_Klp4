"""Halaman 8 — Perbandingan Lintas Platform."""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dash_data as dd
import ui_kit as ui

db = dd.connect()
meta = dd.find("datasets")
ui.page_header("Sintesis · Lintas platform", "Perbandingan :blue[lintas platform]",
               f"{len(meta)} dataset diurutkan menurut **bobot bukti**, bukan menurut akurasi.", source="datasets", art="spot-platforms")
dd.need(len(meta) > 0, dd.NO_SYNTHESIS)
ui.caution("**Bukan peringkat akurasi.** Mengurutkan platform menurut akurasi akan menaruh file Facebook yang "
           "tersusun per label di atas, dan X (satu-satunya dataset nyata yang besar) di bawah. Baris diurutkan "
           "menurut bobot bukti.")
if "evidential_weight_order" in meta.columns:
    meta = meta.sort_values("evidential_weight_order")
order = {d: i for i, d in enumerate(meta["dataset"])}
role_of = dict(zip(meta["dataset"], meta.get("dataset_role", pd.Series(dtype=str))))

mrows = []
for m in db["model_metrics"].find({"models": {"$exists": True}}, {"_id": 0}):
    for model, block in (m.get("models") or {}).items():
        met = (block or {}).get("metrics") or {}
        base = (met.get("baseline_majority_class") or {}).get("accuracy")
        mrows.append({"dataset": m["dataset"], "model": model, "accuracy": met.get("accuracy"),
                      "baseline_mayoritas": base, "balanced_accuracy": met.get("balanced_accuracy"),
                      "mcc": met.get("mcc"), "roc_auc": met.get("roc_auc"), "pr_auc": met.get("pr_auc")})

# ---------------------------------------------------------------- angka utama (hanya angka yang ada di halaman ini)
primary = next((r for r in meta.to_dict("records") if r.get("dataset_role") == "primary_result"), None)
kpis = [ui.KPI("stacks", ui.fmt_int(len(meta)), "dataset",
               f"{ui.fmt_int(meta['platform'].nunique())} platform · urut bobot bukti", tone="muted")]
if primary:
    short = ui.analysis_name(primary["dataset"]).split(" (")[0]
    kpis.append(ui.KPI("table_rows", ui.fmt_int(primary.get("n_rows")), f"baris {short}",
                       "satu-satunya dataset nyata yang besar"))
    rf = [r for r in mrows if r["dataset"] == primary["dataset"] and r["model"] == "random_forest"]
    if rf:
        kpis.append(ui.KPI("target", ui.fmt_pct(rf[0]["accuracy"], 2), f"akurasi Random Forest di {short}",
                           f"baseline mayoritas {ui.fmt_pct(rf[0]['baseline_mayoritas'], 2)}", tone="accent"))
        kpis.append(ui.KPI("insights", ui.fmt_dec(rf[0]["roc_auc"], 4), f"ROC-AUC di {short}",
                           f"PR-AUC {ui.fmt_dec(rf[0]['pr_auc'], 4)}"))
ui.kpi_row(kpis)

# ---------------------------------------------------------------- tangga bobot bukti
rows = []
for i, r in enumerate(meta.to_dict("records"), start=1):
    caution_row = r.get("dataset_role") == "cautionary_artefact"
    rate = r.get("positive_rate")
    facts = [f"<span><b>{ui.fmt_int(r.get('n_rows'))}</b> baris</span>",
             f"<span>proporsi positif <b>{ui.fmt_pct(rate, 2)}</b></span>",
             f"<span>konsep label: {html.escape(ui.text(r.get('label_concept')))}</span>"]
    platform = ui.text(r.get("platform"), "")
    if platform:
        facts.insert(0, f"<span>{html.escape(ui.PLATFORM_NAME.get(platform, platform))}</span>")
    rows.append(
        f'<li class="kl-row{" kl-row--dim" if caution_row else ""}">'
        f'<span class="kl-rank{" kl-rank--dim" if caution_row else ""}" aria-label="urutan bobot bukti {i}">{i}</span>'
        f'<span class="kl-row__art">{ui.illustration(ui.ROLE_ART.get(r.get("dataset_role"), "spot-platforms"))}</span>'
        f'<div class="kl-row__body"><div class="kl-row__title">{html.escape(ui.analysis_name(r["dataset"]))}</div>'
        f'<div class="kl-facts">{"".join(facts)}</div>'
        f'<div class="kl-quote">{html.escape(ui.text(r.get("verdict"), ""))}</div>'
        f'<div class="kl-quote"><span>Angka yang dikutip:</span> {html.escape(ui.text(r.get("number_to_quote")))}'
        f'</div></div><div class="kl-row__side">{ui.role_badge_html(r.get("dataset_role"))}</div></li>')
st.subheader("Dataset menurut bobot bukti", anchor=False)
st.html(f'<ol class="kl-list" aria-label="Dataset menurut bobot bukti">{"".join(rows)}</ol>')

# ---------------------------------------------------------------- metrik vs baseline
if mrows:
    st.subheader("Metrik data uji vs baseline kelas mayoritas", anchor=False)
    mt = pd.DataFrame(mrows)
    mt["_order"] = mt["dataset"].map(lambda d: order.get(d, 99))
    mt = mt.sort_values("_order", kind="stable")
    mt["nama"] = mt["dataset"].map(ui.analysis_name)
    mt["peran"] = mt["dataset"].map(lambda d: ui.ROLE.get(role_of.get(d), (ui.humanize(role_of.get(d) or "—"),))[0])
    mt["model_nama"] = mt["model"].map(lambda x: ui.MODEL_NAME.get(x, ui.humanize(x)))
    ui.table(mt, {"nama": ui.Col("Dataset", width=160), "peran": ui.Col("Peran", width=200),
                  "model_nama": ui.Col("Model", width=138), "accuracy": ui.Col("Akurasi", "pct2", width=78),
                  "baseline_mayoritas": ui.Col("Baseline", "pct2", "Akurasi baseline kelas mayoritas.", width=85),
                  "balanced_accuracy": ui.Col("Balanced acc.", "pct2", "Balanced accuracy.", width=105),
                  "mcc": ui.Col("MCC", "dec4", width=70), "roc_auc": ui.Col("ROC-AUC", "dec4", width=72),
                  "pr_auc": ui.Col("PR-AUC", "dec4", width=72)},
             dim_rows=mt["dataset"].map(lambda d: role_of.get(d) == "cautionary_artefact"),
             styles={"peran": lambda v: (f"background-color: {ui.DANGER_BG}; color: {ui.DANGER}; font-weight: 600"
                                         if v == ui.ROLE["cautionary_artefact"][0] else "")})
    st.caption("Baris berlatar abu-abu dengan peran merah: dataset artefak (kasus peringatan); akurasinya tidak "
               "dikutip sebagai kemampuan deteksi.")

# ---------------------------------------------------------------- arah indikator
cc = dd.find("concept_comparison")
if len(cc):
    st.subheader("Arah setiap indikator perilaku per dataset", anchor=False)
    cc = cc[cc["auc"].notna()].copy()
    cc["nama"] = cc["dataset"].map(ui.analysis_name)
    fig = go.Figure()
    palette = [ui.PRIMARY, ui.CHART_2, ui.CHART_3, ui.MUTED, ui.LEVEL_COLOR["1"]]
    names = sorted(cc["nama"].unique(), key=lambda n: min(order.get(d, 99) for d in cc.loc[cc["nama"] == n, "dataset"]))
    for i, name in enumerate(names):
        sub = cc[cc["nama"] == name]
        fig.add_trace(go.Scatter(
            x=sub["auc"], y=sub["indicator"].map(ui.feature_label), mode="markers", name=name,
            marker=dict(size=10, color=palette[i % len(palette)], line=dict(color="#FFFFFF", width=1)),
            error_x=dict(type="data", symmetric=False, array=sub["auc_ci95_high"] - sub["auc"],
                         arrayminus=sub["auc"] - sub["auc_ci95_low"], color=palette[i % len(palette)],
                         thickness=1.5, width=4),
            hovertemplate=name + " · %{y}: AUC %{x:.3f}<extra></extra>"))
    fig.add_vline(x=0.5, line=dict(color=ui.INK, dash="dash", width=1))
    fig.update_layout(title=dict(text="ROC-AUC univariat indikator", subtitle=dict(text="0,5 = tidak membedakan")),
                      xaxis_title="ROC-AUC", xaxis_range=[0, 1], scattermode="group")
    ui.chart(fig, height=140 + 34 * cc["indicator"].nunique())
    st.caption("AUC > 0,5: nilai tinggi lebih sering pada akun tidak autentik; < 0,5: sebaliknya. Arah hanya "
               "diklaim bila interval kepercayaan 95% tidak memuat 0,5.")

# ---------------------------------------------------------------- bukti koordinasi
ev = dd.find("coordination_evidence")
if len(ev):
    st.subheader("Bukti koordinasi yang tersedia (syarat Level 3–4)", anchor=False)
    pv = ev.pivot_table(index="evidence_type", columns="dataset", values="status", aggfunc="first").reset_index()
    ds_cols = sorted([c for c in pv.columns if c != "evidence_type"], key=lambda d: order.get(d, 99))
    pv["jenis"] = pv["evidence_type"].map(lambda e: ui.EVIDENCE_NAME.get(e, ui.humanize(e)))

    def status_style(v):
        return {"partial": f"background-color: {ui.CAUTION_BG}; color: {ui.CAUTION}; font-weight: 600",
                "present": f"background-color: {ui.SUCCESS_BG}; color: {ui.SUCCESS}; font-weight: 600"}.get(
            v, f"color: {ui.MUTED}")

    ui.table(pv, {"jenis": ui.Col("Jenis bukti", width="medium")}
             | {d: ui.Col(ui.analysis_name(d), lambda v: ui.EVIDENCE_STATUS.get(v, v) if isinstance(v, str) else "—")
                for d in ds_cols},
             styles={d: status_style for d in ds_cols})

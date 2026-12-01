"""Halaman 7 — Level Risiko 0–4."""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dash_data as dd
import ui_kit as ui

db = dd.connect()
ui.page_header("Risiko · Level", "Level risiko :blue[0–4]",
               "Nama level menggambarkan **kekuatan bukti dan tindakan yang pantas**, bukan vonis tentang pemilik "
               "akun. Ambang ditentukan dengan cross-fitting 2 bagian: setiap akun dinilai dengan ambang yang "
               "diturunkan dari bagian data lainnya.", source="risk_level_definitions", art="scene-review-queue")
defs = dd.find("risk_level_definitions", sort=[("code", 1)])
dd.need(len(defs) > 0, dd.NO_SYNTHESIS)
summ = dd.find("risk_level_summary")


def summary_row(dataset, kind, code):
    if not len(summ) or dataset is None:
        return None
    hit = summ[(summ["dataset"] == dataset) & (summ["kind"] == kind) & (summ["level_code"].astype(str) == code)]
    return hit.iloc[0] if len(hit) else None


# ---------------------------------------------------------------- angka utama (dari ringkasan di halaman ini)
roles = {d.get("dataset_role"): d["dataset"] for d in db["datasets"].find({}, {"_id": 0, "dataset": 1,
                                                                             "dataset_role": 1})}
main_ds, small_ds = roles.get("primary_result"), roles.get("supporting_small_sample")
l2, ge2 = summary_row(main_ds, "per_level", "2"), summary_row(main_ds, "cumulative", ">=2")
small_l2 = summary_row(small_ds, "per_level", "2")
kpis = []
if l2 is not None:
    short = ui.analysis_name(main_ds).split(" (")[0]
    kpis += [ui.KPI("verified", ui.fmt_pct(l2["precision_in_level"]), f"precision Level 2 di {short}",
                    f"IK 95%: {ui.fmt_pct(l2['precision_ci95_low'])}–{ui.fmt_pct(l2['precision_ci95_high'])}",
                    tone="accent"),
             ui.KPI("checklist", ui.fmt_int(l2["n_accounts"]), f"akun {short} di Level 2",
                    "masuk antrean tinjauan manusia")]
    if ge2 is not None and pd.notna(ge2.get("recall_at_or_above")):
        kpis.append(ui.KPI("search", ui.fmt_pct(ge2["recall_at_or_above"]),
                           f"akun tidak autentik {short} yang tertangkap di Level ≥ 2"))
if small_l2 is not None:
    kpis.append(ui.KPI("verified", ui.fmt_pct(small_l2["precision_in_level"]),
                       f"precision Level 2 di {ui.analysis_name(small_ds)}", ui.ROLE["supporting_small_sample"][0].lower(),
                       tone="muted"))
if kpis:
    ui.kpi_row(kpis)
defs["order"] = defs["code"].map(lambda c: ui.LEVEL_ORDER.index(c) if c in ui.LEVEL_ORDER else 99)
defs = defs.sort_values("order")
names_by_code = {str(r["code"]): r.get("name_id") for r in defs.to_dict("records")}

# ---------------------------------------------------------------- tangga level (pola slide 12 deck)
rows = []
for r in defs.to_dict("records"):
    c = str(r["code"])
    reachable = bool(r.get("reachable", True))
    cls = "kl-row" + (" kl-row--focus" if c == "2" else "") + ("" if reachable else " kl-row--dim")
    reach = "" if reachable else ui.badge_html("belum dapat dicapai", "gray")
    rows.append(f'<li class="{cls}">'
                f'<span class="kl-lvl" style="background:{ui.LEVEL_COLOR.get(c, ui.CHART_3)}">{html.escape(c)}</span>'
                f'<div class="kl-row__body"><div class="kl-row__title">{html.escape(ui.text(r.get("name_id"), c))}</div>'
                f'<div class="kl-row__meta">Dokumen konsep §13: '
                f'{html.escape(ui.text(r.get("name_concept_doc"), "tidak ada padanan"))} · Tindakan: '
                f'<strong>{html.escape(ui.level_action(c, r.get("suggested_action")))}</strong></div></div>'
                f'<div class="kl-row__side">{reach}</div></li>')
st.subheader("Tangga level risiko", anchor=False)
st.html(f'<ul class="kl-list" aria-label="Tangga level risiko">{"".join(rows)}</ul>')
ui.insight("Level 3 dan 4 membutuhkan bukti koordinasi/amplifikasi antar akun (waktu unggah, konten bersama, "
           "graf interaksi) yang tidak ada di dataset mana pun, sehingga **:blue[tidak pernah diberikan]**. "
           "NA = tidak dapat dinilai, **bukan Level 0**.")

# ---------------------------------------------------------------- distribusi dan precision per level
per = summ[summ["kind"] == "per_level"].copy() if len(summ) else summ
if len(per):
    per["level"] = per["level_code"].astype(str)
    per["nama"] = per["dataset"].map(ui.analysis_name)
    datasets = list(dict.fromkeys(per["nama"]))
    a, b = st.columns([1.15, 1], gap="large")
    # Panjang batang = porsi akun dalam dataset (ukuran dataset sangat berbeda: 7.474 vs ~700 akun), label =
    # jumlah akun. Segmen di bawah 7% tidak diberi label agar tidak bertumpuk; angkanya tetap ada di hover/tabel.
    fig = go.Figure()
    total = per.groupby("nama")["n_accounts"].transform("sum")
    per["share"] = per["n_accounts"] / total
    for code in [c for c in ui.LEVEL_ORDER if c in set(per["level"])]:
        sub = per[per["level"] == code].set_index("nama").reindex(datasets)
        fig.add_trace(go.Bar(
            y=datasets, x=sub["share"], orientation="h", name=ui.level_label(code, names_by_code.get(code)),
            marker=dict(color=ui.LEVEL_COLOR.get(code, ui.CHART_3), line=dict(color="#FFFFFF", width=1.5)),
            text=[ui.fmt_int(n) if pd.notna(sh) and sh >= .07 else "" for n, sh in zip(sub["n_accounts"], sub["share"])],
            textposition="inside", insidetextanchor="middle", textangle=0, textfont=dict(color=ui.INK, size=12),
            customdata=sub["n_accounts"],
            hovertemplate="%{y} · Level " + code + ": %{customdata:,d} akun (%{x:.1%})<extra></extra>"))
    fig.update_layout(title=dict(text="Jumlah akun per level (cross-fitted)",
                                 subtitle=dict(text="panjang batang = porsi akun dalam dataset · angka = jumlah akun",
                                               font=dict(color=ui.MUTED, size=12))),
                      barmode="stack", xaxis_tickformat=".0%", xaxis_range=[0, 1], yaxis_autorange="reversed",
                      legend=dict(traceorder="normal", y=-0.16, yanchor="top"), margin=dict(t=72, b=8))
    ui.chart(fig, height=190 + 52 * len(datasets), container=a)

    withp = per[per["precision_in_level"].notna()].copy()
    if len(withp):
        fig = go.Figure()
        palette = [ui.PRIMARY, ui.CHART_2, ui.CHART_3, ui.MUTED]
        for i, (name, sub) in enumerate(withp.groupby("nama", sort=False)):
            sub = sub.sort_values("level")
            fig.add_trace(go.Scatter(
                x=[f"Level {c}" for c in sub["level"]], y=sub["precision_in_level"], mode="markers", name=name,
                marker=dict(size=11, color=palette[i % len(palette)], line=dict(color="#FFFFFF", width=1)),
                error_y=dict(type="data", symmetric=False, array=sub["precision_ci95_high"] - sub["precision_in_level"],
                             arrayminus=sub["precision_in_level"] - sub["precision_ci95_low"],
                             color=palette[i % len(palette)], thickness=1.5, width=4),
                hovertemplate=name + " · %{x}: %{y:.1%}<extra></extra>"))
        fig.update_layout(title="Precision di setiap level (IK 95% Wilson)", yaxis_tickformat=".0%",
                          yaxis_range=[-0.03, 1.05], xaxis_type="category", scattermode="group",
                          legend=dict(y=-0.16, yanchor="top"), margin=dict(t=72, b=8))
        ui.chart(fig, height=190 + 52 * len(datasets), container=b)

    st.subheader("Ringkasan per level", anchor=False)
    ui.table(per, {"nama": ui.Col("Dataset"), "level_code": ui.Col("Level", "level", width="medium"),
                   "n_accounts": ui.Col("Akun", "int"), "volume_share": ui.Col("Porsi volume", "pct1"),
                   "n_inauthentic": ui.Col("Tidak autentik", "int"),
                   "precision_in_level": ui.Col("Precision", "pct1", "Porsi akun tidak autentik di level ini."),
                   "precision_ci95_low": ui.Col("IK 95% bawah", "pct1"),
                   "precision_ci95_high": ui.Col("IK 95% atas", "pct1"),
                   "t1_deployment": ui.Col("Ambang t1", "dec4", "Ambang Level 1 untuk penerapan."),
                   "t2_deployment": ui.Col("Ambang t2", "dec4", "Ambang Level 2 untuk penerapan.")})

other = summ[summ["kind"] != "per_level"].copy() if len(summ) else summ
if len(other):
    with st.expander("Kumulatif, tidak dapat dicapai, dan tidak dapat dinilai", icon=":material/table_view:"):
        other["nama"] = other["dataset"].map(ui.analysis_name)
        cols = {"nama": ui.Col("Dataset"), "kind": ui.Col("Jenis"), "level_code": ui.Col("Level"),
                "n_accounts": ui.Col("Akun", "int"), "volume_share": ui.Col("Porsi volume", "pct1"),
                "n_inauthentic": ui.Col("Tidak autentik", "int"), "n_authentic": ui.Col("Autentik", "int"),
                "precision_in_level": ui.Col("Precision", "pct1"),
                "precision_ci95_low": ui.Col("IK 95% bawah", "pct1"),
                "precision_ci95_high": ui.Col("IK 95% atas", "pct1"),
                "recall_at_or_above": ui.Col("Recall pada level ini ke atas", "pct1"),
                "share_of_all_inauthentic": ui.Col("Porsi dari semua tidak autentik", "pct1"),
                "share_of_all_authentic": ui.Col("Porsi dari semua autentik", "pct1"),
                "t1_deployment": ui.Col("Ambang t1", "dec4"), "t2_deployment": ui.Col("Ambang t2", "dec4")}
        cols |= {c: ui.Col(ui.humanize(c)) for c in other.columns if c not in cols and c != "dataset"}
        ui.table(other, cols)

agg = list(db["account_scores"].aggregate([
    {"$group": {"_id": {"dataset": "$dataset", "level": "$risk_level_code"}, "n": {"$sum": 1}}}]))
if agg:
    st.subheader("Hitungan langsung dari account_scores", anchor=False)
    st.caption("Agregasi `$group` di MongoDB atas koleksi `account_scores`, per dataset dan level.")
    t = pd.DataFrame([{"dataset": a["_id"]["dataset"], "level": a["_id"]["level"], "akun": a["n"]} for a in agg])
    pv = t.pivot_table(index="dataset", columns="level", values="akun", fill_value=0)
    levels = [c for c in ui.LEVEL_ORDER if c in pv.columns] + [c for c in pv.columns if c not in ui.LEVEL_ORDER]
    pv = pv[levels].reset_index()
    pv["nama"] = pv["dataset"].map(ui.analysis_name)
    ui.table(pv, {"nama": ui.Col("Dataset")} | {c: ui.Col(ui.level_label(c), "int") for c in levels})

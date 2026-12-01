"""Halaman 6 — Antrean Review Moderator."""
import streamlit as st

import dash_data as dd
import ui_kit as ui

db = dd.connect()
ui.page_header("Moderasi · Antrean", "Antrean review :blue[moderator]",
               "Akun diurutkan menurut skor model (atau level dan tier indikator bila tidak ada skor) supaya "
               "moderator tahu **akun mana yang ditinjau lebih dulu**.", source="account_scores", art="spot-human-in-loop")
ui.caution("Skor dan level adalah **sinyal bantu** untuk memprioritaskan pemeriksaan manusia — bukan dasar "
           "tunggal untuk menghapus atau menghukum akun. Tidak ada aksi otomatis.")
sets = sorted(db["account_scores"].distinct("dataset"))
dd.need(bool(sets), dd.NO_SYNTHESIS)
names = dd.level_names()

with st.container(border=True):
    f1, f2, f3 = st.columns([1, 2.1, .75], gap="medium")
    roles = dd.roles_by_dataset()
    main = next((s for s in sets if roles.get(s) == "primary_result"), None)   # hasil utama dulu, bukan abjad
    d = f1.selectbox("Dataset", sets, key="queue_dataset", format_func=ui.analysis_name,
                     index=sets.index(main) if main else 0)
    codes = sorted(db["account_scores"].distinct("risk_level_code", {"dataset": d}),
                   key=lambda c: ui.LEVEL_ORDER.index(c) if c in ui.LEVEL_ORDER else 99)
    default = [c for c in ("2",) if c in codes] or codes
    pick = f2.multiselect("Level risiko", codes, default=default,
                          format_func=lambda c: ui.level_label(c, names.get(c)))
    top = int(f3.number_input("Tampilkan N akun teratas", 5, 500, 25))

acc = dd.find("account_scores", {"dataset": d})
gate_failed = acc["risk_level_basis"].eq("evidence_gate_failed_no_signal").any()
role = roles.get(d) or (acc["dataset_role"].iloc[0] if "dataset_role" in acc.columns and len(acc) else None)
caution_role = role in ui.CAUTION_ROLES
if role == "cautionary_artefact":
    ui.dataset_caution(role, dd.dataset_verdict(d))
not_trusted = gate_failed or caution_role
scored = acc["rf_p_inauthentic"].notna().any()
labelled = acc["label"].notna()
if scored:
    steps = [round(i / 100, 2) for i in range(101)]
    thr = st.select_slider("Ambang skor model (untuk menilai precision)", steps, value=0.5,
                           format_func=lambda v: ui.fmt_dec(v, 2))
    lab = acc[labelled]
    sel = lab[lab["rf_p_inauthentic"] >= thr]
    prec = sel["label"].mean() if len(sel) else None
    base = lab["label"].mean() if len(lab) else None
    ui.kpi_row([
        ui.KPI("checklist", ui.fmt_int(acc["risk_level_code"].isin(pick).sum()), "akun di level terpilih",
               tone="muted" if not_trusted else ""),
        ui.KPI("label", ui.fmt_int(len(sel)), "akun berlabel di atas ambang", f"ambang skor {ui.fmt_dec(thr, 2)}",
               tone="muted" if not_trusted else ""),
        # gagal evidence gate atau dataset artefak: precision-nya tidak diberi warna "hasil"
        ui.KPI("verified", ui.fmt_dec(prec) if prec is not None else "—", "precision pada ambang ini",
               tone="muted" if not_trusted else "accent"),
        ui.KPI("casino", ui.fmt_dec(base) if base is not None else "—", "base rate (acak)",
               "precision bila akun dipilih acak", tone="muted"),
    ])
    st.caption("Precision dan base rate dihitung dari label evaluasi (hanya untuk menilai antrean). Bila "
               "precision ≈ base rate, antrean tidak lebih baik daripada memilih akun secara acak. Label tidak "
               "ditampilkan di tabel operasional.")
else:
    st.caption("Dataset ini tidak berlabel dan tidak punya skor model: urutan memakai level (tertinggi dulu, NA "
               "terakhir) dan tier indikator.")

q = acc[acc["risk_level_code"].isin(pick)]
if scored:
    q = q.sort_values(["rf_p_inauthentic"], ascending=False, na_position="last")
else:   # level tertinggi dulu, NA terakhir, lalu tier indikator (bukan urutan abjad kode/tier)
    q = ui.sort_unscored_queue(q)
if q["risk_level_basis"].eq("evidence_gate_failed_no_signal").any():
    st.error("Model dataset ini **gagal evidence gate** (tidak lebih baik daripada acak): semua akun berstatus "
             "*Tidak dapat dinilai* (NA), bukan Level 0.", icon=":material/gpp_bad:")

view = q.head(top).copy()
view["tindakan"] = view["suggested_action"].map(lambda a: ui.ACTION_NAME.get(a, ui.humanize(a)))
if "tiktok_review_tier" in view.columns:
    view["tier"] = view["tiktok_review_tier"].map(lambda v: ui.TIKTOK_TIER.get(v, v))
columns = {"rank_in_dataset": ui.Col("Peringkat", "int", "Urutan skor di dataset ini (1 = skor tertinggi).",
                                     width="small"),
           "account_uid": ui.Col("ID akun"), "source_ref": ui.Col("Ref. sumber"),
           "rf_p_inauthentic": ui.Col("Skor model", "dec3", "Probabilitas akun tidak autentik menurut model."),
           "risk_level_code": ui.Col("Level risiko", "level", width="large")}
if view["rank_in_dataset"].isna().all() if "rank_in_dataset" in view.columns else False:
    columns.pop("rank_in_dataset")                       # mis. TikTok: tidak ada peringkat skor
if not scored:
    columns.pop("rf_p_inauthentic")                      # tanpa skor model: kolomnya kosong semua
    columns |= {"tier": ui.Col("Tier review TikTok"), "tiktok_video_count": ui.Col("Video", "int"),
                "ind_burst_posting": ui.Col("Unggahan beruntun", "int"),
                "ind_caption_duplication": ui.Col("Duplikasi caption", "int"),
                "ind_regular_posting": ui.Col("Unggahan teratur", "int"),
                "ind_engagement_outlier": ui.Col("Engagement ekstrem", "int"),
                "ind_iforest_outlier": ui.Col("Outlier Isolation Forest", "int"),
                "tiktok_behavioural_indicators_assessable": ui.Col("Perilaku dapat dinilai", "bool")}
    columns |= {c: ui.Col(ui.humanize(c)) for c in view.columns
                if c.startswith(("ind_", "tiktok_")) and c not in columns and c != "tiktok_review_tier"}
st.subheader(f"{ui.fmt_int(len(view))} akun teratas", anchor=False)
# Tindakan ditentukan oleh level, jadi ditulis sekali per level di atas tabel (bukan diulang di setiap baris);
# kolom level mendapat lebar penuh untuk nomor + nama lengkapnya.
actions = view.drop_duplicates("risk_level_code")[["risk_level_code", "tindakan"]]
if len(actions):
    st.markdown("  \n".join(f"**{ui.level_label(r.risk_level_code, names.get(r.risk_level_code))}** → "
                             f"tindakan disarankan: {r.tindakan}" for r in actions.itertuples()))
ui.table(view, columns)

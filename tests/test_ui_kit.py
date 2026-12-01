"""Komponen tampilan dashboard (app/ui_kit.py): format angka Indonesia, label level risiko, kontras warna,
label kolom tabel, dan registri navigasi. Tidak butuh MongoDB."""
import sys

import pandas as pd
import pytest

import common

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
sys.path.insert(0, str(common.ROOT / "app"))
import ui_kit as ui  # noqa: E402

PAGES = ["Arsitektur & Data Lake", "Kualitas Data", "EDA", "Model & Evaluasi", "Streaming (simulasi)",
         "Antrean Review Moderator", "Level Risiko", "Perbandingan Lintas Platform"]


@pytest.mark.parametrize("value, expected", [
    (37438, "37.438"), (88734.0, "88.734"), (0, "0"), (7, "7"), (1234567, "1.234.567"), (-1500, "−1.500"),
    (None, "—"), (float("nan"), "—"), (pd.NA, "—")])
def test_fmt_int_uses_dot_for_thousands(value, expected):
    assert ui.fmt_int(value) == expected


@pytest.mark.parametrize("value, digits, expected", [
    (0.8538, 4, "0,8538"), (0.4987, 3, "0,499"), (0.5, 3, "0,500"), (4991.944, 3, "4.991,944"),
    (-0.0065, 4, "−0,0065"), (0.8, 1, "0,8"), (None, 3, "—")])
def test_fmt_dec_uses_comma_for_decimals(value, digits, expected):
    assert ui.fmt_dec(value, digits) == expected


def test_fmt_pct_scales_fractions_and_keeps_percent_values():
    assert ui.fmt_pct(0.8538, 2) == "85,38%"
    assert ui.fmt_pct(0.3319, 2) == "33,19%"
    assert ui.fmt_pct(0.05) == "5,0%"
    assert ui.fmt_pct(12.5, 1, already_percent=True) == "12,5%"
    assert ui.fmt_pct(float("nan")) == "—"


def test_fmt_num_drops_needless_decimals():
    assert ui.fmt_num(1131.0) == "1.131"
    assert ui.fmt_num(49557935.0) == "49.557.935"
    assert ui.fmt_num(0.6234) == "0,623"
    assert ui.fmt_num(4483.1370) == "4.483,137"
    assert ui.fmt_num(0.5) == "0,5" and ui.fmt_num(0) == "0" and ui.fmt_num(None) == "—"


def test_fmt_signed_marks_direction():
    assert ui.fmt_signed(0.012) == "+0,012"
    assert ui.fmt_signed(-0.003) == "−0,003"
    assert ui.fmt_signed(0) == "+0,000"


def test_fmt_datetime_and_bool():
    assert ui.fmt_datetime(pd.Timestamp("2026-11-05 07:41:40.706")) == "2026-11-05 07:41:40"
    assert ui.fmt_bool(True) == "ya" and ui.fmt_bool(0) == "tidak" and ui.fmt_bool(None) == "—"


def test_month_label_is_indonesian():
    assert ui.month_label("2020-05") == "Mei 2020"
    assert ui.month_label("2023-12") == "Des 2023"


def test_level_names_match_synthesis():
    pytest.importorskip("scipy")
    from analysis import synthesis as syn
    assert {lv["code"]: lv["name_id"] for lv in syn.LEVELS} == ui.LEVEL_NAME
    assert set(ui.LEVEL_COLOR) == {lv["code"] for lv in syn.LEVELS}
    assert set(syn.ACTION.values()) <= set(ui.ACTION_NAME)
    assert {info["role"] for info in syn.DATASET_INFO.values()} <= set(ui.ROLE)


def test_level_actions_are_indonesian_per_code():
    pytest.importorskip("scipy")
    from analysis import synthesis as syn
    assert set(ui.LEVEL_ACTION_NAME) == {lv["code"] for lv in syn.LEVELS}       # setiap level punya terjemahan
    assert ui.level_action("2", "human review queue, ordered by score; never an automated sanction") == \
        "antrean tinjauan manusia, urut menurut skor; tidak pernah sanksi otomatis"
    assert ui.level_action(None) == ui.LEVEL_ACTION_NAME["NA"]                   # kosong = NA, bukan Level 0
    assert ui.level_action("9", "raw action") == "raw action"                     # kode tak dikenal: teks asli


def test_level_rank_puts_na_last():
    codes = ["NA", "0", "2", "1", "4", "3"]
    assert sorted(codes, key=ui.level_rank, reverse=True) == ["4", "3", "2", "1", "0", "NA"]
    assert ui.level_rank(None) == ui.level_rank("NA") < ui.level_rank("0")    # NA bukan Level 0, dan paling akhir
    assert ui.level_rank(1.0) == 1


def test_tiktok_tier_order_follows_the_pipeline_rule():
    """Urutan tier = urutan return di tier() src/analysis/tiktok_pipeline.py (aturan bertingkat, paling kuat dulu)."""
    src = (common.ROOT / "src" / "analysis" / "tiktok_pipeline.py").read_text(encoding="utf-8")
    body = src[src.index("    def tier(r):"):src.index('p["review_tier"]')]
    assert [body.index(f'"{t}"') for t in ui.TIKTOK_TIER_ORDER] == sorted(body.index(f'"{t}"')
                                                                         for t in ui.TIKTOK_TIER_ORDER)
    assert set(ui.TIKTOK_TIER_ORDER) == set(ui.TIKTOK_TIER)                 # setiap tier punya label Indonesia
    assert ui.tier_rank("priority_review") == 0 and ui.tier_rank(None) == len(ui.TIKTOK_TIER_ORDER)


def test_unscored_queue_never_puts_na_above_level_1():
    df = pd.DataFrame({
        "account_uid": list("abcdefgh"),
        "risk_level_code": ["NA", "0", "1", "NA", "1", "0", "NA", "1"],
        "tiktok_review_tier": ["weak_signal_only", "no_indicator_fired", "secondary_context",
                               "behaviour_not_assessable", "priority_review", "weak_signal_only",
                               "weak_signal_only", "secondary_context"]}, index=[10, 11, 12, 13, 14, 15, 16, 17])
    out = ui.sort_unscored_queue(df)
    assert out["risk_level_code"].tolist() == ["1", "1", "1", "0", "0", "NA", "NA", "NA"]
    assert out["account_uid"].tolist() == ["e", "c", "h", "f", "b", "a", "g", "d"]   # tier, lalu urutan asal
    assert sorted(out.index) == sorted(df.index)                                   # baris tidak hilang/dobel


def test_level_label_never_relies_on_colour_alone():
    assert ui.level_label("2") == "2 · Indikasi kuat tingkat akun - prioritas tinjauan manusia"
    assert ui.level_label(None) == "NA · Tidak dapat dinilai"          # kosong = NA, bukan Level 0
    assert ui.level_label(1.0) == "1 · Indikasi lemah - pantau"
    assert ui.level_label("0", "nama dari MongoDB") == "0 · nama dari MongoDB"


def _luminance(hex_color):
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(fg, bg):
    hi, lo = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("code", ["0", "1", "2", "3", "4", "NA"])
def test_level_text_meets_wcag_aa(code):
    assert _contrast(ui.INK, ui.LEVEL_COLOR[code]) >= 4.5


@pytest.mark.parametrize("fg, bg", [
    (ui.PRIMARY, "#FFFFFF"), (ui.PRIMARY, ui.PANEL), (ui.MUTED, "#FFFFFF"), (ui.SUCCESS, ui.SUCCESS_BG),
    (ui.DANGER, ui.DANGER_BG), (ui.CAUTION, ui.CAUTION_BG), (ui.MUTED, ui.HAIRLINE)])
def test_text_colours_meet_wcag_aa(fg, bg):
    assert _contrast(fg, bg) >= 4.5


def test_styled_table_formats_every_column_in_indonesian():
    """Regresi: Styler.format dipanggil sekali; panggilan kedua mengembalikan kolom lain ke 6 desimal."""
    df = pd.DataFrame({"n_accounts": [3996, 1715], "volume_share": [0.5347, 0.2295], "level_code": ["0", "NA"],
                       "t1": [0.3559, None]})
    sty, config = ui.styled_table(df, {"n_accounts": ui.Col("Akun", "int"), "level_code": ui.Col("Level", "level"),
                                       "volume_share": ui.Col("Porsi volume", "pct1"), "t1": ui.Col("Ambang t1", "dec4")})
    out = sty.to_string()
    assert "3.996" in out and "53,5%" in out and "0,3559" in out and "—" in out
    assert "0 · Tidak ada indikasi" in out and "NA · Tidak dapat dinilai" in out
    assert "0.534700" not in out and "3996" not in out
    assert list(config) == ["n_accounts", "level_code", "volume_share", "t1"]      # urutan dari definisi kolom
    assert sty.data["n_accounts"].tolist() == [3996, 1715]                        # nilai tetap angka (sort benar)


def test_dimmed_rows_keep_meaningful_cell_styles():
    df = pd.DataFrame({"nama": ["X", "Facebook"], "peran": ["Hasil utama", "Artefak · kasus peringatan"]})
    sty, _ = ui.styled_table(df, {"nama": ui.Col("Dataset"), "peran": ui.Col("Peran")}, dim_rows=[False, True],
                             styles={"peran": lambda v: "color: #B42318" if v.startswith("Artefak") else ""})
    ctx = sty._compute().ctx
    assert ("color", "#B42318") in ctx[(1, 1)]                       # peran artefak tetap merah
    assert ("color", ui.MUTED) in ctx[(1, 0)] and not ctx.get((0, 0))   # hanya baris artefak yang diredupkan


def test_column_labels_are_human():
    assert ui.humanize("share_of_all_inauthentic") == "Share of all inauthentic"
    assert ui.humanize("tweet_words__i") == "Tweet words i"
    _, config = ui.styled_table(pd.DataFrame({"rf_p_inauthentic": [0.9]}),
                                {"rf_p_inauthentic": ui.Col("Skor model", "dec3")})
    assert config["rf_p_inauthentic"]["label"] == "Skor model"


def test_navigation_registry_lists_all_pages_in_groups():
    assert [n.title for n in ui.NAV] == PAGES
    assert [n.group for n in ui.NAV] == ["Sistem"] + [ui.PIPELINE_GROUP] * 4 + ["Moderasi & sintesis"] * 3
    assert len({n.url_path for n in ui.NAV}) == len(ui.NAV)
    for n in ui.NAV:
        assert (ui.APP_DIR / n.file).is_file(), n.file
        assert n.icon.startswith(":material/")


def test_brand_assets_are_vendored():
    """Font Manrope dan logo di-host sendiri (tanpa Google Fonts), lengkap dengan lisensi OFL."""
    for f in ("Manrope-Variable.woff2", "Manrope-OFL.txt", "botradar-logo.svg", "botradar-logo-white.svg",
              "botradar-mark.svg", "favicon.svg", "favicon.png", "apple-touch-icon.png"):
        assert (ui.STATIC / f).is_file(), f
    assert "SIL Open Font License" in (ui.STATIC / "Manrope-OFL.txt").read_text(encoding="utf-8")
    config = (common.ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "fonts.googleapis" not in config and "app/static/Manrope-Variable.woff2" in config


def test_tab_title_is_botradar():
    assert ui.tab_title() == "BotRadar"
    assert ui.tab_title("Level Risiko") == "Level Risiko · BotRadar"


def test_every_used_illustration_is_vendored():
    """Ilustrasi yang dirujuk kode (header halaman, pita beranda, keadaan kosong, peran dataset) ada di app/static."""
    import re

    used = set(ui.ROLE_ART.values()) | {"hero-network", "spot-goal-pipeline", "radar-corner"}
    for page in (ui.APP_DIR / "views").glob("*.py"):
        used |= set(re.findall(r'art="([a-z0-9-]+)"', page.read_text(encoding="utf-8")))
    assert len(used) >= 10
    for name in used:
        assert (ui.STATIC / "illustrations" / f"{name}.svg").is_file(), name


def test_every_dataset_role_has_an_illustration():
    pytest.importorskip("scipy")
    from analysis import synthesis as syn
    assert {info["role"] for info in syn.DATASET_INFO.values()} <= set(ui.ROLE_ART)


def test_svg_assets_make_no_network_requests():
    """SVG yang dikirim ke browser tidak memuat skrip, gambar, atau URL luar (dashboard publik, tanpa jaringan luar)."""
    svgs = list(ui.STATIC.glob("*.svg")) + list((ui.STATIC / "illustrations").glob("*.svg"))
    assert len(svgs) >= 15
    for f in svgs:
        body = f.read_text(encoding="utf-8").lower()
        assert "<script" not in body and "<image" not in body and "<foreignobject" not in body, f.name
        assert "http://" not in body.replace("http://www.w3.org/", "") and "https://" not in body, f.name


def test_no_old_brand_left_in_the_app():
    for f in [*ui.APP_DIR.rglob("*.py"), common.ROOT / ".streamlit" / "config.toml"]:
        assert "klp4.botradar" not in f.read_text(encoding="utf-8"), f

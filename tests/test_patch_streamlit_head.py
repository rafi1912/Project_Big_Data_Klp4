"""scripts/patch_streamlit_head.py: judul dan meta BotRadar di HTML awal Streamlit. Selalu diuji pada salinan,
tidak pernah pada index.html milik venv yang sedang dipakai."""
import importlib.util
import shutil

import pytest

import common

FIXTURE = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no" />
    <link rel="shortcut icon" href="./favicon.png" />
    <title>Streamlit</title>
    <script type="module" crossorigin src="./static/js/index.js"></script>
  </head>
  <body><div id="root"></div></body>
</html>
"""


@pytest.fixture(scope="module")
def ph():
    spec = importlib.util.spec_from_file_location("patch_streamlit_head",
                                                  common.ROOT / "scripts" / "patch_streamlit_head.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patch_sets_title_meta_and_favicon(ph):
    out = ph.patch_html(FIXTURE)
    assert "<title>BotRadar</title>" in out and "Streamlit</title>" not in out
    assert out.count('name="description"') == 1 and out.count('property="og:title" content="BotRadar"') == 1
    assert 'property="og:description"' in out and 'name="theme-color" content="#1E5BD8"' in out
    assert '<link rel="shortcut icon" href="./app/static/favicon.png" />' in out and './favicon.png"' not in out
    assert out.index("botradar:head:start") > out.index('<meta charset="UTF-8" />')       # charset tetap pertama
    assert out.count("<script") == FIXTURE.count("<script")                               # skrip tidak tersentuh


def test_patch_is_idempotent(ph):
    once = ph.patch_html(FIXTURE)
    assert ph.patch_html(once) == once
    assert ph.is_patched(once) and not ph.is_patched(FIXTURE)


def test_patch_refuses_unknown_html(ph):
    with pytest.raises(ValueError):
        ph.patch_html("<html><body>tanpa head</body></html>")


def test_description_is_indonesian_and_honest(ph):
    d = ph.DESCRIPTION
    assert "BotRadar" in d and "moderator" in d and "tanpa tindakan otomatis" in d
    assert d.count(".") == 1                                                               # satu kalimat


def test_cli_on_a_copy_of_the_installed_index(ph, tmp_path, capsys):
    pytest.importorskip("streamlit")
    copy = tmp_path / "index.html"
    shutil.copy(ph.streamlit_index(), copy)                                               # salinan, bukan venv
    original = copy.read_text(encoding="utf-8")
    # venv ini bisa sudah ter-patch (mis. ExecStartPre di server deploy); --check harus mencerminkan keadaan itu
    assert ph.main(["--index", str(copy), "--check"]) == (0 if ph.is_patched(original) else 1)
    assert ph.main(["--index", str(copy)]) == 0
    first = copy.read_text(encoding="utf-8")
    assert "<title>BotRadar</title>" in first
    assert ph.main(["--index", str(copy)]) == 0 and copy.read_text(encoding="utf-8") == first
    assert ph.main(["--index", str(copy), "--check"]) == 0
    assert first.count("<script") == original.count("<script")
    capsys.readouterr()


def test_cli_does_not_write_unknown_html(ph, tmp_path):
    bad = tmp_path / "index.html"
    bad.write_text("<html><body>tanpa head</body></html>", encoding="utf-8")
    assert ph.main(["--index", str(bad)]) == 2
    assert bad.read_text(encoding="utf-8") == "<html><body>tanpa head</body></html>"

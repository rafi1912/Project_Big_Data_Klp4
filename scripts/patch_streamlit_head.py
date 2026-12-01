"""Tulis judul dan meta tag BotRadar ke `index.html` milik Streamlit yang terpasang.

Streamlit mengirim `static/index.html` dengan `<title>Streamlit</title>`; judul tab baru diganti oleh JavaScript
setelah aplikasi berjalan. Pratinjau tautan, mesin pencari, dan tab yang belum selesai dimuat membaca HTML
awal itu. Skrip ini:
  * mengganti `<title>` menjadi "BotRadar";
  * mengarahkan favicon awal ke `app/static/favicon.png` (butuh `server.enableStaticServing = true`);
  * menambahkan blok meta bertanda `botradar:head` (description, og:title, og:description, og:type,
    theme-color, apple-touch-icon).

Aman dijalankan berulang (idempoten): blok bertanda diganti, bukan ditambah lagi. Setelah `pip install -U
streamlit` file itu tertimpa, jadi jalankan lagi, misalnya sebagai `ExecStartPre=` di service systemd. File
ditulis atomik (berkas sementara + rename); bila struktur HTML tidak dikenali, skrip berhenti tanpa menulis.

  python scripts/patch_streamlit_head.py                 # patch Streamlit milik interpreter ini
  python scripts/patch_streamlit_head.py --check         # exit 1 bila belum ter-patch, tanpa menulis
  python scripts/patch_streamlit_head.py --index PATH    # patch file lain (mis. salinan untuk test)
"""
from __future__ import annotations

import argparse
import html
import os
import re
import sys
import tempfile
from pathlib import Path

TITLE = "BotRadar"
DESCRIPTION = ("Dashboard BotRadar untuk mendeteksi akun bot dan spam lintas platform media sosial "
               "dan menyusun antrean tinjauan bagi moderator, tanpa tindakan otomatis.")
FAVICON = "./app/static/favicon.png"
TOUCH_ICON = "./app/static/apple-touch-icon.png"
THEME_COLOR = "#1E5BD8"
START, END = "<!-- botradar:head:start -->", "<!-- botradar:head:end -->"

_TITLE_RE = re.compile(r"<title>.*?</title>", re.S | re.I)
_ICON_RE = re.compile(r'<link\s+rel="(?:shortcut )?icon"[^>]*>', re.I)
_BLOCK_RE = re.compile(r"\n[ \t]*" + re.escape(START) + r".*?" + re.escape(END), re.S)   # blok + indentasinya
_CHARSET_RE = re.compile(r"<meta\s+charset=[^>]*>", re.I)


def meta_block() -> str:
    e = lambda s: html.escape(s, quote=True)  # noqa: E731
    return "\n".join([
        f"    {START}",
        f'    <meta name="description" content="{e(DESCRIPTION)}" />',
        f'    <meta property="og:title" content="{e(TITLE)}" />',
        f'    <meta property="og:description" content="{e(DESCRIPTION)}" />',
        '    <meta property="og:type" content="website" />',
        f'    <meta name="theme-color" content="{THEME_COLOR}" />',
        f'    <link rel="apple-touch-icon" href="{TOUCH_ICON}" />',
        f"    {END}",
    ])


def patch_html(src: str) -> str:
    """Kembalikan HTML yang sudah ter-patch. Memanggilnya dua kali menghasilkan teks yang sama."""
    if "<head" not in src or not _TITLE_RE.search(src) or not _CHARSET_RE.search(src):
        raise ValueError("struktur index.html Streamlit tidak dikenali (head/title/charset tidak ditemukan)")
    out = _BLOCK_RE.sub("", src)                                         # buang blok lama (idempoten)
    out = _TITLE_RE.sub(f"<title>{TITLE}</title>", out, count=1)
    icon = f'<link rel="shortcut icon" href="{FAVICON}" />'
    out = _ICON_RE.sub(icon, out, count=1) if _ICON_RE.search(out) else out.replace("</head>", f"    {icon}\n  </head>", 1)
    charset = _CHARSET_RE.search(out)
    return out[:charset.end()] + "\n" + meta_block() + out[charset.end():]


def is_patched(src: str) -> bool:
    try:
        return patch_html(src) == src
    except ValueError:
        return False


def streamlit_index() -> Path:
    import streamlit

    return Path(streamlit.__file__).resolve().parent / "static" / "index.html"


def write_atomic(path: Path, text: str):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".index.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", type=Path, help="file index.html yang di-patch (bawaan: milik Streamlit terpasang)")
    ap.add_argument("--check", action="store_true", help="hanya periksa; exit 1 bila belum ter-patch")
    a = ap.parse_args(argv)
    path = a.index or streamlit_index()
    src = path.read_text(encoding="utf-8")
    if a.check:
        ok = is_patched(src)
        print(f"[patch_head] {path}: {'sudah' if ok else 'BELUM'} ter-patch")
        return 0 if ok else 1
    try:
        new = patch_html(src)
    except ValueError as e:
        print(f"[patch_head] {path}: {e}; tidak ada yang ditulis", file=sys.stderr)
        return 2
    if new == src:
        print(f"[patch_head] {path}: sudah ter-patch, tidak ada perubahan")
        return 0
    write_atomic(path, new)
    print(f"[patch_head] {path}: <title>{TITLE}</title> + meta BotRadar ditulis")
    return 0


if __name__ == "__main__":
    sys.exit(main())

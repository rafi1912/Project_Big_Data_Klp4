"""Tata letak src/: setiap skrip di src/pipeline/ dan src/analysis/ bisa dijalankan dari root repo
(`python src/pipeline/ingest.py`, `python src/analysis/twitter_pipeline.py`).

Skrip dijalankan di proses terpisah TANPA src/ di sys.path, persis seperti `python <skrip>`: folder skrip
menjadi sys.path[0] dan skrip sendiri yang harus menambahkan src/ supaya `common`, `pipeline.*` dan
`analysis.*` ter-import. run_name bukan "__main__", jadi main() tidak jalan: tidak ada Spark/MongoDB.
"""
import subprocess
import sys

import pytest

import common

SCRIPTS = sorted(p.relative_to(common.ROOT).as_posix()
                 for folder in ("pipeline", "analysis")
                 for p in (common.ROOT / "src" / folder).glob("*.py") if p.name != "__init__.py")

RUN_AS_SCRIPT = ("import pathlib, runpy, sys; p = pathlib.Path(sys.argv[1]).resolve(); "
                 "sys.path[0] = str(p.parent); runpy.run_path(str(p), run_name='layout_smoke')")


def test_both_paths_are_present():
    names = {s.split("/", 1)[1] for s in SCRIPTS}
    assert {"pipeline/ingest.py", "pipeline/load_mongo.py", "pipeline/stream.py"} <= names
    assert {"analysis/twitter_pipeline.py", "analysis/synthesis.py", "analysis/profile_tracks_utils.py"} <= names
    assert (common.ROOT / "src" / "common.py").is_file()             # modul bersama tetap di src/


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_imports_when_run_from_repo_root(script):
    r = subprocess.run([sys.executable, "-c", RUN_AS_SCRIPT, script], cwd=common.ROOT,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-3000:]


def test_run_all_rejects_unknown_mode():
    r = subprocess.run(["bash", "run_all.sh", "bukan-mode"], cwd=common.ROOT,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 2
    assert "pipeline|analysis|all" in r.stderr

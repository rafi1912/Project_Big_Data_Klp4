"""notebooks/walkthrough.ipynb di-commit DENGAN output supaya GitHub menampilkan hasilnya. Output itu hanya boleh
berisi agregat: tidak ada kolom identitas atau baris per akun (docs/adr/0007)."""
import json

import common

NB = common.ROOT / "notebooks" / "walkthrough.ipynb"
PER_ACCOUNT_FIELDS = ("account_uid", "account_key", "source_ref", "username_ref", "record_id", "screen_name")


def _code_cells():
    return [c for c in json.loads(NB.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def _output_text(cell):
    for out in cell.get("outputs", []):
        yield "".join(out.get("text", ""))
        for mime, value in out.get("data", {}).items():
            if mime.startswith("text/"):
                yield "".join(value)


def test_notebook_is_committed_executed_without_errors():
    cells = _code_cells()
    assert cells and all(c["execution_count"] is not None for c in cells)       # dijalankan, bukan kerangka
    assert not [o for c in cells for o in c.get("outputs", []) if o["output_type"] == "error"]


def test_notebook_outputs_hold_no_per_account_fields():
    text = "\n".join(t for c in _code_cells() for t in _output_text(c))
    assert text                                                                  # output memang ada
    assert [f for f in PER_ACCOUNT_FIELDS if f in text] == []

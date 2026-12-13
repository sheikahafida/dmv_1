"""Baca output tersimpan di notebook (.ipynb) menjadi reference/notebook_reference.json.

Dipakai HANYA sebagai pembanding: export_artifacts.py mencocokkan hasil hitung ulang
dengan angka yang tercetak di notebook. Tidak ada angka yang diketik manual.

    python tools/extract_notebook_reference.py path/ke/notebook.ipynb
"""
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path


class TableParser(HTMLParser):
    """Ambil tabel pertama dari output HTML pandas."""

    def __init__(self):
        super().__init__()
        self.rows, self._row, self._cell = [], None, None
        self._tables, self._done = 0, False

    def handle_starttag(self, tag, attrs):
        if self._done:
            return
        if tag == "table":
            self._tables += 1
        elif tag == "tr" and self._tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = ""

    def handle_data(self, data):
        if self._cell is not None:
            self._cell += data

    def handle_endtag(self, tag):
        if self._done:
            return
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(self._cell.strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None
        elif tag == "table" and self._tables:
            self._done = True


def records(output):
    parser = TableParser()
    parser.feed("".join(output["data"]["text/html"]))
    header = parser.rows[0]
    out = []
    for row in parser.rows[1:]:
        if len(row) != len(header):
            continue
        rec = {}
        for key, value in zip(header, row):
            if key == "":
                continue
            try:
                rec[key] = float(value)
            except ValueError:
                rec[key] = value
        out.append(rec)
    return out


def find_cell(cells, needle):
    for cell in cells:
        if cell["cell_type"] == "code" and needle in "".join(cell["source"]):
            return cell
    raise LookupError(f"Cell dengan teks '{needle}' tidak ditemukan")


def html_outputs(cell):
    return [o for o in cell["outputs"] if "text/html" in o.get("data", {})]


def main(path):
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]

    cv = records(html_outputs(find_cell(cells, "hasil_kombinasi = pd.DataFrame(hasil_kombinasi)"))[-1])
    test = records(html_outputs(find_cell(cells, "hasil_test = pd.DataFrame(hasil_test)"))[-1])
    ranking = records(html_outputs(find_cell(cells, "ranking = nilai.copy()"))[-1])

    perm_cell = find_cell(cells, "permutation_importance(")
    text = "".join("".join(o.get("text", "")) for o in perm_cell["outputs"])
    perm = {m[0]: float(m[1]) for m in re.findall(r"^(\w+)\s+(-?\d+\.\d+)\s+\d+\.\d+", text, re.M)}

    result = {"cv_results": cv, "test_results": test, "ranking": ranking, "permutation_importance": perm}
    target = Path(__file__).resolve().parents[1] / "reference" / "notebook_reference.json"
    target.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"CV: {len(cv)} baris | test: {len(test)} | ranking: {len(ranking)} | fitur: {len(perm)} -> {target}")


if __name__ == "__main__":
    main(sys.argv[1])

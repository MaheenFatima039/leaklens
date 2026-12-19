"""Turn a corrected Python script into a ready-to-run Jupyter notebook (.ipynb)."""

from __future__ import annotations

import json
import re


def _split_cells(code: str) -> list[str]:
    lines = code.strip("\n").splitlines()
    cells, cur, blanks = [], [], 0
    for ln in lines:
        is_header = bool(re.match(r"\s*#\s*(%%|-{3,}|={3,}|Fix\b|Step\b|\d+[.)])", ln))
        if ln.strip() == "":
            blanks += 1
            cur.append(ln)
            continue
        # start a new cell at a section header that follows a blank line, or after 2+ blank lines
        if cur and (blanks >= 2 or (is_header and blanks >= 1)) and any(x.strip() for x in cur):
            cells.append("\n".join(cur).strip("\n"))
            cur = []
        blanks = 0
        if re.match(r"\s*#\s*%%", ln):
            continue
        cur.append(ln)
    if any(x.strip() for x in cur):
        cells.append("\n".join(cur).strip("\n"))
    # merge cells that are only comments into the next cell
    merged: list[str] = []
    for c in cells:
        if merged and all(x.strip().startswith("#") or not x.strip() for x in merged[-1].splitlines()):
            merged[-1] = merged[-1] + "\n" + c
        else:
            merged.append(c)
    return merged


def _src(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        return lines
    return lines


def code_to_ipynb(code: str, title: str = "Leak-free notebook", source_name: str = "") -> bytes:
    intro = (f"# {title}\n\nCorrected by the LeakLens AI reviewer"
             + (f" from `{source_name}`" if source_name else "")
             + ". Every change is marked with a comment. Review it and run all cells from the top.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": _src(intro)}]
    for c in _split_cells(code):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _src(c)})
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"leaklens-{i}"
    return json.dumps(nb, indent=1).encode("utf-8")

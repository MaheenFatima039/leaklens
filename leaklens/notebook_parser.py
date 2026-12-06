"""Read a Jupyter notebook (.ipynb) or a Python script (.py) into code cells."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_MAGIC = re.compile(r"^\s*([%!?]|get_ipython\()")


@dataclass
class CodeCell:
    number: int          # 1-based position among the notebook's code cells
    source: str          # code with IPython magics blanked out
    original: str        # code exactly as written


def _clean(source: str) -> str:
    """Blank out IPython magics / shell lines so the code parses as Python,
    while keeping line numbers unchanged."""
    out = []
    for line in source.splitlines():
        out.append("" if _MAGIC.match(line) else line)
    return "\n".join(out)


def parse_notebook_bytes(data: bytes, filename: str = "notebook.ipynb") -> list[CodeCell]:
    """Return the code cells of a .ipynb or .py file."""
    text = data.decode("utf-8", errors="replace")
    if filename.lower().endswith(".py"):
        return _split_script(text)

    try:
        nb = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"This file is not a valid Jupyter notebook: {exc}") from exc

    cells = nb.get("cells")
    if cells is None and "worksheets" in nb:          # very old nbformat 3
        cells = [c for ws in nb["worksheets"] for c in ws.get("cells", [])]
    if cells is None:
        raise ValueError("No cells were found in this notebook.")

    result: list[CodeCell] = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        if not src.strip():
            continue
        result.append(CodeCell(len(result) + 1, _clean(src), src))
    return result


def _split_script(text: str) -> list[CodeCell]:
    """Treat '# %%' markers in a script as cell boundaries (VS Code / Spyder style)."""
    parts = re.split(r"^# ?%%.*$", text, flags=re.MULTILINE)
    cells = [p.strip("\n") for p in parts if p.strip()]
    return [CodeCell(i + 1, _clean(c), c) for i, c in enumerate(cells)]


def notebook_as_text(cells: list[CodeCell], max_chars: int = 24000) -> str:
    """Numbered listing of all cells, used in the prompt for the AI reviewer."""
    chunks = []
    for c in cells:
        numbered = "\n".join(f"{i + 1:>3}| {ln}" for i, ln in enumerate(c.original.splitlines()))
        chunks.append(f"# ---- Cell {c.number} ----\n{numbered}")
    text = "\n\n".join(chunks)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n# ... (notebook truncated for length) ..."
    return text

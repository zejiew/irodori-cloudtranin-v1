"""Texts for a batch generation: lines of text, or a CSV/TSV table, read into items.

An item is {"row": source line (1-based), "text", "caption" (or None), "file_name" (or None)}.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from irodori_tts.desktop.messages import BusinessError, fmt, t

MAX_ITEMS = 500
TEXT_LIMIT = 5000
ENCODINGS = ("utf-8-sig", "cp932", "gbk")
COLUMNS = ("text", "caption", "file_name")
DELIMITERS = {".csv": ",", ".tsv": "\t"}
# Names Windows keeps for devices, whatever the extension.
RESERVED = {"con", "prn", "aux", "nul", *(f"com{n}" for n in range(1, 10))} | {
    f"lpt{n}" for n in range(1, 10)
}
FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def item(row: int, text: str, caption: str | None = None, file_name: str | None = None) -> dict:
    return {
        "row": row,
        "text": text.strip(),
        "caption": (caption or "").strip() or None,
        "file_name": (file_name or "").strip() or None,
    }


def parse_lines(text: str) -> list[dict]:
    """One item per non-blank line."""
    return [item(number, line) for number, line in enumerate(text.splitlines(), 1) if line.strip()]


def parse_table(text: str, delimiter: str) -> list[dict]:
    """Rows of a delimited table. A first row naming "text" (case-insensitive) is a header:
    "caption" and "file_name" are optional columns and any other column is ignored. Without
    one every row is an item whose first column is the text."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows = [(reader.line_num, cells) for cells in reader]
    rows = [(number, cells) for number, cells in rows if any(cell.strip() for cell in cells)]
    if not rows:
        return []
    names = [cell.strip().lower() for cell in rows[0][1]]
    columns = {name: names.index(name) for name in COLUMNS if name in names}
    if "text" not in columns:
        columns = {"text": 0}
    else:
        rows = rows[1:]

    def cell(cells, name):
        index = columns.get(name)
        return cells[index] if index is not None and index < len(cells) else None

    return [
        item(number, cell(cells, "text") or "", cell(cells, "caption"), cell(cells, "file_name"))
        for number, cells in rows
    ]


def decode(data: bytes) -> str:
    for encoding in ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise BusinessError(t("batch.cannot_decode_file"))


def read_batch_file(path: Path) -> list[dict]:
    suffix = Path(path).suffix.lower()
    if suffix not in {".txt", *DELIMITERS}:
        raise BusinessError(t("batch.unsupported_file", suffix=fmt(suffix or "-", "", -1)))
    try:
        text = decode(Path(path).read_bytes())
    except OSError as exc:
        raise BusinessError(
            t("batch.cannot_read_file", reason=fmt(exc.strerror or exc, "", -1))
        ) from exc
    if suffix == ".txt":
        return parse_lines(text)
    return parse_table(text, DELIMITERS[suffix])


def valid_file_name(name: str) -> bool:
    """A file name stem that is safe on Windows: no separators or reserved characters, no
    trailing dot or space, not a device name."""
    return (
        not FORBIDDEN.search(name)
        and name == name.strip(" .")
        and name.split(".")[0].lower() not in RESERVED
        and len(name) <= 120
    )


def validate_items(items: list[dict]) -> list:
    """One problem message (or None) per item. More than MAX_ITEMS items mark every item
    beyond the limit."""
    problems = []
    seen = set()
    for index, entry in enumerate(items):
        text = entry["text"]
        name = entry.get("file_name")
        problem = None
        if index >= MAX_ITEMS:
            problem = t("batch.too_many_items", limit=MAX_ITEMS)
        elif not text:
            problem = t("batch.text_is_empty")
        elif len(text) > TEXT_LIMIT:
            problem = t("batch.text_too_long", limit=TEXT_LIMIT)
        elif name and not valid_file_name(name):
            problem = t("batch.invalid_file_name")
        elif name and name.lower() in seen:
            problem = t("batch.duplicate_file_name")
        if name:
            seen.add(name.lower())
        problems.append(problem)
    return problems

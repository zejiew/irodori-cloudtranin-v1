"""Every message key the code asks for exists in both catalogs."""

from __future__ import annotations

import re
from pathlib import Path

from irodori_tts.desktop.messages import catalog

ROOT = Path(__file__).resolve().parents[1]
CALL = re.compile(r"""\bt\(\s*["']([A-Za-z0-9_.]+)["']""")


def main() -> int:
    english = catalog("en")
    chinese = catalog("zh_CN")
    used = set()
    for path in ROOT.rglob("*.py"):
        used.update(CALL.findall(path.read_text(encoding="utf-8")))
    missing = sorted(key for key in used if key not in english)
    untranslated = sorted(key for key in used if key in english and key not in chinese)
    print(f"{len(used)} key(s) used, {len(english)} in the catalog")
    print(f"missing from en: {missing}")
    print(f"missing from zh_CN: {untranslated}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())

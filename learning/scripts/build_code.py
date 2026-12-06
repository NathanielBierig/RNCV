"""Copy the repo files that lessons link to into assets/code-data.js, so a page opened from disk can show them.

    python learning/scripts/build_code.py     (rerun after adding a code link to a lesson)
"""
import json
import re
from pathlib import Path

LEARN = Path(__file__).resolve().parents[1]
files = {}
for page in (LEARN / "lessons").glob("*.html"):
    for rel in re.findall(r'href="\.\./\.\./([^"#]+)"[^>]*data-lines', page.read_text(encoding="utf-8")):
        files[rel] = (LEARN.parent / rel).read_text(encoding="utf-8").splitlines()
(LEARN / "assets/code-data.js").write_text("window.CODE=" + json.dumps(files) + ";\n", encoding="utf-8")
print(sorted(files))

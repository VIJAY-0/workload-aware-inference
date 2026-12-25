import re
from pathlib import Path


def test_the_product_never_uses_experiments():
    for file in (Path(__file__).parents[2] / "rag").glob("*.py"):
        code = file.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+experiments\b", code, re.M), file.name
        assert file.name == "store.py" or "sqlite3" not in code, f"{file.name} should go through store.py"

"""Every text file the package reads or writes names its encoding.

Without ``encoding=``, Python uses the platform default, which on Windows is a legacy code
page: non-ASCII feature names, model names or report text would fail or be garbled."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "robustera"
TEXT_IO = {"read_text", "write_text", "open"}
NOT_FILES = {"webbrowser", "zipfile", "tarfile", "gzip", "os", "io", "np", "Image"}


def _missing_encoding(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name not in TEXT_IO:
            continue
        if isinstance(func, ast.Attribute) and getattr(func.value, "id", None) in NOT_FILES:
            continue
        if any(kw.arg in ("encoding", None) for kw in node.keywords):
            continue
        mode_args = node.args[1:2] if isinstance(func, ast.Name) else node.args[:1]
        modes = [kw.value for kw in node.keywords if kw.arg == "mode"] + mode_args
        if name == "open" and any(
            isinstance(m, ast.Constant) and isinstance(m.value, str) and "b" in m.value
            for m in modes
        ):
            continue  # binary mode
        found.append(f"{path.relative_to(SRC.parent)}:{node.lineno}")
    return found


@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")), ids=lambda p: p.name)
def test_text_io_names_its_encoding(path):
    assert _missing_encoding(path) == []

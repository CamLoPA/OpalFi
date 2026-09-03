from __future__ import annotations

import re
from pathlib import Path


def test_release_has_no_private_infrastructure_markers() -> None:
    root = Path(__file__).resolve().parents[1]
    suffixes = {".py", ".m", ".md", ".yaml", ".toml", ".txt"}
    forbidden = (
        "c:" + "\\users\\",
        "/" + "root" + "/",
        "seeta" + "cloud",
        "pass" + "word",
        "ssh" + " -p",
        "source" + "_snapshot",
        "remote" + "_work",
        "匿" + "名",
        "盲" + "审",
    )
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in suffixes:
            text = path.read_text(encoding="utf-8").lower()
            for marker in forbidden:
                assert marker not in text, f"{marker!r} appears in {path.relative_to(root)}"
            assert re.search(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", text) is None
            assert re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text) is None


def test_release_has_no_alternate_geometry_or_selector_switch() -> None:
    root = Path(__file__).resolve().parents[1]
    forbidden = (
        "pom" + "_use_geometry_in_motion",
        "anchor" + "_shared_score_head",
        "operator" + "_regressor",
    )
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".py", ".yaml", ".md"}:
            text = path.read_text(encoding="utf-8")
            for marker in forbidden:
                assert marker not in text

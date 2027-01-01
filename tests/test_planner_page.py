"""Checks of the planner's page that read its script, without a browser."""

import re
from pathlib import Path

import pytest

import hyplan.planner

SCRIPT = (Path(hyplan.planner.__file__).parent / "static/planner.js").read_text(encoding="utf-8")


def test_svg_colors_are_escaped():
    """The plots are HTML text, and a color can come from someone else's file."""
    drawn = re.findall(r'(?:stroke|fill|href)="\$\{([^"}]*)', SCRIPT)
    assert sum("color" in value for value in drawn) >= 7
    assert [value for value in drawn if re.search("color|picture", value) and not value.startswith("esc(")] == []


def test_page_replaces_a_color_it_cannot_draw():
    assert "if (!/^#[0-9a-f]{6}$/i.test(f.color)) f.color =" in SCRIPT


def test_save_as_asks_for_a_name_first():
    """A save without a name writes to the open file."""
    body = SCRIPT[SCRIPT.index("async function save(as)"):SCRIPT.index("function openDialog()")]
    unnamed = body.index('call("save", {})')
    assert body.index("if (!as) {") < unnamed < body.index("dialog({")
    assert body.count('call("save"') == 2


def test_each_projection_text_gets_its_own_code():
    """OpenLayers ignores a second definition of a code it knows."""
    assert not re.search(r'"HYPLAN:\d', SCRIPT)


def test_waiting_moves_go_before_other_changes():
    """After a delete, the numbers in a waiting move would mean other points."""
    for start in ("async function run(", "async function save("):
        body = SCRIPT[SCRIPT.index(start):]
        assert 0 < body.index("sendMoves();") < body.index("await call(")


def test_requests_exist_in_python():
    pytest.importorskip("anywidget")
    from hyplan.planner.widget import _QUESTIONS, EDIT_NAMES, Planner

    asked = set(re.findall(r'\b(?:call|run)\("(\w+)"', SCRIPT))
    asked |= set(re.findall(r'\], "(\w+)", (?:\{|\(v\))', SCRIPT))
    assert {"move", "save", "delete", "add_releases"} <= asked
    unknown = {op for op in asked if op not in EDIT_NAMES and op not in _QUESTIONS and not hasattr(Planner, f"_on_{op}")}
    assert unknown == set()

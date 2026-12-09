"""The canon scorecard is generated from pattern files and matches them."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("canon_scorecard", ROOT / "tools/canon_scorecard.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def test_scorecard_lists_every_pattern_and_check():
    from kinship_shared.canon_loader import load_canon
    nodes = load_canon(ROOT / "canon/patterns")
    text = sc.build(ROOT / "canon/patterns")
    for n in nodes.values():
        assert n.name in text
        for c in n.checks:
            assert f"`{c.id}`" in text
    assert "not run yet" in text            # Taylor's law has no result until the NEON token exists


def test_committed_scorecard_is_current():
    assert (ROOT / "canon/SCORECARD.md").read_text() == sc.build(ROOT / "canon/patterns")

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multiway_ab import report, saved_decks  # noqa: E402


def test_saved_decks_drops_a_line_cut_off_by_a_crash(tmp_path):
    f = tmp_path / "a.jsonl"
    assert saved_decks(f) == []
    whole = json.dumps({"deck": 0, "hands": []}) + "\n"
    f.write_text(whole + '{"deck": 1, "ha', encoding="utf-8")
    assert [d["deck"] for d in saved_decks(f)] == [0]
    assert f.read_text(encoding="utf-8") == whole  # so that appending goes on cleanly


def test_report_without_the_plain_search(tmp_path, capsys):
    f = tmp_path / "soft.jsonl"
    decks = [
        {"deck": 0, "dealt": 6, "hands": [{"rotation": 0, "rule": 2, "reads": 10}]},
        {"deck": 1, "dealt": 6, "hands": [{"rotation": 1, "rule": 0, "reads": -4}]},
    ]
    f.write_text("".join(json.dumps(d) + "\n" for d in decks), encoding="utf-8")
    report([f])
    out = capsys.readouterr().out
    # (8 - 4) chips = 2 bb over two multiway hands, twelve dealt
    assert "reads - rule: +1.00" in out and "+16.7 bb/100 over all hands" in out
    assert "search" not in out

"""M6 and M7 smoke tests: the CLI and the app on the sample match."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from cs2eval.cli import main

APP = Path(__file__).parents[1] / "app/streamlit_app.py"


def test_cli_writes_report(sample_path, tmp_path, capsys):
    out = tmp_path / "r.html"
    assert main(["analyze", str(sample_path), "-o", str(out)]) == 0
    assert out.stat().st_size > 1_000_000
    assert "WPA" in capsys.readouterr().out


def test_cli_missing_and_wrong_files(tmp_path):
    assert main(["analyze", str(tmp_path / "none.dem")]) == 2
    (tmp_path / "a.txt").write_text("x")
    assert main(["analyze", str(tmp_path / "a.txt")]) == 1


def test_app_shows_the_sample_report():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception and not app.error
    assert [s.value for s in app.subheader] == ["Players", "Plays", "Biggest swings", "Eval graph", "WPA per round"]
    app.select_slider[0].set_value(3).run()
    assert not app.exception

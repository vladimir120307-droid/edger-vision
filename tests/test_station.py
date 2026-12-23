"""The parts of the station that need no pictures."""

from pathlib import Path

import pytest

from edger_vision import cli, telegram
from edger_vision.optimise import Cut, Machine, Plan, Product
from edger_vision.station import Outcome, Station, read_list, write_list

ROOT = Path(__file__).parents[1]
HEAD = "name,thickness,width,lengths,price,wane,wane_share,need\n"


def test_list_survives_writing_and_reading():
    products = cli._products(None)
    assert len(products) == 25 and read_list(write_list(products)) == products
    assert (ROOT / "examples/cutting_list.csv").read_text() == (ROOT / "edger_vision/cutting_list.csv").read_text()


@pytest.mark.parametrize(
    "line, message",
    [("A,50,150,3000,x,,,", "line 2"), ("A,50,150,,200,,,", "line 2"), ("A,50,-1,3000,200,,,", "above zero")],
)
def test_mistakes_in_the_list_are_named(line, message):
    with pytest.raises(ValueError, match=message):
        read_list(HEAD + line)


def test_pieces_are_counted_down():
    a, b = Product("A", 50, 150, (3000.0,), 300, need=2), Product("B", 50, 100, (3000.0,), 250)
    s = Station([], [a, b], None, None)
    plan = Plan(0, 0, (Cut(a, 0, 0, 3000, 1), Cut(b, 154, 0, 3000, 1)), (-2, 152, 256), (0, 0), 2, 1)
    s.book(Outcome(1, None, plan, [], 0, {}))
    s.book(Outcome(2, None, plan, ["left to the operator"], 0, {}))
    assert [p.need for p in s.products] == [1, None]


def test_more_blades_than_the_telegram_holds():
    with pytest.raises(ValueError, match="6 blades"):
        Station([], [], None, None, Machine(blades=7))


def test_telegram_description_is_up_to_date():
    assert (ROOT / "docs/telegram.md").read_text(encoding="utf-8") == telegram.describe()


def test_mistakes_in_the_settings_are_named(tmp_path):
    settings = tmp_path / "station.toml"
    settings.write_text('[plc]\nhost = "x"\n')
    with pytest.raises(SystemExit, match="station.toml"):
        cli.main(["run", str(settings)])


def test_prints_for_the_calibration(tmp_path):
    cli.main(["targets", str(tmp_path)])
    assert len(list(tmp_path.glob("*.png"))) == 1 + 42 + 16

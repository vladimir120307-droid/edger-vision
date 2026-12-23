"""From pictures to telegram on the simulated machine, where the true edges are known."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from conftest import errors

from edger_vision import telegram as tg
from edger_vision.cli import _products
from edger_vision.measure import NoBoard, measure
from edger_vision.plc import connect
from edger_vision.server import Screen
from edger_vision.sim.line import SimLine
from edger_vision.sim.plc import SimPlc
from edger_vision.sim.render import true_cameras
from edger_vision.station import Station

LINE = SimLine(mishaps=True)


@pytest.fixture
def station(watches):
    return Station(watches, _products(None), LINE.grab, LINE.thickness)


def test_calibrated_cameras_see_the_machine_in_the_right_place(watches):
    for watch, true in zip(watches, true_cameras()):
        x = np.linspace(true.centre[0] - 1000, true.centre[0] + 1000, 21)
        y = np.linspace(-280, 280, 9)
        points = np.stack([*np.meshgrid(x, y), np.zeros((9, 21))], axis=-1).reshape(-1, 3)
        for z in (0.0, 100.0):
            points[:, 2] = z
            found = watch.camera.at_height(true.project(points), z)
            assert np.abs(found[:, 1] - points[:, 1]).max() < 0.2


@pytest.mark.parametrize("number", [1, 2, 3])
def test_edges_and_cuts(station, number):
    out = station.work(number)
    true = LINE.board(number)
    assert not out.trouble
    outer, clean = errors(out.board, true)
    assert np.quantile(outer, 0.99) < 1 and np.quantile(clean, 0.99) < 1
    ends = [true.x0, true.x0 + true.length * np.cos(true.angle)]
    assert out.board.ends == pytest.approx(ends, abs=3)
    assert out.plan.cuts
    sent = tg.unpack(tg.RESULT, tg.pack(tg.RESULT, out.telegram))
    assert sent["status"] == tg.CUT and sent["pieces"] == len(out.plan.cuts)
    assert station.products[sent["product_1"] - 1] == out.plan.cuts[0].product


def test_frame_markers_undo_a_knock(watches):
    """The bracket of a camera turns by 0.05 degrees. Without the correction the edges are millimetres off."""
    line = SimLine(knock=0.05, seed=40)
    shots, thickness, true = line.grab(1), line.thickness(1), line.board(1)
    stale = measure(shots, [w.camera for w in watches], thickness)
    fresh = measure(shots, [w.correct(s)[0] for w, s in zip(watches, shots)], thickness)
    before, after = (np.sqrt((errors(b, true)[0] ** 2).mean()) for b in (stale, fresh))
    assert before > 0.8 and after < 0.4


def test_doubtful_boards_go_to_the_operator(station):
    out = station.work(6)  # sticks out of the picture
    assert "the board reaches out of the picture" in out.trouble
    assert out.telegram["status"] == tg.BY_HAND and "blade_1" not in out.telegram


def test_hidden_frame_markers_go_to_the_operator(station):
    shots = [s.copy() for s in LINE.grab(1)]
    shots[1][:, :260] = 0
    shots[1][:, -260:] = 0
    station.grab = lambda _: shots
    out = station.work(1)
    assert out.by_hand and out.trouble[0].startswith("camera 2: ")


def test_empty_conveyor(station):
    shots = LINE.shot(None, np.random.default_rng(0))
    with pytest.raises(NoBoard):
        measure(shots, [w.camera for w in station.watches], 50)
    station.grab, station.thickness = lambda _: shots, lambda _: 50.0
    out = station.work(1)
    assert out.telegram["status"] == tg.BY_HAND and out.picture.shape == (600, 4200)  # the operator still sees it


def call(url, body=None, **headers):
    data = None if body is None else json.dumps(body).encode()
    if data:
        headers = {"Content-Type": "application/json", **headers}
    with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=30) as r:
        return r.read()


def test_whole_station(station):
    """PLC, station and screen together, with a camera that fails once."""

    def grab(number):
        if number == 101:
            raise OSError("camera 1 does not answer")
        return LINE.grab(number)

    station.grab = grab
    screen, plc = Screen(station, port=0), SimPlc()
    link, stop = connect("modbus", "127.0.0.1", plc.port), threading.Event()
    thread = threading.Thread(target=station.run, args=(link, stop), daemon=True)
    thread.start()

    assert plc.ask(101)["status"] == tg.BY_HAND  # the saw gets an answer all the same
    answer = plc.ask(1, timeout=20)
    assert answer["status"] == tg.CUT and answer["board"] == 1

    state = json.loads(call(screen.url + "api/state?since=1"))
    assert state["result"]["number"] == 1 and len(state["result"]["plan"]["cuts"]) == answer["pieces"]
    assert call(screen.url + state["picture"])[:2] == b"\xff\xd8"
    assert b"<title>edger-vision" in call(screen.url)

    # A price typed in on the screen changes the cuts for this board and the list for the next one.
    products = state["products"]
    for p in products:
        p["price"] = 900 if p["width"] == 75 else 1
    settings = {"products": products, "machine": {**state["machine"], "blades": 6}}
    plan = json.loads(call(screen.url + "api/settings", settings, Origin=screen.url[:-1]))
    assert {products[c["line"]]["width"] for c in plan["cuts"]} == {75}
    assert station.machine.blades == 6 and station.products[0].price == 1

    for bad, headers, status in (
        (settings, {"Origin": "http://example.com"}, 403),
        ({**settings, "machine": {"blades": 9}}, {}, 400),
        ({**settings, "machine": {"kerf": 0}}, {}, 400),
    ):
        with pytest.raises(urllib.error.HTTPError) as e:
            call(screen.url + "api/settings", bad, **headers)
        assert e.value.code == status
    with pytest.raises(urllib.error.HTTPError):
        call(screen.url + "../cli.py")
    assert station.machine.blades == 6

    stop.set()
    thread.join(5)
    link.close()
    plc.close()
    screen.close()

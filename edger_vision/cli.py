"""edger-vision on the command line."""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
import threading
import time
import tomllib
import webbrowser
from pathlib import Path

HOME = Path.home() / ".edger-vision"


def _calibration(path: str | None) -> Path:
    """The calibration of the simulated machine is made once and kept."""
    from .sim.render import Shot, true_cameras
    from .sim.setup import calibrate
    from .station import save_calibration

    if path:
        return Path(path)
    file = HOME / "simulated-machine.json"
    if not file.exists():
        print("Calibrating the simulated cameras, once, about half a minute ...", flush=True)
        watches, report = calibrate(Shot(true_cameras()))
        file.parent.mkdir(parents=True, exist_ok=True)
        save_calibration(file, watches)
        for i, r in enumerate(report["cameras"], 1):
            print(f"  camera {i}: lens fits to {r['lens_px']} px, position to {r['place_px']} px")
    return file


def _products(path: str | None):
    from .station import read_list

    file = Path(path) if path else Path(__file__).parent / "cutting_list.csv"
    return read_list(file.read_text(encoding="utf-8-sig"))


def demo(args) -> None:
    from .plc import connect
    from .server import Screen
    from .sim.line import SimLine
    from .sim.plc import SimPlc
    from .station import Station, load_calibration

    line = SimLine(seed=args.seed, mishaps=True)
    station = Station(load_calibration(_calibration(args.calibration)), _products(args.list), line.grab, line.thickness)
    screen = Screen(station, args.port, simulated=True)
    sim = SimPlc(args.plc)
    link = connect(args.plc, "127.0.0.1", sim.port)
    threading.Thread(target=station.run, args=(link, threading.Event()), daemon=True).start()
    print(f"Boards are running. Open {screen.url}  (Ctrl+C stops)", flush=True)
    if not args.no_browser:
        webbrowser.open(screen.url)
    board = 0
    while args.boards is None or board < args.boards:
        screen.wait_until_running()
        board += 1
        began = time.monotonic()
        print(f"board {board}: {_says(sim.ask(board, timeout=20))}", flush=True)
        time.sleep(max(0.0, args.pause - (time.monotonic() - began)))


def plc(args) -> None:
    """The other end of the cable, for a station that has no PLC yet."""
    from .sim.plc import SimPlc

    sim = SimPlc(args.protocol, args.host, args.port)
    print(f"PLC simulator on {args.host}:{sim.port}, {args.protocol}. Waiting for the station ...", flush=True)
    board = 0
    while args.boards is None or board < args.boards:
        if not sim.pc_alive:
            time.sleep(0.1)
            continue
        board += 1
        answer = sim.ask(board, timeout=5)
        print(f"board {board}: {_says(answer)}", flush=True)
        time.sleep(args.pause)


def _says(answer: dict | None) -> str:
    if answer is None:
        return "no answer"
    return {1: f"{answer['pieces']} pieces, worth {answer['value']:.2f}", 2: "nothing to cut", 3: "by hand"}[
        answer["status"]
    ]


def bench(args) -> None:
    from . import bench as b

    summary = b.run(_calibration(args.calibration), _products(args.list), args.boards)
    print(b.table(summary))
    if args.json:
        b.save(summary, args.json)


def targets(args) -> None:
    """Prints for the calibration: the board for the lens, markers for the beam and for the frame."""
    import cv2

    from .calibrate import BEAM_DICT, FRAME_DICT, lens_board
    from .layout import Layout

    out = Path(args.folder)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "lens-board-900x540mm.png"), lens_board().generateImage((9000, 5400), marginSize=0))
    frame = Layout()
    for name, dictionary, ids, mm in (("beam", BEAM_DICT, range(42), 80), ("frame", FRAME_DICT, frame.markers(), 45)):
        for i in ids:
            img = cv2.copyMakeBorder(
                cv2.aruco.generateImageMarker(dictionary, i, 800), *[120] * 4, cv2.BORDER_CONSTANT, value=255
            )
            cv2.imwrite(str(out / f"{name}-{i:02d}-{mm}mm.png"), img)
    print(f"Prints are in {out}. The number in a file name is the length of the black square or of the whole board.")


def calibrate(args) -> None:
    """From a folder of pictures to calibration.json."""
    import csv

    import cv2

    from .calibrate import CalibrationError, Watch, lens, marker_corners, place
    from .station import save_calibration

    folder = Path(args.folder)

    def picture(path):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise CalibrationError(f"cannot read {path}")
        return img

    where: dict[float, dict] = {}
    with open(folder / "beam.csv", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            at = [float(row[k]) for k in "xyz"]
            where.setdefault(at[2], {})[int(row["marker"])] = marker_corners(at, float(row["size"]))
    watches = []
    for cam in sorted(p for p in folder.iterdir() if p.is_dir()):
        shots = [picture(p) for p in sorted((cam / "lens").glob("*.*"))]
        if not shots:
            raise CalibrationError(f"no pictures in {cam / 'lens'}")
        K, dist, rms = lens(shots)
        views = [(picture(cam / f"beam-{z:g}.png"), marks) for z, marks in where.items()]
        camera, off = place(shots[0].shape[::-1], K, dist, views)
        watches.append(Watch.start(camera, picture(cam / "empty.png")))
        print(
            f"{cam.name}: lens fits to {rms:.3f} px, position to {off:.3f} px, {len(watches[-1].marks)} frame markers"
        )
    save_calibration(args.out, watches)
    print(f"Saved {args.out}")


def run(args) -> None:
    """The real machine: cameras and laser come from functions named in the settings."""
    from .layout import Layout
    from .optimise import Machine
    from .plc import connect
    from .server import Screen
    from .station import Station, load_calibration

    file = Path(args.settings)
    settings = tomllib.loads(file.read_text(encoding="utf-8"))
    sys.path.insert(0, str(file.parent.resolve()))

    def device(name):
        module, function = settings["devices"][name].split(":")
        return getattr(importlib.import_module(module), function)

    def table(kind, name):
        return kind(**{k: tuple(v) if isinstance(v, list) else v for k, v in settings.get(name, {}).items()})

    try:
        plc = settings["plc"]
        station = Station(
            load_calibration(file.parent / settings["files"]["calibration"]),
            _products(file.parent / settings["files"]["cutting_list"]),
            device("cameras"),
            device("laser"),
            table(Machine, "machine"),
            table(Layout, "layout"),
        )
    except (KeyError, TypeError) as e:
        raise ValueError(f"{file}: {e}") from None
    screen = Screen(station, settings.get("screen", {}).get("port", 8765))
    print(f"The screen is at {screen.url}", flush=True)
    while True:
        try:
            link = connect(plc["protocol"], plc["host"], plc["port"])
            screen.linked(True)
            station.run(link, threading.Event())
        except OSError as e:
            screen.linked(False)
            logging.warning("PLC: %s, trying again in 2 s", e)
            time.sleep(2)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="edger-vision", description=__doc__)
    sub = ap.add_subparsers(required=True, metavar="command")

    def command(name, fn, help):
        p = sub.add_parser(name, help=help, description=help)
        p.set_defaults(fn=fn)
        return p

    p = command("demo", demo, "run boards on a simulated machine and show them in the browser")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--plc", choices=["modbus", "tcp"], default="modbus")
    p.add_argument("--pause", type=float, default=6.0, help="seconds between two boards")
    p.add_argument("--boards", type=int, help="stop after this many")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-browser", action="store_true")
    q = command("bench", bench, "compare measured edges and cuts with the truth on simulated boards")
    q.add_argument("--boards", type=int, default=60)
    q.add_argument("--json", help="also write the numbers to this file")
    for x in (p, q):
        x.add_argument("--list", help="cutting list, CSV")
        x.add_argument("--calibration", help="calibration of the simulated cameras")
    p = command("targets", targets, "write the prints needed for a calibration")
    p.add_argument("folder")
    p = command("calibrate", calibrate, "make calibration.json from a folder of pictures")
    p.add_argument("folder")
    p.add_argument("--out", default="calibration.json")
    p = command("plc", plc, "stand in for the PLC while there is none")
    p.add_argument("--protocol", choices=["modbus", "tcp"], default="modbus")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=1502)
    p.add_argument("--pause", type=float, default=6.0, help="seconds between two boards")
    p.add_argument("--boards", type=int, help="stop after this many")
    p = command("run", run, "serve a real machine")
    p.add_argument("settings", help="TOML file, see examples/station.toml")
    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as e:
        sys.exit(f"edger-vision: {e}")


if __name__ == "__main__":
    main()

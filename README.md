# edger-vision

Two cameras look down on a sawn board. The program finds its edges, picks the cuts worth the most and tells the PLC where the blades go.

**[Try it in the browser](https://vladimir120307-droid.github.io/edger-vision/)**. Change a price and watch the cuts move.

![A board rolls in, its edges are found and three pieces are placed. Then a price goes up and the cuts change](docs/demo.gif)

A board fresh from the log still has round, barky sides, so its upper face is narrower than the lower one. An edger takes the sides off with a few parallel blades. Where they go decides how much of the board can be sold as good timber, and there are a couple of seconds to decide it.

Everything here was built and tested on simulated pictures. It hasn't run on a real machine yet, and [some things are missing](#what-it-doesnt-do) for that.

## Run it

Python 3.11 or newer.

```bash
git clone https://github.com/vladimir120307-droid/edger-vision
cd edger-vision
pip install .
edger-vision demo
```

The demo simulates the cameras, the thickness laser and the PLC, sends a board every six seconds and opens the operator's screen. The first start takes half a minute longer, because the simulated cameras get calibrated too.

## How good it is

`edger-vision bench` saws boards from virtual logs, photographs them and compares the result with the true edges. Between calibration and measurement the cameras get knocked a little. Sixty boards:

|  | typical error | 99 of 100 points | within 1 mm |
| --- | ---: | ---: | ---: |
| Edge of the clean face | 0.14 mm | 0.34 mm | 99.98 % |
| Outer edge | 0.18 mm | 0.28 mm | 99.8 % |
| Outer edge, knocked cameras not corrected | 0.57 mm | 1.44 mm | 92.9 % |
| Ends of the board | 0.44 mm | 1.56 mm | 97.5 % |

- The cuts are worth 2.6 % more than taking the best piece first, and 0.8 % less than the best cuts for the true edges.
- None of the 84 pieces has more than a millimetre of wane beyond what its product allows.
- From pictures to cuts takes half a second on a Core i7-14700F, 0.8 at worst.

A simulator only knows the dirt its author thought of. Mine has knots, bark, sawdust, splinters, worn chains, stray daylight and sensor noise. Real boards will have something else, so expect worse numbers at first.

## How it works

**Two lamps instead of one.** A light bar flashes from the left, then one from the right. The flat face looks the same in both pictures. The round side is bright in one and dark in the other, whatever the colour of the wood. That finds the edge of the clean face even where a dark knot or a strip of bark hides it from the eye.

**The whole edge at once.** Each edge is traced from end to end with dynamic programming, then refined to a fraction of a pixel. A splinter can't pull a single spot away.

**Markers on the frame.** If a camera bracket turns by a twentieth of a degree, the board seems to move by almost 2 mm. Small markers bolted to the machine are in every picture and show how far the camera has moved.

**All cuts, not the first good one.** The positioners can turn the board a little. For every angle in steps of 0.05° and every position in steps of 0.5 mm the program looks up the longest piece of each product, then finds the best row of pieces for the number of blades. The tests compare this with trying every row one by one.

**No guessing.** If an edge is hard to see, the board sticks out of the picture, a camera fails or has moved too far, the PLC gets "by hand" and the operator decides.

## On a real machine

You need two area cameras, a light bar on each side, something that measures thickness, and a PLC with Modbus TCP or plain TCP.

1. `edger-vision targets prints` writes the markers to print: a board for the lens, a beam with markers and the markers for the frame.
2. Photograph them and measure where the beam markers are. `python -m edger_vision.sim.setup pictures` writes an example of the folder.
3. `edger-vision calibrate pictures --out calibration.json`
4. Write two functions, one that returns the pictures and one that returns the thickness. [`examples/devices.py`](examples/devices.py) shows what they have to return.
5. Fill in [`examples/station.toml`](examples/station.toml) and start `edger-vision run station.toml`.

To see steps 3 to 5 without a machine:

```bash
python -m edger_vision.sim.setup pictures
edger-vision calibrate pictures --out examples/calibration.json
edger-vision plc                         # stands in for the PLC
edger-vision run examples/station.toml   # in a second terminal
```

[`docs/telegram.md`](docs/telegram.md) lists every byte and register for the PLC programmer. The Modbus side is tested against [pymodbus](https://github.com/pymodbus-dev/pymodbus).

The cutting list is a CSV file with thickness, width, allowed lengths, price, how much wane is allowed on how much of the length, and how many pieces are still needed. It can be changed on the screen between two boards.

## What it doesn't do

- There is no camera driver. Every manufacturer has its own, so that is one of the two functions you write.
- The narrow face has to lie up, and the board has to lie still while the lamps flash.
- Knots and cracks aren't graded.
- Each strip between two blades gives one piece. Two short ones behind each other aren't considered.
- If the last piece of an order fits twice into a board, it is cut twice.

## Inside

| Path | What's there |
| --- | --- |
| `measure.py` | from pictures to edges in millimetres |
| `calibrate.py`, `camera.py` | lens, position, and the frame markers that catch a moved camera |
| `optimise.py` | the cuts. Needs only NumPy, so the demo page runs the same file in the browser |
| `station.py`, `plc.py`, `telegram.py` | from trigger to answer |
| `server.py`, `ui/` | the operator's screen |
| `sim/` | virtual logs, cameras and PLC |

```bash
pip install -e .[dev]
pytest
```

MIT. The screen uses the [Barlow](https://github.com/jpt/barlow) font under the SIL Open Font License.

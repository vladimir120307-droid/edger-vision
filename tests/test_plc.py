"""The Modbus client and the simulated PLC are each checked against pymodbus, not only against each other."""

import asyncio
import socket
import threading
import time

import pytest

from edger_vision import telegram as tg
from edger_vision.optimise import Cut, Plan, Product
from edger_vision.plc import ModbusClient, ModbusLink, PlcError, connect
from edger_vision.sim.plc import SimPlc

pymodbus = pytest.importorskip("pymodbus")

A = Product("A", 50, 150, (3000.0,), 300)
B = Product("B", 50, 100, (2400.0,), 250)
PLAN = Plan(
    0.01,
    -120.0,
    (Cut(B, 0, 200, 2400, 3), Cut(A, 104, 100, 3000, 6.75)),
    (-129.0, -25.0, 129.0),
    (3.25, -7.5),
    9.75,
    1.2,
)


def test_crc_matches_the_known_check_value():
    assert tg.crc16(b"123456789") == 0x4B37


def test_result_survives_the_trip():
    values = tg.result(7, 123456, 50.2, (61.2, 3702.8), PLAN, [A, B])
    back = tg.unpack(tg.RESULT, tg.pack(tg.RESULT, values))
    assert back["board"] == 123456 and back["counter"] == 7 and back["status"] == tg.CUT
    assert [back[f"blade_{i}"] for i in range(1, 7)] == [-129.0, -25.0, 129.0, 0, 0, 0]
    assert (back["product_1"], back["product_2"], back["product_3"]) == (2, 1, 0)
    assert back["shift_a"] == pytest.approx(3.2, abs=0.05) and back["shift_b"] == -7.5
    assert back["piece_length_2"] == 3000 and back["value"] == 9.75


def test_damaged_telegram_is_refused():
    data = bytearray(tg.pack(tg.RESULT, tg.result(7, 1, 50, (0, 1), PLAN, [A, B])))
    data[10] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        tg.unpack(tg.RESULT, bytes(data))


def test_number_that_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="blade_1"):
        tg.pack(tg.RESULT, {"blade_1": 5000})


def test_no_plan_means_by_hand():
    values = tg.result(1, 5, 50, (10, 3000), None, [A, B])
    assert values["status"] == tg.BY_HAND and "blades" not in values


@pytest.fixture
def foreign_server():
    from pymodbus.datastore import ModbusDeviceContext, ModbusSequentialDataBlock, ModbusServerContext
    from pymodbus.server import ModbusTcpServer

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    block = ModbusSequentialDataBlock(1, list(range(200)))
    loop = asyncio.new_event_loop()
    started = threading.Event()

    async def serve():
        context = ModbusServerContext(devices=ModbusDeviceContext(hr=block), single=True)
        server = ModbusTcpServer(context, address=("127.0.0.1", port))
        task = asyncio.create_task(server.serve_forever())
        await asyncio.sleep(0.2)
        started.set()
        try:
            await task
        except asyncio.CancelledError:
            pass

    t = threading.Thread(target=lambda: loop.run_until_complete(serve()), daemon=True)
    t.start()
    assert started.wait(5)
    yield port, block
    loop.call_soon_threadsafe(lambda: [x.cancel() for x in asyncio.all_tasks(loop)])
    t.join(5)


def test_client_against_pymodbus_server(foreign_server):
    port, block = foreign_server
    c = ModbusClient("127.0.0.1", port)
    assert c.read(10, 4) == [10, 11, 12, 13]
    c.write(100, [1, 65535, 7])
    assert c.read(99, 5) == [99, 1, 65535, 7, 103]
    assert block.getValues(101, 3) == [1, 65535, 7]
    with pytest.raises(PlcError, match="unknown address"):
        c.read(500, 2)
    c.close()


def test_simulated_plc_against_pymodbus_client():
    from pymodbus.client import ModbusTcpClient

    plc = SimPlc()
    c = ModbusTcpClient("127.0.0.1", port=plc.port)
    assert c.connect()
    assert not c.write_registers(20, [5, 6, 7]).isError()
    assert c.read_holding_registers(20, count=3).registers == [5, 6, 7]
    assert c.read_holding_registers(500, count=3).isError()
    c.close()
    plc.close()


@pytest.mark.parametrize("protocol", ["modbus", "tcp"])
def test_trigger_and_answer(protocol):
    plc = SimPlc(protocol)
    link = connect(protocol, "127.0.0.1", plc.port)

    def pc():
        for _ in range(3):
            t = link.wait(5)
            link.send(tg.result(t["counter"], t["board"], 50, (50, 3700), PLAN, [A, B]))

    thread = threading.Thread(target=pc, daemon=True)
    thread.start()
    for board in (70001, 70002, 70003):
        got = plc.ask(board)
        assert got["board"] == board and got["blades"] == 3 and got["blade_3"] == 129.0
    thread.join(5)
    link.close()
    plc.close()


def test_plc_notices_a_dead_pc():
    plc = SimPlc()
    link = ModbusLink("127.0.0.1", plc.port)
    time.sleep(0.7)
    assert plc.pc_alive
    link.close()
    time.sleep(1.2)
    assert not plc.pc_alive
    assert plc.ask(1, timeout=0.2) is None
    plc.close()

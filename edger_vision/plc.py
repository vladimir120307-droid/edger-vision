"""The two ways to talk to the PLC: Modbus TCP and plain TCP telegrams.

Both do the same: wait for a trigger, send back a result, show that the PC is alive. The PLC sorts
boards by hand when the sign of life stops, so a crash here never leaves the saw waiting.
"""

from __future__ import annotations

import logging
import socket
import struct
import threading
import time

from . import telegram as tg

log = logging.getLogger(__name__)

# Modbus holding registers
ALIVE_PLC, FROM_PLC = 0, 1  # sign of life, then the trigger telegram
ALIVE_PC, TO_PLC = 100, 101  # sign of life, then the result telegram
BEAT = 0.25  # seconds between signs of life


class PlcError(OSError):
    pass


def receive(sock: socket.socket, n: int) -> bytes:
    data = b""
    while len(data) < n:
        got = sock.recv(n - len(data))
        if not got:
            raise PlcError("the other side closed the connection")
        data += got
    return data


class ModbusClient:
    """Reads and writes holding registers, functions 3 and 16."""

    ERRORS = {1: "unknown function", 2: "unknown address", 3: "wrong value", 4: "device failure", 6: "device busy"}

    def __init__(self, host: str, port: int = 502, unit: int = 1, timeout: float = 1.0):
        self.unit = unit
        self.number = 0
        self.lock = threading.Lock()
        self.sock = socket.create_connection((host, port), timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        self.sock.close()

    def _ask(self, request: bytes) -> bytes:
        with self.lock:
            self.number = (self.number + 1) & 0xFFFF
            self.sock.sendall(struct.pack(">HHHB", self.number, 0, len(request) + 1, self.unit) + request)
            number, protocol, length, _ = struct.unpack(">HHHB", receive(self.sock, 7))
            answer = receive(self.sock, length - 1)
        if number != self.number or protocol != 0:
            raise PlcError("the answer does not belong to the question")
        if answer[0] & 0x80:
            raise PlcError(f"Modbus error {answer[1]}: {self.ERRORS.get(answer[1], 'unknown')}")
        if answer[0] != request[0]:
            raise PlcError("the answer is for another function")
        return answer[1:]

    def read(self, address: int, count: int) -> list[int]:
        answer = self._ask(struct.pack(">BHH", 3, address, count))
        if answer[0] != 2 * count or len(answer) != 2 * count + 1:
            raise PlcError("the answer has the wrong length")
        return list(struct.unpack(f">{count}H", answer[1:]))

    def write(self, address: int, values) -> None:
        values = list(values)
        self._ask(struct.pack(f">BHHB{len(values)}H", 16, address, len(values), 2 * len(values), *values))


class _Alive(threading.Thread):
    """Calls beat() every quarter of a second, also while a board is being worked out."""

    def __init__(self, beat):
        super().__init__(daemon=True, name="sign of life")
        self.beat, self.stop, self.error = beat, threading.Event(), None
        self.start()

    def run(self):
        while not self.stop.wait(BEAT):
            try:
                self.beat()
            except (OSError, ValueError) as e:
                self.error = e
                return


class ModbusLink:
    """The PLC is the server. This side polls the trigger and writes the result."""

    def __init__(self, host: str, port: int = 502, unit: int = 1, poll: float = 0.01):
        self.client = ModbusClient(host, port, unit)
        self.poll = poll
        self.beats = 0
        self.last = self._trigger()["counter"]
        self.alive = _Alive(self._beat)

    def _beat(self):
        self.beats = (self.beats + 1) & 0xFFFF
        self.client.write(ALIVE_PC, [self.beats])

    def _trigger(self) -> dict:
        return tg.unpack(tg.TRIGGER, tg.from_registers(self.client.read(FROM_PLC, tg.size(tg.TRIGGER) // 2)))

    def wait(self, timeout: float | None = None) -> dict | None:
        """The next trigger, or None if none came in time."""
        end = None if timeout is None else time.monotonic() + timeout
        while end is None or time.monotonic() < end:
            if self.alive.error:
                raise PlcError(f"lost the PLC: {self.alive.error}")
            t = self._trigger()
            if t["counter"] != self.last:
                # The PLC may still be writing the number of the board: read until it stands still.
                while (again := self._trigger()) != t:
                    t = again
                self.last = t["counter"]
                return t
            time.sleep(self.poll)
        return None

    def send(self, values: dict) -> None:
        words = tg.registers(tg.pack(tg.RESULT, values))
        self.client.write(TO_PLC, words[:-1])
        self.client.write(TO_PLC + len(words) - 1, words[-1:])

    def close(self):
        self.alive.stop.set()
        self.client.close()


class TcpLink:
    """Plain telegrams of fixed length behind a header of four bytes: "EV", type, 0."""

    LIFE, TRIGGER, RESULT = 0, 1, 2

    def __init__(self, host: str, port: int = 2000):
        self.sock = socket.create_connection((host, port), 1.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.lock = threading.Lock()
        self.alive = _Alive(lambda: self._send(self.LIFE, b""))

    def _send(self, kind: int, body: bytes) -> None:
        with self.lock:
            self.sock.sendall(struct.pack(">2sBB", b"EV", kind, 0) + body)

    def wait(self, timeout: float | None = None) -> dict | None:
        self.sock.settimeout(timeout)
        try:
            head = self.sock.recv(1)
        except TimeoutError:
            return None
        self.sock.settimeout(1.0)
        if not head:
            raise PlcError("the PLC closed the connection")
        magic, kind, _ = struct.unpack(">2sBB", head + receive(self.sock, 3))
        if magic != b"EV" or kind != self.TRIGGER:
            raise PlcError("the PLC sent something that is not a trigger")
        return tg.unpack(tg.TRIGGER, receive(self.sock, tg.size(tg.TRIGGER)))

    def send(self, values: dict) -> None:
        self._send(self.RESULT, tg.pack(tg.RESULT, values))

    def close(self):
        self.alive.stop.set()
        self.sock.close()


def connect(protocol: str, host: str, port: int):
    if protocol == "modbus":
        return ModbusLink(host, port)
    if protocol == "tcp":
        return TcpLink(host, port)
    raise ValueError(f"unknown protocol {protocol!r}, use modbus or tcp")

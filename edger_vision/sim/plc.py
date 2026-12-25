"""A PLC that sends boards and checks what comes back, for Modbus TCP and for plain telegrams."""

from __future__ import annotations

import socket
import struct
import threading
import time

from .. import telegram as tg
from ..plc import ALIVE_PC, BEAT, FROM_PLC, TO_PLC, TcpLink, receive

WORDS = tg.size(tg.RESULT) // 2


class SimPlc:
    """`ask` announces a board and returns the answer, or None if the PC stays silent."""

    def __init__(self, protocol: str = "modbus", host: str = "127.0.0.1", port: int = 0):
        self.protocol = protocol
        self.registers = [0] * 200
        self.counter = 0
        self.last_life = 0.0
        self.answer: dict | None = None
        self.news = threading.Condition()
        self.peer: socket.socket | None = None
        self.server = socket.create_server((host, port))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True, name="plc").start()

    def _accept(self):
        while True:
            try:
                sock, _ = self.server.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.news:
                self.peer = sock
                self.news.notify_all()
            serve = self._modbus if self.protocol == "modbus" else self._telegrams
            threading.Thread(target=self._until_closed, args=(serve, sock), daemon=True).start()

    @staticmethod
    def _until_closed(serve, sock):
        try:
            while True:
                serve(sock)
        except OSError:
            sock.close()

    @property
    def pc_alive(self) -> bool:
        return time.monotonic() - self.last_life < 4 * BEAT

    def ask(self, board: int, timeout: float = 5.0) -> dict | None:
        with self.news:
            self.answer = None
            self.counter = self.counter % 0xFFFF + 1
            data = tg.pack(tg.TRIGGER, {"counter": self.counter, "board": board})
            if self.protocol == "modbus":
                words = tg.registers(data)
                self.registers[FROM_PLC : FROM_PLC + len(words)] = words
            else:
                # The PC may have connected a moment ago and not be accepted yet.
                if not self.news.wait_for(lambda: self.peer, timeout):
                    return None
                self.peer.sendall(struct.pack(">2sBB", b"EV", TcpLink.TRIGGER, 0) + data)
            self.news.wait_for(lambda: self.answer is not None, timeout)
            return self.answer

    def _take(self, data: bytes):
        values = tg.unpack(tg.RESULT, data)
        with self.news:
            if values["counter"] == self.counter:
                self.answer = values
                self.news.notify_all()

    def _modbus(self, sock):
        number, _, length, unit = struct.unpack(">HHHB", receive(sock, 7))
        body = receive(sock, length - 1)
        function, address, count = struct.unpack(">BHH", body[:5])

        def reply(data: bytes):
            sock.sendall(struct.pack(">HHHB", number, 0, len(data) + 1, unit) + data)

        if function not in (3, 16):
            return reply(bytes([function | 0x80, 1]))
        if address + count > len(self.registers) or not 0 < count <= 125:
            return reply(bytes([function | 0x80, 2]))
        if function == 3:
            values = self.registers[address : address + count]
            return reply(struct.pack(f">BB{count}H", 3, 2 * count, *values))
        self.registers[address : address + count] = struct.unpack(f">{count}H", body[6:])
        reply(struct.pack(">BHH", 16, address, count))
        if address <= ALIVE_PC < address + count:
            self.last_life = time.monotonic()
        if address <= TO_PLC + WORDS - 1 < address + count:  # the counter came: the result is complete
            self._take(tg.from_registers(self.registers[TO_PLC : TO_PLC + WORDS]))

    def _telegrams(self, sock):
        magic, kind, _ = struct.unpack(">2sBB", receive(sock, 4))
        if magic != b"EV":
            raise OSError("not a telegram")
        if kind == TcpLink.LIFE:
            self.last_life = time.monotonic()
        elif kind == TcpLink.RESULT:
            self._take(receive(sock, tg.size(tg.RESULT)))

    def close(self):
        self.server.close()
        if self.peer:
            self.peer.close()

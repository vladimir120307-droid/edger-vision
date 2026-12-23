"""What goes to the PLC and what comes back.

Each telegram is a table of fields. The same table makes the bytes for a plain TCP connection and
the registers for Modbus TCP, so changing the data for another PLC means changing a table here.
Numbers are big-endian, 32-bit values take two registers with the high word first.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from .optimise import Plan

CUT, NOTHING, BY_HAND = 1, 2, 3  # status
SLOTS = 5  # pieces in one telegram, one blade more


@dataclass(frozen=True)
class Field:
    name: str
    kind: str  # H: 0 to 65535, h: -32768 to 32767, I: 0 to 4294967295
    scale: float = 1  # the number sent is value / scale
    note: str = ""


TRIGGER = [
    Field("counter", "H", note="goes up by one with every board"),
    Field("board", "I", note="number of the board"),
]

RESULT = [
    Field("status", "H", note="1 cut, 2 nothing worth cutting, 3 by hand"),
    Field("board", "I", note="number from the trigger"),
    Field("thickness", "H", 0.1, "mm"),
    Field("start", "H", 0.1, "mm, low end of the board on the conveyor"),
    Field("end", "H", 0.1, "mm, high end"),
    Field("shift_a", "h", 0.1, "mm, first positioner"),
    Field("shift_b", "h", 0.1, "mm, second positioner"),
    Field("blades", "H", note="number of blades used"),
    *[Field(f"blade_{i + 1}", "h", 0.1, "mm from the centre line, middle of the blade") for i in range(SLOTS + 1)],
    Field("pieces", "H", note="number of pieces"),
    *[
        f
        for i in range(SLOTS)
        for f in (
            Field(f"product_{i + 1}", "H", note="line of the cutting list, from 1"),
            Field(f"piece_start_{i + 1}", "H", 0.1, "mm from the low end of the board"),
            Field(f"piece_length_{i + 1}", "H", 0.1, "mm"),
        )
    ],
    Field("value", "I", 0.01, "worth of the pieces"),
    Field("check", "H", note="CRC-16/MODBUS of everything above"),
    Field("counter", "H", note="counter from the trigger. Written last: when it changes, the rest is complete"),
]


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = crc >> 1 ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def size(fields) -> int:
    return struct.calcsize(">" + "".join(f.kind for f in fields))


def pack(fields, values: dict) -> bytes:
    """Bytes of a telegram. Missing fields are sent as 0, numbers that do not fit raise an error."""
    out = b""
    for f in fields:
        if f.name == "check":
            number = crc16(out)
        else:
            number = round(values.get(f.name, 0) / f.scale)
        try:
            out += struct.pack(">" + f.kind, number)
        except struct.error:
            raise ValueError(f"{f.name} = {values.get(f.name)} does not fit into the telegram") from None
    return out


def unpack(fields, data: bytes) -> dict:
    """Values of a telegram. Raises ValueError if the length or the checksum is wrong."""
    if len(data) != size(fields):
        raise ValueError(f"{len(data)} bytes instead of {size(fields)}")
    out, at = {}, 0
    for f in fields:
        (number,) = struct.unpack_from(">" + f.kind, data, at)
        if f.name == "check" and number != crc16(data[:at]):
            raise ValueError("wrong checksum")
        out[f.name] = number if f.scale == 1 else round(number * f.scale, 4)
        at += struct.calcsize(f.kind)
    return out


def registers(data: bytes) -> list[int]:
    return list(struct.unpack(f">{len(data) // 2}H", data))


def from_registers(values) -> bytes:
    return struct.pack(f">{len(values)}H", *values)


def result(counter: int, board: int, thickness: float, ends, plan: Plan | None, products) -> dict:
    """The values of a result telegram. Without a plan the PLC is told to leave the board to the operator."""
    out = {"counter": counter, "board": board, "status": BY_HAND, "thickness": max(thickness, 0)}
    if ends:
        out |= {"start": max(ends[0], 0), "end": max(ends[1], 0)}
    if plan is None:
        return out
    if len(plan.blades) > SLOTS + 1:
        raise ValueError(f"the telegram has room for {SLOTS + 1} blades, the plan uses {len(plan.blades)}")
    out |= {"status": CUT if plan.cuts else NOTHING, "value": plan.value}
    if not plan.cuts:
        return out
    out |= {"shift_a": plan.shifts[0], "shift_b": plan.shifts[1], "blades": len(plan.blades), "pieces": len(plan.cuts)}
    for i, b in enumerate(plan.blades):
        out[f"blade_{i + 1}"] = b
    for i, c in enumerate(plan.cuts):
        x, _ = plan.to_board(c.start, c.low + c.product.width / 2)
        out[f"product_{i + 1}"] = products.index(c.product) + 1
        out[f"piece_start_{i + 1}"] = max(x - ends[0], 0)
        out[f"piece_length_{i + 1}"] = c.length
    return out


def describe() -> str:
    """docs/telegram.md, for the person who programs the PLC."""
    from .plc import ALIVE_PC, ALIVE_PLC, FROM_PLC, TO_PLC

    kinds = {"H": "UINT", "h": "INT", "I": "UDINT"}
    out = [
        "# Telegrams",
        "",
        "Written by `python -m edger_vision.telegram`. Change the tables in `edger_vision/telegram.py`, not this file.",
        "",
        "All numbers are big-endian. With Modbus TCP the PC is the client and the PLC the server. The registers below",
        "are holding registers counted from 0. With plain TCP every telegram starts with four bytes: `E`, `V`, the",
        "type and `0`.",
        "",
        "| Type | Direction | Meaning |",
        "| --- | --- | --- |",
        f"| 0 | PC to PLC | sign of life, nothing follows. With Modbus the PC counts up register {ALIVE_PC} instead |",
        "| 1 | PLC to PC | trigger, a board lies still under the cameras |",
        "| 2 | PC to PLC | result |",
        "",
        "The PC sends its sign of life every 0.25 s. If it stays away for a second, the PLC should leave the boards to",
        "the operator.",
        f"Register {ALIVE_PLC} is free for a sign of life of the PLC. The PC doesn't read it.",
        "",
    ]
    for title, fields, first in (("Trigger", TRIGGER, FROM_PLC), ("Result", RESULT, TO_PLC)):
        out += [
            f"## {title}, {size(fields)} bytes",
            "",
            "| Byte | Register | Name | Type | Unit | Meaning |",
            "| ---: | ---: | --- | --- | --- | --- |",
        ]
        at = 0
        for f in fields:
            unit = "" if f.scale == 1 else f"{f.scale:g}"
            out.append(f"| {at} | {first + at // 2} | {f.name} | {kinds[f.kind]} | {unit} | {f.note} |")
            at += struct.calcsize(f.kind)
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    print(describe(), end="")

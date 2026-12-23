# Telegrams

Written by `python -m edger_vision.telegram`. Change the tables in `edger_vision/telegram.py`, not this file.

All numbers are big-endian. With Modbus TCP the PC is the client and the PLC the server. The registers below
are holding registers counted from 0. With plain TCP every telegram starts with four bytes: `E`, `V`, the
type and `0`.

| Type | Direction | Meaning |
| --- | --- | --- |
| 0 | PC to PLC | sign of life, nothing follows. With Modbus the PC counts up register 100 instead |
| 1 | PLC to PC | trigger, a board lies still under the cameras |
| 2 | PC to PLC | result |

The PC sends its sign of life every 0.25 s. If it stays away for a second, the PLC should leave the boards to
the operator.
Register 0 is free for a sign of life of the PLC. The PC doesn't read it.

## Trigger, 6 bytes

| Byte | Register | Name | Type | Unit | Meaning |
| ---: | ---: | --- | --- | --- | --- |
| 0 | 1 | counter | UINT |  | goes up by one with every board |
| 2 | 2 | board | UDINT |  | number of the board |

## Result, 70 bytes

| Byte | Register | Name | Type | Unit | Meaning |
| ---: | ---: | --- | --- | --- | --- |
| 0 | 101 | status | UINT |  | 1 cut, 2 nothing worth cutting, 3 by hand |
| 2 | 102 | board | UDINT |  | number from the trigger |
| 6 | 104 | thickness | UINT | 0.1 | mm |
| 8 | 105 | start | UINT | 0.1 | mm, low end of the board on the conveyor |
| 10 | 106 | end | UINT | 0.1 | mm, high end |
| 12 | 107 | shift_a | INT | 0.1 | mm, first positioner |
| 14 | 108 | shift_b | INT | 0.1 | mm, second positioner |
| 16 | 109 | blades | UINT |  | number of blades used |
| 18 | 110 | blade_1 | INT | 0.1 | mm from the centre line, middle of the blade |
| 20 | 111 | blade_2 | INT | 0.1 | mm from the centre line, middle of the blade |
| 22 | 112 | blade_3 | INT | 0.1 | mm from the centre line, middle of the blade |
| 24 | 113 | blade_4 | INT | 0.1 | mm from the centre line, middle of the blade |
| 26 | 114 | blade_5 | INT | 0.1 | mm from the centre line, middle of the blade |
| 28 | 115 | blade_6 | INT | 0.1 | mm from the centre line, middle of the blade |
| 30 | 116 | pieces | UINT |  | number of pieces |
| 32 | 117 | product_1 | UINT |  | line of the cutting list, from 1 |
| 34 | 118 | piece_start_1 | UINT | 0.1 | mm from the low end of the board |
| 36 | 119 | piece_length_1 | UINT | 0.1 | mm |
| 38 | 120 | product_2 | UINT |  | line of the cutting list, from 1 |
| 40 | 121 | piece_start_2 | UINT | 0.1 | mm from the low end of the board |
| 42 | 122 | piece_length_2 | UINT | 0.1 | mm |
| 44 | 123 | product_3 | UINT |  | line of the cutting list, from 1 |
| 46 | 124 | piece_start_3 | UINT | 0.1 | mm from the low end of the board |
| 48 | 125 | piece_length_3 | UINT | 0.1 | mm |
| 50 | 126 | product_4 | UINT |  | line of the cutting list, from 1 |
| 52 | 127 | piece_start_4 | UINT | 0.1 | mm from the low end of the board |
| 54 | 128 | piece_length_4 | UINT | 0.1 | mm |
| 56 | 129 | product_5 | UINT |  | line of the cutting list, from 1 |
| 58 | 130 | piece_start_5 | UINT | 0.1 | mm from the low end of the board |
| 60 | 131 | piece_length_5 | UINT | 0.1 | mm |
| 62 | 132 | value | UDINT | 0.01 | worth of the pieces |
| 66 | 134 | check | UINT |  | CRC-16/MODBUS of everything above |
| 68 | 135 | counter | UINT |  | counter from the trigger. Written last: when it changes, the rest is complete |

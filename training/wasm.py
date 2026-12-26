"""Read-only telemetry injection for the pinned Go/WASM Cavebots build.

Expose Runner.Update's receiver and active scene in new exported globals. No
existing indices or game values change. Menu/results updates invalidate the
receiver so a recycled Go object cannot be mistaken for an active battle.
"""


def _uint(data: bytes, at: int = 0) -> tuple[int, int]:
    result = shift = 0
    while at < len(data) and shift < 35:
        byte = data[at]
        at += 1
        result |= (byte & 127) << shift
        if not byte & 128:
            return result, at
        shift += 7
    raise ValueError("invalid WASM unsigned LEB128")


def _encode(value: int) -> bytes:
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def cavebots_telemetry(original: bytes) -> bytes:
    if original[:8] != b"\0asm\x01\0\0\0":
        raise ValueError("expected a WASM v1 module")
    sections = []
    at = 8
    while at < len(original):
        kind = original[at]
        size, begin = _uint(original, at + 1)
        sections.append((kind, original[begin : begin + size]))
        at = begin + size
    by_id = dict(sections)
    globals_count, start = _uint(by_id[6])
    by_id[6] = (_encode(globals_count + 2) + by_id[6][start:]
        + b"\x7e\x01\x42\x00\x0b" + b"\x7f\x01\x41\x00\x0b")
    exports, start = _uint(by_id[7])
    name = b"__trainingRunner"
    by_id[7] = (
        _encode(exports + 2)
        + by_id[7][start:]
        + _encode(len(name))
        + name
        + b"\x03"
        + _encode(globals_count)
        + _encode(len(b'__trainingScene')) + b'__trainingScene' + b'\x03' + _encode(globals_count+1)
    )
    # Pinned build: 25 imported functions; Go pclntab ordinal 7136 is Runner.Update.
    # Its Go ABI0 receiver is the i64 at SP+8 on entry (pc argument == 0).
    code = by_id[10]
    count, at = _uint(code)
    bodies = []
    for ordinal in range(count):
        size, begin = _uint(code, at)
        body = code[begin : begin + size]
        # Pinned pclntab ordinals: Runner, BattleController, Credits, MainMenu,
        # Results and Settings Update. Only telemetry globals are written.
        scenes={7136:5,7256:5,7263:3,7272:1,7285:4,7294:2}
        if ordinal in scenes:
            groups, offset = _uint(body)
            for _ in range(groups):
                _, offset = _uint(body, offset)
                offset += 1
            if body[offset : offset + 4] != b"\x23\x00\x21\x01":
                raise ValueError("Cavebots Update prologue changed: "+str(ordinal))
            probe=b'\x20\x00\x45\x04\x40\x41'+_encode(scenes[ordinal])+b'\x24'+_encode(globals_count+1)
            if ordinal==7136:probe+=b'\x23\x00\x29\x03\x08\x24'+_encode(globals_count)
            elif scenes[ordinal]!=5:probe+=b'\x42\x00\x24'+_encode(globals_count)
            probe+=b'\x0b'
            body = body[:offset] + probe + body[offset:]
        bodies.append(_encode(len(body)) + body)
        at = begin + size
    by_id[10] = _encode(count) + b"".join(bodies)
    return original[:8] + b"".join(
        bytes([kind])
        + _encode(len(by_id[kind] if kind in {6, 7, 10} else payload))
        + (by_id[kind] if kind in {6, 7, 10} else payload)
        for kind, payload in sections
    )

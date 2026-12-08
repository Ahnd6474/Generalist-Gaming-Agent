"""Read pinned CoinRun ArrayRecord v1 simple/Zstd chunks on Windows and Linux.

Format references: google/riegeli doc/riegeli_records_file_format.md and
google/array_record cpp/layout.proto. This intentionally rejects unsupported
encodings. Callers must verify the whole-file SHA256 before decoding: the
Riegeli HighwayHash fields are not recomputed by this reader.
"""
import io
import struct
import zstandard

BLOCK = 65536
LIMIT = 512 * 1024 * 1024
SIGNATURE = bytes.fromhex('83af70d10d884a3f0000000000000000400000000000000091bac23c9287e1a90000000000000000e19f13c0e9b1c37273000000000000000000000000000000')


def varint(stream):
    value = 0
    for shift in range(0, 70, 7):
        b = stream.read(1)
        if not b or (shift == 63 and b[0] > 1):
            raise ValueError('Invalid varint')
        value |= (b[0] & 127) << shift
        if b[0] < 128:
            return value
    raise ValueError('Invalid varint')


def proto(data):
    stream = io.BytesIO(data); fields = {}
    while stream.tell() < len(data):
        tag = varint(stream); number, wire = tag >> 3, tag & 7
        if not number or number in fields:
            raise ValueError('Invalid or duplicate protobuf field')
        if wire == 0:
            value = varint(stream)
        elif wire == 2:
            size = varint(stream); value = stream.read(size)
            if len(value) != size:
                raise ValueError('Truncated protobuf')
        else:
            raise ValueError('Unsupported protobuf wire type')
        fields[number] = value
    return fields


def read_bytes(f, size):
    if not 0 <= size <= LIMIT:
        raise ValueError('Chunk exceeds memory bound')
    result = bytearray()
    while size:
        if f.tell() % BLOCK == 0:
            if len(f.read(24)) != 24:
                raise ValueError('Truncated block header')
        b = f.read(min(size, BLOCK - f.tell() % BLOCK))
        if not b:
            raise ValueError('Truncated chunk')
        result.extend(b); size -= len(b)
    return bytes(result)


def decompress(data, compression):
    if compression == 0:
        return data
    if compression != ord('z'):
        raise ValueError('Only pinned simple/Zstd ArrayRecord is supported')
    stream = io.BytesIO(data); expected = varint(stream)
    if expected > LIMIT:
        raise ValueError('Decoded chunk exceeds memory bound')
    raw = zstandard.ZstdDecompressor().decompress(stream.read(), max_output_size=max(expected, 1))
    if len(raw) != expected:
        raise ValueError('Decoded size mismatch')
    return raw


def chunk(f, offset):
    f.seek(offset); header = read_bytes(f, 40)
    length = struct.unpack_from('<Q', header, 8)[0]
    count = int.from_bytes(header[25:32], 'little')
    decoded = struct.unpack_from('<Q', header, 32)[0]
    if header[24] != ord('r') or count > 1000000 or decoded > LIMIT:
        raise ValueError('Unsupported record chunk')
    data = io.BytesIO(read_bytes(f, length)); compression = data.read(1)[0]
    size_length = varint(data); packed_sizes = data.read(size_length)
    if len(packed_sizes) != size_length:
        raise ValueError('Truncated record sizes')
    sizes = io.BytesIO(decompress(packed_sizes, compression))
    lengths = [varint(sizes) for _ in range(count)]
    if sizes.read(1) or sum(lengths) != decoded:
        raise ValueError('Record size table mismatch')
    values = decompress(data.read(), compression)
    if len(values) != decoded:
        raise ValueError('Record payload size mismatch')
    records = []; pos = 0
    for size in lengths:
        records.append(values[pos:pos+size]); pos += size
    return records, decoded


def records(path):
    with open(path, 'rb') as f:
        if f.read(64) != SIGNATURE:
            raise ValueError('Invalid Riegeli signature')
        f.seek(0, 2); size = f.tell()
        if size < BLOCK or size % BLOCK:
            raise ValueError('Invalid ArrayRecord size')
        post, _ = chunk(f, size - BLOCK)
        if len(post) != 3 or len(set(post)) != 1:
            raise ValueError('Postscript copies disagree')
        ps = proto(post[0])
        if ps.get(2) != 0x71930e704fdae05e or not 64 <= ps.get(1, 0) < size - BLOCK:
            raise ValueError('Invalid ArrayRecord postscript')
        footer, _ = chunk(f, ps[1]); metadata = proto(proto(footer[0])[1])
        if metadata.get(1) != 1 or metadata.get(2) != len(footer)-1:
            raise ValueError('Unsupported ArrayRecord metadata')
        total = 0; last = 0
        for entry in footer[1:]:
            info = proto(entry); offset = info[1]
            if not last < offset < ps[1]:
                raise ValueError('Invalid chunk order')
            last = offset; batch, decoded = chunk(f, offset)
            if len(batch) != info[3] or decoded != info[2]:
                raise ValueError('Footer and chunk disagree')
            for value in batch:
                total += 1
                yield value
        if total != metadata[3]:
            raise ValueError('ArrayRecord count mismatch')

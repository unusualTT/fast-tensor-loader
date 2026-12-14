#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read an .ftl file zero-copy with numpy.memmap (numpy only).

    python3 tools/ftl_read.py model.ftl            # list tensors
    python3 tools/ftl_read.py model.ftl --verify   # also check XXH64 (pure Python, slow)

As a module:  tensors = load("model.ftl")  -> dict[name, np.ndarray (read-only memmap view)]
bf16 has no numpy dtype and is returned as uint16 bit patterns.
"""
import struct
import sys

import numpy as np

MAGIC = b"\x89FTL\r\n\x1a\n"
VERSION = 1
HEADER = struct.Struct("<8sHHIQQQQQQ")  # 64 bytes, see docs/FORMAT.md
ENTRY = struct.Struct("<QQQIHBB8Q")  # 96 bytes
FLAG_CHECKSUMS = 1
DTYPES = {0: ("f32", "<f4"), 1: ("f16", "<f2"), 2: ("bf16", "<u2"), 3: ("i8", "i1"),
          4: ("u8", "u1"), 5: ("i32", "<i4"), 6: ("i64", "<i8")}

_M = (1 << 64) - 1
P1, P2, P3 = 0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9
P4, P5 = 0x85EBCA77C2B2AE63, 0x27D4EB2F165667C5


def _rotl(x, r):
    return ((x << r) | (x >> (64 - r))) & _M


def _round(acc, lane):
    return (_rotl((acc + lane * P2) & _M, 31) * P1) & _M


def xxh64(data, seed=0):
    """Reference XXH64 in pure Python (bit-compatible with the C++ ftl::xxh64)."""
    data = memoryview(data).cast("B")
    n, p = len(data), 0
    if n >= 32:
        v = [(seed + P1 + P2) & _M, (seed + P2) & _M, seed, (seed - P1) & _M]
        stripes = n // 32
        lanes = data[: stripes * 32].cast("Q") if sys.byteorder == "little" else \
            struct.unpack(f"<{stripes * 4}Q", data[: stripes * 32])
        for i in range(0, stripes * 4, 4):
            v[0] = _round(v[0], lanes[i])
            v[1] = _round(v[1], lanes[i + 1])
            v[2] = _round(v[2], lanes[i + 2])
            v[3] = _round(v[3], lanes[i + 3])
        h = (_rotl(v[0], 1) + _rotl(v[1], 7) + _rotl(v[2], 12) + _rotl(v[3], 18)) & _M
        for x in v:
            h = (((h ^ _round(0, x)) * P1) + P4) & _M
        p = stripes * 32
    else:
        h = (seed + P5) & _M
    h = (h + n) & _M
    while p + 8 <= n:
        (k,) = struct.unpack_from("<Q", data, p)
        h = (_rotl(h ^ _round(0, k), 27) * P1 + P4) & _M
        p += 8
    if p + 4 <= n:
        (k,) = struct.unpack_from("<I", data, p)
        h = (_rotl(h ^ ((k * P1) & _M), 23) * P2 + P3) & _M
        p += 4
    while p < n:
        h = (_rotl(h ^ ((data[p] * P5) & _M), 11) * P1) & _M
        p += 1
    h ^= h >> 33
    h = (h * P2) & _M
    h ^= h >> 29
    h = (h * P3) & _M
    return h ^ (h >> 32)


class FtlError(ValueError):
    pass


def load(path, verify=False):
    """Validate the header/index and return {name: read-only np.memmap view}."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    size = mm.shape[0]
    if size < HEADER.size:
        raise FtlError("truncated: smaller than header")
    (magic, version, flags, align, count, idx_off, idx_size, data_off, file_size,
     idx_sum) = HEADER.unpack(mm[: HEADER.size].tobytes())
    if magic != MAGIC:
        raise FtlError("bad magic")
    if version != VERSION:
        raise FtlError(f"unsupported version {version}")
    if file_size != size:
        raise FtlError(f"header says {file_size} bytes, file has {size}")
    if idx_off < HEADER.size or idx_off + idx_size > size or count * ENTRY.size > idx_size:
        raise FtlError("index out of bounds")
    index = mm[idx_off: idx_off + idx_size].tobytes()  # small; tensor data is never copied
    if xxh64(index) != idx_sum:
        raise FtlError("index checksum mismatch")
    names = index[count * ENTRY.size:]
    out = {}
    for i in range(count):
        off, length, csum, name_off, name_len, dt, ndim, *dims = ENTRY.unpack_from(index, i * ENTRY.size)
        if dt not in DTYPES or ndim > 8:
            raise FtlError(f"tensor #{i}: bad dtype/ndim")
        shape = tuple(dims[:ndim])
        np_dtype = np.dtype(DTYPES[dt][1])
        if int(np.prod(shape, dtype=object)) * np_dtype.itemsize != length:
            raise FtlError(f"tensor #{i}: length does not match shape")
        if off < data_off or off + length > size or off % align or name_off + name_len > len(names):
            raise FtlError(f"tensor #{i}: out of bounds")
        name = names[name_off: name_off + name_len].decode("utf-8")
        arr = mm[off: off + length].view(np_dtype).reshape(shape)
        if verify and flags & FLAG_CHECKSUMS and xxh64(arr.tobytes()) != csum:
            raise FtlError(f"tensor '{name}': checksum mismatch")
        out[name] = arr
    return out


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    tensors = load(argv[1], verify="--verify" in argv)
    for name, arr in tensors.items():
        print(f"{name:48s} {str(arr.dtype):8s} {str(arr.shape):24s}")
    print(f"{len(tensors)} tensors" + (" (checksums OK)" if "--verify" in argv else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

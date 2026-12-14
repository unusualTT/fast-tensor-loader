#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Convert a NumPy .npz archive to .ftl (numpy only).

    python3 tools/ftl_convert.py weights.npz weights.ftl [--align 4096] [--no-checksums]

Supported dtypes: float32, float16, int8, uint8, int32, int64. Pass bf16 as
uint16 with a name ending in ':bf16' (the suffix is stripped).
Checksums use a pure-Python XXH64, which is slow for multi-GB inputs; use
--no-checksums there. The output is written atomically (temp file + rename).
"""
import os
import sys
import tempfile

import numpy as np

from ftl_read import ENTRY, FLAG_CHECKSUMS, HEADER, MAGIC, VERSION, xxh64

NP_TO_FTL = {np.dtype("<f4"): 0, np.dtype("<f2"): 1, np.dtype("i1"): 3, np.dtype("u1"): 4,
             np.dtype("<i4"): 5, np.dtype("<i8"): 6}


def align_up(x, a):
    return (x + a - 1) // a * a


def convert(src, dst, align=64, checksums=True):
    if align < 64 or align & (align - 1):
        raise ValueError("alignment must be a power of two >= 64")
    tensors = []
    with np.load(src) as npz:
        for key in npz.files:
            arr = np.require(npz[key], requirements="C")  # keeps 0-d scalars 0-d
            name, code = key, None
            if key.endswith(":bf16") and arr.dtype == np.uint16:
                name, code = key[:-5], 2
            else:
                arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
                code = NP_TO_FTL.get(arr.dtype)
            if code is None:
                raise ValueError(f"{key}: unsupported dtype {arr.dtype}")
            if arr.ndim > 8:
                raise ValueError(f"{key}: more than 8 dims")
            tensors.append((name.encode("utf-8"), code, arr))

    names = b"".join(t[0] for t in tensors)
    index_size = len(tensors) * ENTRY.size + len(names)
    data_off = align_up(HEADER.size + index_size, align)
    entries, cursor, name_cursor, file_size = [], data_off, 0, data_off
    for name, code, arr in tensors:
        dims = list(arr.shape) + [0] * (8 - arr.ndim)
        csum = xxh64(arr.tobytes()) if checksums else 0
        entries.append(ENTRY.pack(cursor, arr.nbytes, csum, name_cursor, len(name), code, arr.ndim, *dims))
        name_cursor += len(name)
        file_size = cursor + arr.nbytes
        cursor = align_up(file_size, align)
    index = b"".join(entries) + names
    header = HEADER.pack(MAGIC, VERSION, FLAG_CHECKSUMS if checksums else 0, align, len(tensors),
                         HEADER.size, index_size, data_off, file_size, xxh64(index))

    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(dst)), prefix=".ftl_convert.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header + index)
            for (_, _, arr), entry in zip(tensors, entries):
                off = ENTRY.unpack(entry)[0]
                f.write(b"\0" * (off - f.tell()))
                f.write(arr.tobytes())
            f.write(b"\0" * (file_size - f.tell()))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        os.unlink(tmp)
        raise
    return len(tensors)


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    align = int(argv[argv.index("--align") + 1]) if "--align" in argv else 64
    n = convert(argv[1], argv[2], align=align, checksums="--no-checksums" not in argv)
    print(f"wrote {argv[2]}: {n} tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

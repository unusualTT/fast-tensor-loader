#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Interop test: numpy -> .ftl (Python) -> C++ verify, and C++ gen -> numpy.memmap."""
import os
import subprocess
import sys
import tempfile

import numpy as np

cli, tools = sys.argv[1], sys.argv[2]
sys.path.insert(0, tools)
from ftl_convert import convert  # noqa: E402
from ftl_read import load, xxh64  # noqa: E402

assert xxh64(b"") == 0xEF46DB3751D8E999
assert xxh64(bytes(i % 256 for i in range(1280))) == 0xAFC184AD7938A354

rng = np.random.default_rng(0)
arrays = {
    "w.f32": rng.standard_normal((16, 33)).astype(np.float32),
    "w.f16": rng.standard_normal((7,)).astype(np.float16),
    "w.i8": rng.integers(-128, 127, (3, 4, 5), dtype=np.int8),
    "w.u8": rng.integers(0, 255, (9,), dtype=np.uint8),
    "w.i32": rng.integers(-1000, 1000, (2, 2), dtype=np.int32),
    "w.i64": np.arange(5, dtype=np.int64),
    "scalar": np.float32(2.5),
    "emb:bf16": rng.integers(0, 65535, (4, 8), dtype=np.uint16),
}

with tempfile.TemporaryDirectory() as d:
    npz, out = os.path.join(d, "in.npz"), os.path.join(d, "out.ftl")
    np.savez(npz, **arrays)
    for align in (64, 4096):
        convert(npz, out, align=align)
        subprocess.run([cli, "verify", out], check=True)
        subprocess.run([cli, "info", out], check=True, stdout=subprocess.DEVNULL)
        back = load(out, verify=True)
        for key, arr in arrays.items():
            got = back[key.replace(":bf16", "")]
            assert got.shape == np.shape(arr) and np.array_equal(got, arr), key
            assert not got.flags.writeable

    gen = os.path.join(d, "gen.ftl")
    subprocess.run([cli, "gen", "--out", gen, "--tensors", "21", "--size-mb", "4", "--align", "4096"], check=True)
    tensors = load(gen, verify=True)
    assert len(tensors) == 21
    assert tensors["model.norm.weight"].dtype == np.float32

    bad = bytearray(open(gen, "rb").read())
    bad[-1] ^= 0xFF
    open(gen, "wb").write(bad)
    assert subprocess.run([cli, "verify", gen], stdout=subprocess.DEVNULL).returncode == 1
    try:
        load(gen, verify=True)
        raise AssertionError("corruption not detected")
    except ValueError:
        pass
print("python interop OK")

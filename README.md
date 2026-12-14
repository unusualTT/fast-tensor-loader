# fast-tensor-loader

`ftl` is a small C++20 library and file format for loading model weights without copying. Tensors are stored 64-byte (or page) aligned with an index and checksums. The loader memory-maps the file and returns typed views, so the first tensor is usable after a few milliseconds instead of after the whole file is read, parsed and copied.

Cold start matters for autoscaled GPU inference: every new worker has to get weights into memory before it can serve, and a read-parse-copy loader spends most of that time in copies and allocations.

## Features
- `.ftl` format: fixed header, tensor index (name, dtype, shape up to 8 dims, offset, length, xxHash64), aligned data section. Spec in [docs/FORMAT.md](docs/FORMAT.md).
- `ftl::Writer` writes atomically (temp file + rename).
- `ftl::MappedFile` is an RAII mmap with `MAP_POPULATE` and `madvise` hints, plus optional `mlock` pinning.
- `ftl::Reader` returns `TensorView`s with dtype-checked `as<T>()` and lazy checksum verification.
- A parallel prefetch pool (`std::jthread`) warms pages before first use.
- Strict validation of untrusted files: every offset and length is bounds-checked with overflow-safe arithmetic, and truncated or corrupt files are rejected.
- Optional CUDA pinned memory (`-DFTL_WITH_CUDA=ON`, `cudaHostRegister` on the mapping). Off by default and not tested here.
- Python tools: `tools/ftl_convert.py` (`.npz` to `.ftl`) and `tools/ftl_read.py` (zero-copy read via `numpy.memmap`).

## Quickstart
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
(cd build && ctest)
./build/ftl gen --out model.ftl --tensors 200 --size-mb 512
./build/ftl info model.ftl
./build/ftl verify model.ftl
./build/ftl bench model.ftl --runs 3
```

```cpp
#include <ftl/ftl.hpp>
ftl::Reader r("model.ftl");
auto w = r.tensor("layers.0.attn.wq").as<float>();   // std::span<const float>, no copy
```

Sanitizer build: `cmake -S . -B build-asan -DFTL_SANITIZE=address,undefined`.

## Benchmark
`ftl bench` on a 505 MiB synthetic model with 200 tensors. Median of 3 runs on a shared 4-vCPU cloud VM, so these numbers are indicative only. "Cold" drops the file from the page cache (`posix_fadvise(DONTNEED)`) before each run.

| mode | cache | median ms | GB/s | vs naive |
|---|---|---:|---:|---:|
| naive read + parse + copy | cold | 716.8 | 0.74 | 1.0x |
| mmap open, first tensor ready | cold | 27.6 | 2.23 | 26.0x |
| mmap + touch all pages (1 thread) | cold | 258.7 | 2.05 | 2.8x |
| mmap + prefetch (4 threads) | cold | 259.0 | 2.04 | 2.8x |
| naive read + parse + copy | warm | 831.7 | 0.64 | 1.0x |
| mmap open, first tensor ready | warm | 2.1 | 29.21 | 395.4x |
| mmap + touch all pages (1 thread) | warm | 20.5 | 25.86 | 40.6x |
| mmap + prefetch (4 threads) | warm | 8.0 | 66.18 | 103.9x |

With a cold cache, loading everything is limited by disk speed, but the first tensor is still ready 26x sooner. With a warm cache the copy disappears completely.

## Testing
ctest runs the C++ suite and a Python interop script. The C++ suite covers:
- round-trips for every dtype
- alignment of every tensor
- corruption detection via checksums
- rejection of truncated files, out-of-bounds offsets and shape-product overflow
- dtype mismatches
- prefetch coverage
- writer atomicity

All tests pass both in a normal build and with AddressSanitizer + UndefinedBehaviorSanitizer. A libFuzzer target for the parser is in `fuzz/`.

## Limitations
- Little-endian hosts only.
- The CUDA pinned-memory path is not exercised in CI.
- mmap loading needs the file on a local or page-cache-backed filesystem.

## License
MIT

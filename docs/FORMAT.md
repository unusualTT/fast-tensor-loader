# The `.ftl` container format (version 1)

An `.ftl` file is a flat, little-endian container for named dense tensors. It is
designed so that a reader can `mmap` the file and hand out pointers into it
without copying or decoding tensor data. Only the small header and index are
parsed.

```
+------------------+  offset 0
| header (64 B)    |
+------------------+  index_offset (64 in files written by ftl)
| index entries    |  tensor_count x 96 B
| name table       |  UTF-8 names, not NUL-terminated
+------------------+
| zero padding     |
+------------------+  data_offset (multiple of alignment)
| tensor 0 data    |
| zero padding     |
| tensor 1 data    |  every tensor starts at a multiple of alignment
| ...              |
+------------------+  file_size (end of the last tensor)
```

All integers are unsigned little-endian unless stated otherwise.

## Header (64 bytes)

| Offset | Size | Field            | Description                                                           |
|-------:|-----:|------------------|-----------------------------------------------------------------------|
| 0      | 8    | `magic`          | `89 46 54 4C 0D 0A 1A 0A` (`\x89FTL\r\n\x1a\n`, PNG-style)            |
| 8      | 2    | `version`        | `1`                                                                   |
| 10     | 2    | `flags`          | bit 0: per-tensor checksums present. Other bits must be zero.         |
| 12     | 4    | `alignment`      | Data alignment in bytes: power of two in [64, 1 MiB]. 64 or 4096.     |
| 16     | 8    | `tensor_count`   | Number of index entries (at most 2^20).                               |
| 24     | 8    | `index_offset`   | Absolute offset of the index; must be >= 64.                          |
| 32     | 8    | `index_size`     | Bytes of index: `tensor_count * 96 + name table size`.                |
| 40     | 8    | `data_offset`    | Start of the data section; multiple of `alignment`, >= end of index.  |
| 48     | 8    | `file_size`      | Total file size. Must equal the actual size (detects truncation).     |
| 56     | 8    | `index_checksum` | XXH64 (seed 0) of the `index_size` bytes at `index_offset`.           |

## Index entry (96 bytes)

| Offset | Size | Field         | Description                                                            |
|-------:|-----:|---------------|------------------------------------------------------------------------|
| 0      | 8    | `offset`      | Absolute byte offset of the tensor data; multiple of `alignment`.      |
| 8      | 8    | `byte_length` | Must equal `product(shape) * dtype_size`.                              |
| 16     | 8    | `checksum`    | XXH64 (seed 0) of the data, or 0 if header flag bit 0 is clear.        |
| 24     | 4    | `name_offset` | Offset of the name within the name table.                              |
| 28     | 2    | `name_length` | Name length in bytes, 1..65535. Names are unique.                      |
| 30     | 1    | `dtype`       | See table below.                                                       |
| 31     | 1    | `ndim`        | 0..8 (0 = scalar).                                                     |
| 32     | 64   | `dims[8]`     | `u64` dimensions, row-major. Entries at index >= `ndim` must be zero.  |

The name table starts immediately after the last entry (at
`index_offset + tensor_count * 96`) and runs to the end of the index.

## Dtypes

| Code | Name   | Size | Notes                                  |
|-----:|--------|-----:|----------------------------------------|
| 0    | `f32`  | 4    | IEEE 754 binary32                      |
| 1    | `f16`  | 2    | IEEE 754 binary16                      |
| 2    | `bf16` | 2    | bfloat16 (upper half of a binary32)    |
| 3    | `i8`   | 1    | two's complement                       |
| 4    | `u8`   | 1    |                                        |
| 5    | `i32`  | 4    | two's complement                       |
| 6    | `i64`  | 8    | two's complement                       |

## Validation rules

Files are treated as untrusted input. A reader must reject a file (the C++
reader throws `ftl::Error` with the given code) if any of these fail. All sums
and products are computed with overflow checks; overflow is itself an error.

| Check                                                                    | Error code            |
|--------------------------------------------------------------------------|-----------------------|
| file shorter than 64 bytes, or shorter than `file_size`                  | `Truncated`           |
| bad magic                                                                | `BadMagic`            |
| `version != 1`                                                           | `UnsupportedVersion`  |
| unknown flag bits, bad alignment, trailing bytes after `file_size`       | `Corrupt`             |
| `index_offset + index_size` overflows / exceeds the file                 | `Overflow` / `OutOfBounds` |
| `tensor_count * 96 > index_size`, `tensor_count > 2^20`                  | `Corrupt`             |
| `data_offset` unaligned, inside the index, or past EOF                   | `Corrupt`             |
| `index_checksum` mismatch                                                | `ChecksumMismatch`    |
| unknown dtype, `ndim > 8`, non-zero unused dims                          | `Corrupt`             |
| `product(dims) * dtype_size` overflows u64                               | `Overflow`            |
| `byte_length` differs from shape size                                    | `Corrupt`             |
| `offset + byte_length` overflows                                         | `Overflow`            |
| data range starts before `data_offset` or ends past `file_size`          | `OutOfBounds`         |
| `offset` not a multiple of `alignment`                                   | `Corrupt`             |
| empty name, or name outside the name table                               | `OutOfBounds`         |
| duplicate names, overlapping data ranges                                 | `Corrupt`             |

Tensor checksums are **not** checked at open time; that would require reading
every byte and defeat lazy loading. Call `Reader::verify()` (all tensors) or
`Reader::verify(name)` when integrity matters more than latency.

## Design notes

- **Fixed-size entries.** Each entry is 96 bytes, so locating entry `i` is a
  bounds-checked multiplication rather than a variable-length parse.
- **Alignment.** 64 bytes covers cache lines and AVX-512 loads. 4096 makes
  every tensor start on its own page, which allows per-tensor `madvise`,
  `mlock` or `cudaHostRegister` without touching neighbours.
- **Writes are atomic.** Writers produce a temp file in the destination
  directory and `rename()` it into place, so readers never see a partial file.

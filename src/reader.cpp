// SPDX-License-Identifier: MIT
#include "ftl/reader.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#include "detail.hpp"
#include "ftl/checksum.hpp"

namespace ftl {
namespace {

using detail::checked_add;
using detail::checked_mul;
using detail::load_le;

std::string str(std::uint64_t v) {
  return std::to_string(v);
}

[[noreturn]] void fail(Errc c, const std::string& msg) {
  throw Error(c, msg);
}

}  // namespace

void TensorView::check_access(DType wanted, std::size_t align) const {
  if (dtype != wanted) {
    fail(Errc::DTypeMismatch, "tensor '" + std::string(name) + "' has dtype " + std::string(dtype_name(dtype)) +
                                  ", requested " + std::string(dtype_name(wanted)));
  }
  if (reinterpret_cast<std::uintptr_t>(data.data()) % align != 0) {
    fail(Errc::InvalidArgument, "tensor '" + std::string(name) + "' data is not aligned for the element type");
  }
}

Reader Reader::open(const std::filesystem::path& path, const OpenOptions& opts) {
  Reader r;
  r.file_ = MappedFile::open(path, opts.map);
  r.bytes_ = r.file_->bytes();
  if (opts.advice != Advice::Normal) r.file_->advise(opts.advice);
  r.parse();
  if (opts.lock) r.file_->lock();
  return r;
}

Reader Reader::from_bytes(std::span<const std::byte> bytes) {
  Reader r;
  r.bytes_ = bytes;
  r.parse();
  return r;
}

// Validates everything that later accessors rely on. After parse() returns,
// every TensorView refers to an in-bounds, non-overlapping, aligned range whose
// length equals numel * dtype_size. Untrusted values never index memory before
// being bounds-checked with overflow-safe arithmetic.
void Reader::parse() {
  const auto b = bytes_;
  const std::uint64_t size = b.size();
  if (size < kHeaderSize) fail(Errc::Truncated, "file is " + str(size) + " bytes, smaller than the 64-byte header");
  if (std::memcmp(b.data(), kMagic.data(), kMagic.size()) != 0) fail(Errc::BadMagic, "not an .ftl file (bad magic)");

  const auto version = load_le<std::uint16_t>(b, 8);
  flags_ = load_le<std::uint16_t>(b, 10);
  alignment_ = load_le<std::uint32_t>(b, 12);
  const auto count = load_le<std::uint64_t>(b, 16);
  const auto index_offset = load_le<std::uint64_t>(b, 24);
  const auto index_size = load_le<std::uint64_t>(b, 32);
  const auto data_offset = load_le<std::uint64_t>(b, 40);
  const auto file_size = load_le<std::uint64_t>(b, 48);
  const auto index_checksum = load_le<std::uint64_t>(b, 56);

  if (version != kVersion) fail(Errc::UnsupportedVersion, "format version " + str(version) + " (supported: 1)");
  if ((flags_ & ~kKnownFlags) != 0) fail(Errc::Corrupt, "unknown header flags 0x" + str(flags_));
  if (!detail::valid_alignment(alignment_)) fail(Errc::Corrupt, "invalid alignment " + str(alignment_));
  if (file_size > size) fail(Errc::Truncated, "header says " + str(file_size) + " bytes, file has " + str(size));
  if (file_size < size) fail(Errc::Corrupt, "trailing data after declared end of file");
  if (count > kMaxTensors) fail(Errc::Corrupt, "tensor count " + str(count) + " exceeds limit");

  std::uint64_t index_end = 0, entries_bytes = 0;
  if (index_offset < kHeaderSize) fail(Errc::Corrupt, "index overlaps header");
  if (!checked_add(index_offset, index_size, index_end)) fail(Errc::Overflow, "index offset + size overflows");
  if (index_end > size) fail(Errc::OutOfBounds, "index [" + str(index_offset) + ", " + str(index_end) + ") past EOF");
  if (!checked_mul(count, kEntrySize, entries_bytes) || entries_bytes > index_size) {
    fail(Errc::Corrupt, "index too small for " + str(count) + " entries");
  }
  if (data_offset < index_end || data_offset > size || data_offset % alignment_ != 0) {
    fail(Errc::Corrupt, "invalid data section offset " + str(data_offset));
  }

  const auto index = b.subspan(index_offset, index_size);
  if (xxh64(index) != index_checksum) fail(Errc::ChecksumMismatch, "index checksum mismatch (corrupt index)");
  const auto names = index.subspan(entries_bytes);

  tensors_.clear();
  tensors_.reserve(count);
  by_name_.reserve(count);
  for (std::uint64_t i = 0; i < count; ++i) {
    const auto e = index.subspan(i * kEntrySize, kEntrySize);
    const std::string where = "tensor #" + str(i) + ": ";
    const auto offset = load_le<std::uint64_t>(e, 0);
    const auto length = load_le<std::uint64_t>(e, 8);
    const auto checksum = load_le<std::uint64_t>(e, 16);
    const auto name_off = load_le<std::uint32_t>(e, 24);
    const auto name_len = load_le<std::uint16_t>(e, 28);
    const auto dtype_raw = std::to_integer<std::uint8_t>(e[30]);
    const auto ndim = std::to_integer<std::uint8_t>(e[31]);

    if (dtype_raw >= kDTypeCount) fail(Errc::Corrupt, where + "unknown dtype " + str(dtype_raw));
    if (ndim > kMaxDims) fail(Errc::Corrupt, where + "ndim " + str(ndim) + " > 8");
    std::array<std::uint64_t, kMaxDims> dims{};
    for (std::size_t d = 0; d < kMaxDims; ++d) {
      dims[d] = load_le<std::uint64_t>(e, 32 + d * 8);
      if (d >= ndim && dims[d] != 0) fail(Errc::Corrupt, where + "unused dims must be zero");
    }
    const Shape shape(std::span<const std::uint64_t>(dims.data(), ndim));
    const auto dtype = static_cast<DType>(dtype_raw);

    std::uint64_t numel = 0, nbytes = 0, end = 0;
    if (!shape.checked_numel(numel) || !checked_mul(numel, dtype_size(dtype), nbytes)) {
      fail(Errc::Overflow, where + "shape product overflows");
    }
    if (nbytes != length) fail(Errc::Corrupt, where + "byte length " + str(length) + " != shape size " + str(nbytes));
    if (!checked_add(offset, length, end)) fail(Errc::Overflow, where + "offset + length overflows");
    if (offset < data_offset || end > size) {
      fail(Errc::OutOfBounds, where + "data [" + str(offset) + ", " + str(end) + ") outside data section");
    }
    if (offset % alignment_ != 0) fail(Errc::Corrupt, where + "offset " + str(offset) + " is not aligned");
    if (name_len == 0 || std::uint64_t{name_off} + name_len > names.size()) {
      fail(Errc::OutOfBounds, where + "name outside string table");
    }

    TensorView t;
    t.name = std::string_view(reinterpret_cast<const char*>(names.data()) + name_off, name_len);
    t.dtype = dtype;
    t.shape = shape;
    t.data = b.subspan(offset, length);
    t.checksum = checksum;
    if (!by_name_.emplace(t.name, tensors_.size()).second) {
      fail(Errc::Corrupt, where + "duplicate name '" + std::string(t.name) + "'");
    }
    tensors_.push_back(t);
  }

  // Reject overlapping data ranges (aliasing tensors are never written by ftl).
  std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
  ranges.reserve(tensors_.size());
  for (const auto& t : tensors_) {
    if (!t.data.empty()) ranges.emplace_back(static_cast<std::uint64_t>(t.data.data() - b.data()), t.data.size());
  }
  std::sort(ranges.begin(), ranges.end());
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i - 1].first + ranges[i - 1].second > ranges[i].first) fail(Errc::Corrupt, "tensor data overlaps");
  }
}

const TensorView* Reader::find(std::string_view name) const noexcept {
  const auto it = by_name_.find(name);
  return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const TensorView& Reader::at(std::string_view name) const {
  if (const auto* t = find(name)) return *t;
  fail(Errc::NotFound, "no tensor named '" + std::string(name) + "'");
}

void Reader::verify_one(const TensorView& t) const {
  if (!has_checksums()) return;
  const auto actual = xxh64(t.data);
  if (actual != t.checksum) fail(Errc::ChecksumMismatch, "tensor '" + std::string(t.name) + "' checksum mismatch");
}

void Reader::verify() const {
  for (const auto& t : tensors_) verify_one(t);
}

void Reader::verify(std::string_view name) const {
  verify_one(at(name));
}

}  // namespace ftl

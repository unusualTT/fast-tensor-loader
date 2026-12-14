// SPDX-License-Identifier: MIT
#include <string>

#include "detail.hpp"
#include "ftl/error.hpp"
#include "ftl/format.hpp"

namespace ftl {

std::size_t dtype_size(DType dt) noexcept {
  switch (dt) {
    case DType::F32: return 4;
    case DType::F16: return 2;
    case DType::BF16: return 2;
    case DType::I8: return 1;
    case DType::U8: return 1;
    case DType::I32: return 4;
    case DType::I64: return 8;
  }
  return 0;
}

std::string_view dtype_name(DType dt) noexcept {
  switch (dt) {
    case DType::F32: return "f32";
    case DType::F16: return "f16";
    case DType::BF16: return "bf16";
    case DType::I8: return "i8";
    case DType::U8: return "u8";
    case DType::I32: return "i32";
    case DType::I64: return "i64";
  }
  return "?";
}

std::string_view errc_name(Errc c) noexcept {
  switch (c) {
    case Errc::Io: return "io";
    case Errc::BadMagic: return "bad-magic";
    case Errc::UnsupportedVersion: return "unsupported-version";
    case Errc::Truncated: return "truncated";
    case Errc::Corrupt: return "corrupt";
    case Errc::OutOfBounds: return "out-of-bounds";
    case Errc::Overflow: return "overflow";
    case Errc::ChecksumMismatch: return "checksum-mismatch";
    case Errc::DTypeMismatch: return "dtype-mismatch";
    case Errc::NotFound: return "not-found";
    case Errc::InvalidArgument: return "invalid-argument";
  }
  return "?";
}

Error::Error(Errc code, const std::string& message)
    : std::runtime_error("ftl [" + std::string(errc_name(code)) + "]: " + message), code_(code) {}

Shape::Shape(std::initializer_list<std::uint64_t> dims)
    : Shape(std::span<const std::uint64_t>(dims.begin(), dims.size())) {}

Shape::Shape(std::span<const std::uint64_t> dims) {
  if (dims.size() > kMaxDims) {
    throw Error(Errc::InvalidArgument, "shape has " + std::to_string(dims.size()) + " dims, max is 8");
  }
  for (std::size_t i = 0; i < dims.size(); ++i) dims_[i] = dims[i];
  ndim_ = dims.size();
}

bool Shape::checked_numel(std::uint64_t& out) const noexcept {
  std::uint64_t n = 1;
  for (std::size_t i = 0; i < ndim_; ++i) {
    if (!detail::checked_mul(n, dims_[i], n)) return false;
  }
  out = n;
  return true;
}

std::uint64_t Shape::numel() const {
  std::uint64_t n = 0;
  if (!checked_numel(n)) throw Error(Errc::Overflow, "shape element count overflows uint64");
  return n;
}

}  // namespace ftl

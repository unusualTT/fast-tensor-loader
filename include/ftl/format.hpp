// SPDX-License-Identifier: MIT
// On-disk constants, dtypes and shapes for the .ftl container format.
// The byte layout is documented in docs/FORMAT.md.
#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string_view>

namespace ftl {

enum class DType : std::uint8_t { F32 = 0, F16 = 1, BF16 = 2, I8 = 3, U8 = 4, I32 = 5, I64 = 6 };

inline constexpr std::uint8_t kDTypeCount = 7;

[[nodiscard]] std::size_t dtype_size(DType dt) noexcept;
[[nodiscard]] std::string_view dtype_name(DType dt) noexcept;

inline constexpr std::array<unsigned char, 8> kMagic{0x89, 'F', 'T', 'L', '\r', '\n', 0x1a, '\n'};
inline constexpr std::uint16_t kVersion = 1;
inline constexpr std::size_t kHeaderSize = 64;
inline constexpr std::size_t kEntrySize = 96;
inline constexpr std::size_t kMaxDims = 8;
inline constexpr std::uint64_t kMaxTensors = 1u << 20;
inline constexpr std::uint32_t kDefaultAlignment = 64;
inline constexpr std::uint32_t kPageAlignment = 4096;
inline constexpr std::uint32_t kMinAlignment = 64;
inline constexpr std::uint32_t kMaxAlignment = 1u << 20;

// Header flag bits. Unknown bits are rejected by the reader.
inline constexpr std::uint16_t kFlagTensorChecksums = 1u << 0;
inline constexpr std::uint16_t kKnownFlags = kFlagTensorChecksums;

// Opaque 16-bit storage types for half-precision formats (no arithmetic).
struct f16 {
  std::uint16_t bits;
};
struct bf16 {
  std::uint16_t bits;
};

template <typename T>
struct dtype_of;
template <>
struct dtype_of<float> {
  static constexpr DType value = DType::F32;
};
template <>
struct dtype_of<f16> {
  static constexpr DType value = DType::F16;
};
template <>
struct dtype_of<bf16> {
  static constexpr DType value = DType::BF16;
};
template <>
struct dtype_of<std::int8_t> {
  static constexpr DType value = DType::I8;
};
template <>
struct dtype_of<std::uint8_t> {
  static constexpr DType value = DType::U8;
};
template <>
struct dtype_of<std::int32_t> {
  static constexpr DType value = DType::I32;
};
template <>
struct dtype_of<std::int64_t> {
  static constexpr DType value = DType::I64;
};

// A C++ type that maps 1:1 onto an ftl dtype.
template <typename T>
concept Element = requires {
  { dtype_of<T>::value } -> std::convertible_to<DType>;
};

template <Element T>
inline constexpr DType dtype_of_v = dtype_of<T>::value;

// Up to kMaxDims dimensions stored inline; ndim == 0 is a scalar.
class Shape {
 public:
  Shape() = default;
  Shape(std::initializer_list<std::uint64_t> dims);  // throws InvalidArgument if > kMaxDims
  explicit Shape(std::span<const std::uint64_t> dims);

  [[nodiscard]] std::size_t ndim() const noexcept { return ndim_; }
  [[nodiscard]] std::span<const std::uint64_t> dims() const noexcept { return {dims_.data(), ndim_}; }
  [[nodiscard]] std::uint64_t operator[](std::size_t i) const noexcept { return dims_[i]; }
  // Product of dims; returns false on uint64 overflow.
  [[nodiscard]] bool checked_numel(std::uint64_t& out) const noexcept;
  [[nodiscard]] std::uint64_t numel() const;  // throws Overflow
  friend bool operator==(const Shape&, const Shape&) = default;

 private:
  std::array<std::uint64_t, kMaxDims> dims_{};
  std::size_t ndim_ = 0;
};

}  // namespace ftl

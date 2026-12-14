// SPDX-License-Identifier: MIT
// Internal helpers: explicit little-endian (de)serialization and
// overflow-checked arithmetic for values read from untrusted files.
#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace ftl::detail {

// Byte-wise assembly is endian-independent and compiles to a plain load on x86/ARM.
template <std::unsigned_integral T>
T load_le(std::span<const std::byte> buf, std::size_t off) noexcept {
  T v = 0;  // caller guarantees off + sizeof(T) <= buf.size()
  for (std::size_t i = 0; i < sizeof(T); ++i) v |= static_cast<T>(std::to_integer<T>(buf[off + i]) << (8 * i));
  return v;
}

template <std::unsigned_integral T>
void store_le(std::span<std::byte> buf, std::size_t off, T v) noexcept {
  for (std::size_t i = 0; i < sizeof(T); ++i) buf[off + i] = static_cast<std::byte>((v >> (8 * i)) & 0xFF);
}

[[nodiscard]] constexpr bool checked_add(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
  if (a > std::numeric_limits<std::uint64_t>::max() - b) return false;
  out = a + b;
  return true;
}

[[nodiscard]] constexpr bool checked_mul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
  out = a * b;
  return true;
}

[[nodiscard]] constexpr std::uint64_t align_up(std::uint64_t v, std::uint64_t align) noexcept {
  return (v + align - 1) & ~(align - 1);
}

[[nodiscard]] constexpr bool valid_alignment(std::uint64_t a) noexcept {
  return a >= 64 && a <= (1u << 20) && std::has_single_bit(a);
}

}  // namespace ftl::detail

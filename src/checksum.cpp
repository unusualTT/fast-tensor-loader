// SPDX-License-Identifier: MIT
#include "ftl/checksum.hpp"

#include <bit>

#include "detail.hpp"

namespace ftl {
namespace {

constexpr std::uint64_t P1 = 0x9E3779B185EBCA87ULL;
constexpr std::uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
constexpr std::uint64_t P3 = 0x165667B19E3779F9ULL;
constexpr std::uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
constexpr std::uint64_t P5 = 0x27D4EB2F165667C5ULL;

constexpr std::uint64_t round(std::uint64_t acc, std::uint64_t input) noexcept {
  acc += input * P2;
  return std::rotl(acc, 31) * P1;
}

constexpr std::uint64_t merge(std::uint64_t acc, std::uint64_t val) noexcept {
  acc ^= round(0, val);
  return acc * P1 + P4;
}

}  // namespace

std::uint64_t xxh64(std::span<const std::byte> data, std::uint64_t seed) noexcept {
  using detail::load_le;
  const std::size_t len = data.size();
  std::size_t p = 0;
  std::uint64_t h;

  if (len >= 32) {
    std::uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
    for (; p + 32 <= len; p += 32) {
      v1 = round(v1, load_le<std::uint64_t>(data, p));
      v2 = round(v2, load_le<std::uint64_t>(data, p + 8));
      v3 = round(v3, load_le<std::uint64_t>(data, p + 16));
      v4 = round(v4, load_le<std::uint64_t>(data, p + 24));
    }
    h = std::rotl(v1, 1) + std::rotl(v2, 7) + std::rotl(v3, 12) + std::rotl(v4, 18);
    h = merge(h, v1);
    h = merge(h, v2);
    h = merge(h, v3);
    h = merge(h, v4);
  } else {
    h = seed + P5;
  }
  h += static_cast<std::uint64_t>(len);

  for (; p + 8 <= len; p += 8) {
    h ^= round(0, load_le<std::uint64_t>(data, p));
    h = std::rotl(h, 27) * P1 + P4;
  }
  if (p + 4 <= len) {
    h ^= static_cast<std::uint64_t>(load_le<std::uint32_t>(data, p)) * P1;
    h = std::rotl(h, 23) * P2 + P3;
    p += 4;
  }
  for (; p < len; ++p) {
    h ^= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(data[p])) * P5;
    h = std::rotl(h, 11) * P1;
  }

  h ^= h >> 33;
  h *= P2;
  h ^= h >> 29;
  h *= P3;
  h ^= h >> 32;
  return h;
}

}  // namespace ftl

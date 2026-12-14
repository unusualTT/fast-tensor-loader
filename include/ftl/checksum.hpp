// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace ftl {

// XXH64 (Yann Collet's xxHash, 64-bit variant). Self-contained implementation,
// bit-compatible with the reference library.
[[nodiscard]] std::uint64_t xxh64(std::span<const std::byte> data, std::uint64_t seed = 0) noexcept;

}  // namespace ftl

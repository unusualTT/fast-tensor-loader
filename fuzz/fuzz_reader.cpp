// SPDX-License-Identifier: MIT
// libFuzzer target for the header/index parser. Build with clang:
//   cmake -B build-fuzz -DCMAKE_CXX_COMPILER=clang++ -DFTL_BUILD_FUZZ=ON -DFTL_BUILD_TESTS=OFF \
//         -DFTL_SANITIZE=address,undefined && cmake --build build-fuzz --target ftl_fuzz
//   ./build-fuzz/ftl_fuzz -max_total_time=60
#include <cstddef>
#include <cstdint>
#include <span>

#include "ftl/ftl.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  try {
    const auto reader = ftl::Reader::from_bytes(std::as_bytes(std::span(data, size)));
    volatile std::uint64_t sum = 0;
    for (const auto& t : reader.tensors()) {  // every view must be readable
      for (const std::byte b : t.data) sum = sum + std::to_integer<std::uint8_t>(b);
    }
    reader.verify();
  } catch (const ftl::Error&) {
    // rejecting malformed input is the expected outcome
  }
  return 0;
}

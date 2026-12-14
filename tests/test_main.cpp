// SPDX-License-Identifier: MIT
#include <exception>

#include "harness.hpp"

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  int crashed = 0;
  for (const auto& c : harness::registry()) {
    const int before = harness::failures();
    try {
      c.fn();
    } catch (const std::exception& e) {
      harness::report(__FILE__, __LINE__, std::string("unexpected exception: ") + e.what());
      ++crashed;
    }
    std::printf("[%s] %s\n", harness::failures() == before ? " ok " : "FAIL", c.name);
  }
  std::printf("\n%zu tests, %d failed checks\n", harness::registry().size(), harness::failures());
  return harness::failures() == 0 && crashed == 0 ? 0 : 1;
}

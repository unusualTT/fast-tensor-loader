// SPDX-License-Identifier: MIT
// A deliberately tiny test harness: TEST() registers a function, CHECK()
// records failures, CHECK_THROWS_CODE() asserts an ftl::Error with a given code.
#pragma once

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "ftl/error.hpp"

namespace harness {

struct Case {
  const char* name;
  std::function<void()> fn;
};

inline std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}
inline int& failures() {
  static int n = 0;
  return n;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

inline void report(const char* file, int line, const std::string& what) {
  ++failures();
  std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, what.c_str());
}

}  // namespace harness

#define FTL_CAT2(a, b) a##b
#define FTL_CAT(a, b) FTL_CAT2(a, b)
#define TEST(name)                                                   \
  static void name();                                                \
  static const harness::Registrar FTL_CAT(reg_, name){#name, &name}; \
  static void name()

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) harness::report(__FILE__, __LINE__, "CHECK(" #cond ")"); \
  } while (0)

#define CHECK_THROWS_CODE(expr, errc)                                                                              \
  do {                                                                                                             \
    try {                                                                                                          \
      (void)(expr);                                                                                                \
      harness::report(__FILE__, __LINE__, "expected ftl::Error from " #expr);                                      \
    } catch (const ftl::Error& e_) {                                                                               \
      if (e_.code() != (errc)) harness::report(__FILE__, __LINE__, std::string("wrong error code: ") + e_.what()); \
    }                                                                                                              \
  } while (0)

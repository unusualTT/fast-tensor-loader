// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ftl/format.hpp"

namespace ftl {

struct WriterOptions {
  std::uint32_t alignment = kDefaultAlignment;  // power of two in [64, 1 MiB]; 4096 = page aligned
  bool checksums = true;                        // store per-tensor XXH64
  bool fsync = true;                            // fsync file and directory before returning
  // Called after each tensor is written: (tensors_written, total). May throw to abort.
  std::function<void(std::size_t, std::size_t)> on_progress{};
};

// Collects tensors (by reference) and writes them as one .ftl file.
// Spans passed to add() must stay valid until write() returns.
class Writer {
 public:
  explicit Writer(WriterOptions opts = {});

  void add(std::string name, DType dtype, const Shape& shape, std::span<const std::byte> data);

  template <Element T>
  void add(std::string name, const Shape& shape, std::span<const T> data) {
    add(std::move(name), dtype_of_v<T>, shape, std::as_bytes(data));
  }

  // Atomic: writes to a temp file in the same directory, fsyncs, then rename()s
  // over `path`. On any failure the temp file is removed and `path` is untouched.
  void write(const std::filesystem::path& path) const;

  [[nodiscard]] std::size_t size() const noexcept { return pending_.size(); }

 private:
  struct Pending {
    std::string name;
    DType dtype;
    Shape shape;
    std::span<const std::byte> data;
  };
  WriterOptions opts_;
  std::vector<Pending> pending_;
  std::unordered_set<std::string> names_;
};

}  // namespace ftl

// SPDX-License-Identifier: MIT
// Zero-copy reader: validates the header and index, then hands out views
// directly into the mapped file.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ftl/error.hpp"
#include "ftl/format.hpp"
#include "ftl/mapped_file.hpp"

namespace ftl {

struct TensorView {
  std::string_view name;
  DType dtype{};
  Shape shape;
  std::span<const std::byte> data;
  std::uint64_t checksum = 0;

  // Typed view of the data. Throws DTypeMismatch if T does not match dtype.
  template <Element T>
  [[nodiscard]] std::span<const T> as() const {
    check_access(dtype_of_v<T>, alignof(T));
    return {reinterpret_cast<const T*>(data.data()), data.size() / sizeof(T)};
  }

 private:
  void check_access(DType wanted, std::size_t align) const;
};

struct OpenOptions {
  MapOptions map{};
  Advice advice = Advice::Normal;
  bool lock = false;  // try to mlock() the mapping (non-fatal if refused)
};

class Reader {
 public:
  // Map and validate a file. Tensor checksums are NOT verified here (see verify()).
  static Reader open(const std::filesystem::path& path, const OpenOptions& opts = {});
  // Validate an in-memory buffer. The buffer must outlive the Reader.
  static Reader from_bytes(std::span<const std::byte> bytes);

  [[nodiscard]] std::size_t size() const noexcept { return tensors_.size(); }
  [[nodiscard]] std::span<const TensorView> tensors() const noexcept { return tensors_; }
  [[nodiscard]] const TensorView& operator[](std::size_t i) const { return tensors_.at(i); }
  [[nodiscard]] const TensorView* find(std::string_view name) const noexcept;
  [[nodiscard]] const TensorView& at(std::string_view name) const;  // throws NotFound

  // Lazy integrity checks. Throw ChecksumMismatch on the first bad tensor.
  void verify() const;
  void verify(std::string_view name) const;
  [[nodiscard]] bool has_checksums() const noexcept { return (flags_ & kFlagTensorChecksums) != 0; }

  [[nodiscard]] std::uint32_t alignment() const noexcept { return alignment_; }
  [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }
  [[nodiscard]] MappedFile* mapping() noexcept { return file_ ? &*file_ : nullptr; }
  [[nodiscard]] const MappedFile* mapping() const noexcept { return file_ ? &*file_ : nullptr; }

 private:
  Reader() = default;
  void parse();
  void verify_one(const TensorView& t) const;

  std::optional<MappedFile> file_;
  std::span<const std::byte> bytes_;
  std::vector<TensorView> tensors_;
  std::unordered_map<std::string_view, std::size_t> by_name_;
  std::uint16_t flags_ = 0;
  std::uint32_t alignment_ = 0;
};

}  // namespace ftl

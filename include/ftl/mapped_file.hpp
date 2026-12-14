// SPDX-License-Identifier: MIT
// RAII read-only memory mapping with page-cache hints and optional pinning.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace ftl {

enum class Advice { Normal, Sequential, Random, WillNeed, HugePage };

struct MapOptions {
  bool populate = false;  // MAP_POPULATE: pre-fault the whole mapping in mmap()
};

class MappedFile {
 public:
  static MappedFile open(const std::filesystem::path& path, const MapOptions& opts = {});

  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile();

  [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return {data_, size_}; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

  // madvise() over [offset, offset+len) (clamped, page-aligned). Best effort:
  // returns false if the kernel rejected the hint (e.g. HugePage unsupported).
  bool advise(Advice advice, std::size_t offset = 0, std::size_t len = SIZE_MAX) const noexcept;

  // mlock() the mapping so it cannot be paged out ("pinning" on the CPU side).
  // Returns false if refused, typically because RLIMIT_MEMLOCK is too small.
  bool lock() noexcept;
  void unlock() noexcept;
  [[nodiscard]] bool locked() const noexcept { return locked_; }

#ifdef FTL_WITH_CUDA
  // Page-lock the mapping and register it with the CUDA driver so that
  // cudaMemcpyAsync from it is a true async DMA. Throws ftl::Error on failure.
  void cuda_register();
  void cuda_unregister() noexcept;
  [[nodiscard]] bool cuda_registered() const noexcept { return cuda_registered_; }
#endif

 private:
  MappedFile() = default;
  void release() noexcept;

  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
  bool locked_ = false;
  [[maybe_unused]] bool cuda_registered_ = false;
};

// Ask the kernel to evict a file's clean pages from the page cache
// (fdatasync + posix_fadvise(POSIX_FADV_DONTNEED)). Unprivileged and advisory.
bool drop_page_cache(const std::filesystem::path& path) noexcept;

// Fraction of the pages of `region` currently resident in memory (mincore).
// `region` must lie within a single mapping. Returns -1 on error.
double resident_fraction(std::span<const std::byte> region) noexcept;

}  // namespace ftl

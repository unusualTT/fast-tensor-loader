// SPDX-License-Identifier: MIT
// Background warm-up: a small std::jthread pool that touches every page of
// every tensor so that page faults happen before the model's first forward pass.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "ftl/reader.hpp"

namespace ftl {

struct PrefetchOptions {
  unsigned threads = 0;                // 0 = min(hardware_concurrency, 8)
  std::size_t chunk_bytes = 4u << 20;  // work-item granularity
  bool advise_willneed = true;         // issue MADV_WILLNEED per chunk first
};

struct PrefetchStats {
  std::size_t tensors = 0;
  std::uint64_t bytes = 0;
  std::uint64_t pages_touched = 0;
};

class Prefetcher {
 public:
  // Starts immediately. `reader` must outlive the Prefetcher.
  explicit Prefetcher(const Reader& reader, PrefetchOptions opts = {});
  ~Prefetcher();  // requests stop and joins
  Prefetcher(const Prefetcher&) = delete;
  Prefetcher& operator=(const Prefetcher&) = delete;

  void wait();  // block until all work is done (or stopped)
  [[nodiscard]] bool done() const noexcept;
  [[nodiscard]] std::size_t tensors_done() const noexcept { return tensors_done_.load(); }
  [[nodiscard]] bool touched(std::size_t tensor_index) const noexcept;
  [[nodiscard]] PrefetchStats stats() const noexcept;

 private:
  struct Chunk {
    std::size_t tensor;
    std::size_t offset;
    std::size_t len;
  };
  void run(std::stop_token st);

  const Reader* reader_;
  PrefetchOptions opts_;
  std::vector<Chunk> chunks_;
  std::unique_ptr<std::atomic<std::uint64_t>[]> tensor_bytes_;
  std::atomic<std::size_t> next_{0};
  std::atomic<std::size_t> chunks_done_{0};
  std::atomic<std::size_t> tensors_done_{0};
  std::atomic<std::uint64_t> bytes_{0};
  std::atomic<std::uint64_t> pages_{0};
  std::atomic<std::uint64_t> sink_{0};  // keeps page reads observable
  std::vector<std::jthread> workers_;
};

// Blocking convenience wrapper.
PrefetchStats prefetch(const Reader& reader, PrefetchOptions opts = {});

}  // namespace ftl

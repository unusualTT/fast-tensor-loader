// SPDX-License-Identifier: MIT
#include "ftl/prefetch.hpp"

#include <unistd.h>

#include <algorithm>

namespace ftl {

Prefetcher::Prefetcher(const Reader& reader, PrefetchOptions opts) : reader_(&reader), opts_(opts) {
  if (opts_.chunk_bytes == 0) opts_.chunk_bytes = 4u << 20;
  const auto tensors = reader.tensors();
  tensor_bytes_ = std::make_unique<std::atomic<std::uint64_t>[]>(tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const std::size_t n = tensors[i].data.size();
    if (n == 0) {
      tensors_done_.fetch_add(1);  // nothing to touch
      continue;
    }
    for (std::size_t off = 0; off < n; off += opts_.chunk_bytes) {
      chunks_.push_back({i, off, std::min(opts_.chunk_bytes, n - off)});
    }
  }
  unsigned threads =
      opts_.threads != 0 ? opts_.threads : std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
  threads = static_cast<unsigned>(std::min<std::size_t>(threads, std::max<std::size_t>(chunks_.size(), 1)));
  workers_.reserve(threads);
  for (unsigned t = 0; t < threads; ++t) {
    workers_.emplace_back([this](std::stop_token st) { run(st); });
  }
}

Prefetcher::~Prefetcher() {
  for (auto& w : workers_) w.request_stop();
  // std::jthread joins in its destructor.
}

void Prefetcher::run(std::stop_token st) {
  const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  const auto tensors = reader_->tensors();
  const MappedFile* map = reader_->mapping();
  std::uint64_t local = 0;
  while (!st.stop_requested()) {
    const std::size_t idx = next_.fetch_add(1, std::memory_order_relaxed);
    if (idx >= chunks_.size()) break;
    const Chunk& c = chunks_[idx];
    const auto region = tensors[c.tensor].data.subspan(c.offset, c.len);
    if (map != nullptr && opts_.advise_willneed) {
      map->advise(Advice::WillNeed, static_cast<std::size_t>(region.data() - map->bytes().data()), region.size());
    }
    // Read one byte per page; this is what actually faults the page in.
    std::uint64_t pages = 0;
    const auto* p = reinterpret_cast<const volatile unsigned char*>(region.data());
    for (std::size_t off = 0; off < region.size(); off += page, ++pages) local += p[off];
    local += p[region.size() - 1];

    pages_.fetch_add(pages, std::memory_order_relaxed);
    bytes_.fetch_add(c.len, std::memory_order_relaxed);
    const auto before = tensor_bytes_[c.tensor].fetch_add(c.len, std::memory_order_acq_rel);
    if (before + c.len == tensors[c.tensor].data.size()) tensors_done_.fetch_add(1, std::memory_order_release);
    chunks_done_.fetch_add(1, std::memory_order_release);
  }
  sink_.fetch_add(local, std::memory_order_relaxed);
}

void Prefetcher::wait() {
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
}

bool Prefetcher::done() const noexcept {
  return chunks_done_.load(std::memory_order_acquire) == chunks_.size();
}

bool Prefetcher::touched(std::size_t i) const noexcept {
  const auto tensors = reader_->tensors();
  return i < tensors.size() && tensor_bytes_[i].load(std::memory_order_acquire) == tensors[i].data.size();
}

PrefetchStats Prefetcher::stats() const noexcept {
  return {tensors_done_.load(), bytes_.load(), pages_.load()};
}

PrefetchStats prefetch(const Reader& reader, PrefetchOptions opts) {
  Prefetcher p(reader, opts);
  p.wait();
  return p.stats();
}

}  // namespace ftl

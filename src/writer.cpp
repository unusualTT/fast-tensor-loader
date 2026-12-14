// SPDX-License-Identifier: MIT
#include "ftl/writer.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

#include "detail.hpp"
#include "ftl/checksum.hpp"
#include "ftl/error.hpp"

namespace ftl {
namespace {

using detail::store_le;

[[noreturn]] void throw_errno(const std::string& what) {
  throw Error(Errc::Io, what + ": " + std::strerror(errno));
}

void write_all(int fd, std::span<const std::byte> buf) {
  while (!buf.empty()) {
    const ssize_t n = ::write(fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      throw_errno("write failed");
    }
    buf = buf.subspan(static_cast<std::size_t>(n));
  }
}

void write_zeros(int fd, std::uint64_t n) {
  static constexpr std::array<std::byte, 4096> zeros{};
  while (n > 0) {
    const auto k = static_cast<std::size_t>(std::min<std::uint64_t>(n, zeros.size()));
    write_all(fd, std::span(zeros).first(k));
    n -= k;
  }
}

// Owns a temp file until commit(); otherwise closes and unlinks it.
class TempFile {
 public:
  explicit TempFile(const std::filesystem::path& target) {
    const auto dir = target.has_parent_path() ? target.parent_path() : std::filesystem::path(".");
    std::string tmpl = (dir / ("." + target.filename().string() + ".tmp.XXXXXX")).string();
    fd_ = ::mkstemp(tmpl.data());
    if (fd_ < 0) throw_errno("cannot create temp file in '" + dir.string() + "'");
    path_ = tmpl;
    dir_ = dir;
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  ~TempFile() {
    if (fd_ >= 0) ::close(fd_);
    if (!committed_) ::unlink(path_.c_str());
  }
  [[nodiscard]] int fd() const noexcept { return fd_; }

  void commit(const std::filesystem::path& target, bool sync) {
    if (::fchmod(fd_, 0644) != 0) throw_errno("fchmod failed");
    if (sync && ::fsync(fd_) != 0) throw_errno("fsync failed");
    if (::close(std::exchange(fd_, -1)) != 0) throw_errno("close failed");
    if (::rename(path_.c_str(), target.c_str()) != 0) throw_errno("cannot rename to '" + target.string() + "'");
    committed_ = true;
    if (sync) {  // persist the directory entry
      const int dfd = ::open(dir_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
      if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
      }
    }
  }

 private:
  int fd_ = -1;
  bool committed_ = false;
  std::string path_;
  std::filesystem::path dir_;
};

}  // namespace

Writer::Writer(WriterOptions opts) : opts_(std::move(opts)) {
  if (!detail::valid_alignment(opts_.alignment)) {
    throw Error(Errc::InvalidArgument, "alignment must be a power of two in [64, 1 MiB]");
  }
}

void Writer::add(std::string name, DType dtype, const Shape& shape, std::span<const std::byte> data) {
  if (name.empty() || name.size() > std::numeric_limits<std::uint16_t>::max()) {
    throw Error(Errc::InvalidArgument, "tensor name must be 1..65535 bytes");
  }
  if (static_cast<std::uint8_t>(dtype) >= kDTypeCount) throw Error(Errc::InvalidArgument, "invalid dtype");
  std::uint64_t nbytes = 0;
  if (!detail::checked_mul(shape.numel(), dtype_size(dtype), nbytes) || nbytes != data.size()) {
    throw Error(Errc::InvalidArgument,
                "tensor '" + name + "': data size " + std::to_string(data.size()) + " does not match shape x dtype");
  }
  if (pending_.size() >= kMaxTensors) throw Error(Errc::InvalidArgument, "too many tensors");
  if (!names_.insert(name).second) throw Error(Errc::InvalidArgument, "duplicate tensor name '" + name + "'");
  pending_.push_back({std::move(name), dtype, shape, data});
}

void Writer::write(const std::filesystem::path& path) const {
  // Layout: [header][index entries][name table][pad][tensor 0][pad][tensor 1]...
  std::uint64_t names_size = 0;
  for (const auto& p : pending_) names_size += p.name.size();
  if (names_size > std::numeric_limits<std::uint32_t>::max()) throw Error(Errc::InvalidArgument, "names too large");
  const std::uint64_t entries_size = pending_.size() * kEntrySize;
  const std::uint64_t index_size = entries_size + names_size;
  const std::uint64_t data_offset = detail::align_up(kHeaderSize + index_size, opts_.alignment);

  std::vector<std::byte> head(static_cast<std::size_t>(kHeaderSize + index_size));
  const std::span<std::byte> index = std::span(head).subspan(kHeaderSize);
  std::uint64_t cursor = data_offset;
  std::uint64_t file_size = data_offset;  // the file ends right after the last tensor
  std::uint32_t name_cursor = 0;
  for (std::size_t i = 0; i < pending_.size(); ++i) {
    const auto& p = pending_[i];
    const auto e = index.subspan(i * kEntrySize, kEntrySize);
    store_le<std::uint64_t>(e, 0, cursor);
    store_le<std::uint64_t>(e, 8, p.data.size());
    store_le<std::uint64_t>(e, 16, opts_.checksums ? xxh64(p.data) : 0);
    store_le<std::uint32_t>(e, 24, name_cursor);
    store_le<std::uint16_t>(e, 28, static_cast<std::uint16_t>(p.name.size()));
    e[30] = static_cast<std::byte>(p.dtype);
    e[31] = static_cast<std::byte>(p.shape.ndim());
    for (std::size_t d = 0; d < p.shape.ndim(); ++d) store_le<std::uint64_t>(e, 32 + d * 8, p.shape[d]);
    std::memcpy(index.data() + entries_size + name_cursor, p.name.data(), p.name.size());
    name_cursor += static_cast<std::uint32_t>(p.name.size());
    file_size = cursor + p.data.size();
    cursor = detail::align_up(file_size, opts_.alignment);
  }
  const std::span<std::byte> h = std::span(head).first(kHeaderSize);
  std::memcpy(h.data(), kMagic.data(), kMagic.size());
  store_le<std::uint16_t>(h, 8, kVersion);
  store_le<std::uint16_t>(h, 10, opts_.checksums ? kFlagTensorChecksums : 0);
  store_le<std::uint32_t>(h, 12, opts_.alignment);
  store_le<std::uint64_t>(h, 16, pending_.size());
  store_le<std::uint64_t>(h, 24, kHeaderSize);
  store_le<std::uint64_t>(h, 32, index_size);
  store_le<std::uint64_t>(h, 40, data_offset);
  store_le<std::uint64_t>(h, 48, file_size);
  store_le<std::uint64_t>(h, 56, xxh64(index));

  TempFile tmp(path);
  write_all(tmp.fd(), head);
  std::uint64_t pos = head.size();
  for (std::size_t i = 0; i < pending_.size(); ++i) {
    const auto aligned = detail::align_up(pos, opts_.alignment);
    write_zeros(tmp.fd(), aligned - pos);
    write_all(tmp.fd(), pending_[i].data);
    pos = aligned + pending_[i].data.size();
    if (opts_.on_progress) opts_.on_progress(i + 1, pending_.size());
  }
  write_zeros(tmp.fd(), file_size - pos);  // only non-zero when there are no tensors
  tmp.commit(path, opts_.fsync);
}

}  // namespace ftl

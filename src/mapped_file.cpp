// SPDX-License-Identifier: MIT
#include "ftl/mapped_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "ftl/error.hpp"

namespace ftl {
namespace {

std::size_t page_size() noexcept {
  static const std::size_t ps = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  return ps;
}

[[noreturn]] void throw_errno(const std::string& what, const std::filesystem::path& p) {
  throw Error(Errc::Io, what + " '" + p.string() + "': " + std::strerror(errno));
}

struct Fd {
  int fd = -1;
  ~Fd() {
    if (fd >= 0) ::close(fd);
  }
};

}  // namespace

MappedFile MappedFile::open(const std::filesystem::path& path, const MapOptions& opts) {
  Fd f{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
  if (f.fd < 0) throw_errno("cannot open", path);
  struct stat st {};
  if (::fstat(f.fd, &st) != 0) throw_errno("cannot stat", path);
  if (!S_ISREG(st.st_mode)) throw Error(Errc::Io, "not a regular file: '" + path.string() + "'");

  MappedFile m;
  m.size_ = static_cast<std::size_t>(st.st_size);
  if (m.size_ == 0) return m;  // mmap(0) is invalid; an empty span is fine

  int flags = MAP_PRIVATE;
  if (opts.populate) flags |= MAP_POPULATE;
  void* p = ::mmap(nullptr, m.size_, PROT_READ, flags, f.fd, 0);
  if (p == MAP_FAILED) throw_errno("mmap failed for", path);
  m.data_ = static_cast<std::byte*>(p);
  return m;  // the fd can be closed; the mapping keeps the file alive
}

MappedFile::MappedFile(MappedFile&& o) noexcept
    : data_(std::exchange(o.data_, nullptr)),
      size_(std::exchange(o.size_, 0)),
      locked_(std::exchange(o.locked_, false)),
      cuda_registered_(std::exchange(o.cuda_registered_, false)) {}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
  if (this != &o) {
    release();
    data_ = std::exchange(o.data_, nullptr);
    size_ = std::exchange(o.size_, 0);
    locked_ = std::exchange(o.locked_, false);
    cuda_registered_ = std::exchange(o.cuda_registered_, false);
  }
  return *this;
}

MappedFile::~MappedFile() {
  release();
}

void MappedFile::release() noexcept {
  if (data_ == nullptr) return;
#ifdef FTL_WITH_CUDA
  cuda_unregister();
#endif
  unlock();
  ::munmap(data_, size_);
  data_ = nullptr;
  size_ = 0;
}

bool MappedFile::advise(Advice advice, std::size_t offset, std::size_t len) const noexcept {
  if (data_ == nullptr || offset >= size_) return true;
  len = std::min(len, size_ - offset);
  const std::size_t start = offset & ~(page_size() - 1);  // madvise needs a page-aligned address
  len += offset - start;
  int a = MADV_NORMAL;
  switch (advice) {
    case Advice::Normal: a = MADV_NORMAL; break;
    case Advice::Sequential: a = MADV_SEQUENTIAL; break;
    case Advice::Random: a = MADV_RANDOM; break;
    case Advice::WillNeed: a = MADV_WILLNEED; break;
    case Advice::HugePage:
#ifdef MADV_HUGEPAGE
      a = MADV_HUGEPAGE;
      break;
#else
      return false;
#endif
  }
  return ::madvise(data_ + start, len, a) == 0;
}

bool MappedFile::lock() noexcept {
  if (locked_ || data_ == nullptr) return locked_;
  locked_ = ::mlock(data_, size_) == 0;
  return locked_;
}

void MappedFile::unlock() noexcept {
  if (locked_) ::munlock(data_, size_);
  locked_ = false;
}

bool drop_page_cache(const std::filesystem::path& path) noexcept {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  ::fdatasync(fd);  // dirty pages cannot be dropped
  const bool ok = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
  ::close(fd);
  return ok;
}

double resident_fraction(std::span<const std::byte> region) noexcept {
  if (region.empty()) return 1.0;
  const auto addr = reinterpret_cast<std::uintptr_t>(region.data());
  const std::uintptr_t start = addr & ~(page_size() - 1);
  const std::size_t len = region.size() + (addr - start);
  const std::size_t pages = (len + page_size() - 1) / page_size();
  std::vector<unsigned char> vec(pages);
  if (::mincore(reinterpret_cast<void*>(start), len, vec.data()) != 0) return -1.0;
  const auto resident = std::count_if(vec.begin(), vec.end(), [](unsigned char c) { return (c & 1) != 0; });
  return static_cast<double>(resident) / static_cast<double>(pages);
}

}  // namespace ftl

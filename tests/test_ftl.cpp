// SPDX-License-Identifier: MIT
#include <stdlib.h>  // mkdtemp

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "detail.hpp"
#include "ftl/ftl.hpp"
#include "harness.hpp"

namespace fs = std::filesystem;
using ftl::DType;
using ftl::Errc;
using Bytes = std::vector<std::byte>;

namespace {

struct TempDir {
  fs::path path;
  TempDir() {
    std::string tmpl = (fs::temp_directory_path() / "ftl_test.XXXXXX").string();
    if (::mkdtemp(tmpl.data()) == nullptr) throw std::runtime_error("mkdtemp failed");
    path = tmpl;
  }
  ~TempDir() { fs::remove_all(path); }
  [[nodiscard]] std::size_t file_count() const {
    return static_cast<std::size_t>(std::distance(fs::directory_iterator(path), fs::directory_iterator{}));
  }
};

Bytes read_file(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  Bytes b(fs::file_size(p));
  in.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()));
  return b;
}

void write_file(const fs::path& p, const Bytes& b) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// Test data for every dtype, kept alive for the duration of a test.
struct Sample {
  std::vector<float> f32 = {1.5f, -2.0f, 3.25f, 0.0f, 1e-3f, 42.0f};
  std::vector<ftl::f16> f16 = {{0x3c00}, {0xc000}, {0x7bff}};
  std::vector<ftl::bf16> bf16 = {{0x3f80}, {0x4000}};
  std::vector<std::int8_t> i8 = {-128, 0, 127, 5, 6};
  std::vector<std::uint8_t> u8 = {0, 1, 255};
  std::vector<std::int32_t> i32 = {std::numeric_limits<std::int32_t>::min(), 7, 8, 9};
  std::vector<std::int64_t> i64 = {std::numeric_limits<std::int64_t>::max(), -1};
  float scalar = 3.0f;

  void add_all(ftl::Writer& w) const {
    w.add<float>("layers.0.weight", {2, 3}, f32);
    w.add<ftl::f16>("f16", {3}, f16);
    w.add<ftl::bf16>("bf16", {1, 2}, bf16);
    w.add<std::int8_t>("i8", {5}, i8);
    w.add<std::uint8_t>("u8", {3, 1}, u8);
    w.add<std::int32_t>("i32", {2, 2}, i32);
    w.add<std::int64_t>("i64", {2}, i64);
    w.add<float>("scalar", {}, std::span(&scalar, 1));
    w.add<float>("empty", {0, 4}, std::span<const float>{});
  }
};

fs::path write_sample(const TempDir& d, std::uint32_t alignment = ftl::kDefaultAlignment) {
  static const Sample s;
  ftl::Writer w({.alignment = alignment, .checksums = true, .fsync = false});
  s.add_all(w);
  const auto p = d.path / "sample.ftl";
  w.write(p);
  return p;
}

// After patching an index entry, recompute the index checksum so the test
// exercises the field validation rather than the checksum check.
void fix_index_checksum(Bytes& b) {
  using ftl::detail::load_le;
  const auto off = load_le<std::uint64_t>(b, 24);
  const auto size = load_le<std::uint64_t>(b, 32);
  if (off > b.size() || size > b.size() - off) return;  // header itself is garbage
  ftl::detail::store_le<std::uint64_t>(b, 56, ftl::xxh64(std::span(b).subspan(off, size)));
}

constexpr std::size_t entry(std::size_t i) {
  return ftl::kHeaderSize + i * ftl::kEntrySize;
}

template <typename T>
bool same(std::span<const T> a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

}  // namespace

TEST(xxh64_reference_vectors) {
  const auto h = [](std::string_view s, std::uint64_t seed = 0) {
    return ftl::xxh64(std::as_bytes(std::span(s.data(), s.size())), seed);
  };
  CHECK(h("") == 0xEF46DB3751D8E999ULL);
  CHECK(h("a") == 0xD24EC4F1A98C6E5BULL);
  CHECK(h("abc") == 0x44BC2CF5AD770999ULL);
  CHECK(h("Nobody inspects the spammish repetition") == 0xFBCEA83C8A378BF1ULL);
  std::string long_input;  // exercises the 32-byte stripe loop and every tail path
  for (int i = 0; i < 1280; ++i) long_input.push_back(static_cast<char>(i % 256));
  CHECK(h(long_input) == 0xAFC184AD7938A354ULL);
}

TEST(round_trip_all_dtypes) {
  const Sample s;
  for (const std::uint32_t align : {ftl::kDefaultAlignment, ftl::kPageAlignment}) {
    TempDir d;
    const auto r = ftl::Reader::open(write_sample(d, align));
    CHECK(r.size() == 9);
    CHECK(r.alignment() == align);
    CHECK(same(r.at("layers.0.weight").as<float>(), s.f32));
    CHECK(r.at("layers.0.weight").shape == ftl::Shape({2, 3}));
    CHECK(same(r.at("f16").as<ftl::f16>(), s.f16));
    CHECK(same(r.at("bf16").as<ftl::bf16>(), s.bf16));
    CHECK(same(r.at("i8").as<std::int8_t>(), s.i8));
    CHECK(same(r.at("u8").as<std::uint8_t>(), s.u8));
    CHECK(same(r.at("i32").as<std::int32_t>(), s.i32));
    CHECK(same(r.at("i64").as<std::int64_t>(), s.i64));
    CHECK(r.at("scalar").shape.ndim() == 0 && r.at("scalar").as<float>()[0] == 3.0f);
    CHECK(r.at("empty").data.empty() && r.at("empty").shape.numel() == 0);
    CHECK(r.find("missing") == nullptr);
    CHECK_THROWS_CODE(r.at("missing"), Errc::NotFound);
    r.verify();
  }
}

TEST(every_tensor_is_aligned) {
  for (const std::uint32_t align : {64u, 4096u}) {
    TempDir d;
    const auto r = ftl::Reader::open(write_sample(d, align));
    for (const auto& t : r.tensors()) {
      CHECK(static_cast<std::size_t>(t.data.data() - r.bytes().data()) % align == 0);
      CHECK(reinterpret_cast<std::uintptr_t>(t.data.data()) % align == 0);  // mmap base is page aligned
    }
  }
}

TEST(empty_file_round_trip) {
  TempDir d;
  ftl::Writer({.alignment = 64, .checksums = true, .fsync = false}).write(d.path / "e.ftl");
  const auto r = ftl::Reader::open(d.path / "e.ftl");
  CHECK(r.size() == 0);
  CHECK(ftl::prefetch(r).tensors == 0);
}

TEST(checksum_detects_corruption) {
  TempDir d;
  const auto p = write_sample(d);
  auto b = read_file(p);
  const auto off = ftl::detail::load_le<std::uint64_t>(b, entry(3));  // "i8"
  b[off] ^= std::byte{0x01};
  write_file(p, b);
  const auto r = ftl::Reader::open(p);  // lazy: open succeeds
  r.verify("layers.0.weight");
  CHECK_THROWS_CODE(r.verify("i8"), Errc::ChecksumMismatch);
  CHECK_THROWS_CODE(r.verify(), Errc::ChecksumMismatch);
}

TEST(index_corruption_rejected_at_open) {
  TempDir d;
  const auto p = write_sample(d);
  auto b = read_file(p);
  b[entry(9) + 2] ^= std::byte{0x20};  // a byte in the name table (after 9 entries)
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::ChecksumMismatch);
}

TEST(truncated_file_rejected) {
  TempDir d;
  const auto b = read_file(write_sample(d));
  for (const std::size_t n :
       {std::size_t{0}, std::size_t{10}, std::size_t{63}, std::size_t{64}, std::size_t{200}, b.size() - 1}) {
    const Bytes cut(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(n));
    CHECK_THROWS_CODE(ftl::Reader::from_bytes(cut), Errc::Truncated);
    write_file(d.path / "cut.ftl", cut);
    CHECK_THROWS_CODE(ftl::Reader::open(d.path / "cut.ftl"), Errc::Truncated);
  }
}

TEST(bad_header_rejected) {
  TempDir d;
  const auto good = read_file(write_sample(d));
  auto b = good;
  b[1] = std::byte{'X'};
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::BadMagic);
  b = good;
  ftl::detail::store_le<std::uint16_t>(b, 8, 99);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::UnsupportedVersion);
  b = good;
  ftl::detail::store_le<std::uint32_t>(b, 12, 100);  // not a power of two
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Corrupt);
  b = good;
  ftl::detail::store_le<std::uint64_t>(b, 24, std::numeric_limits<std::uint64_t>::max() - 8);  // index offset
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Overflow);
  b = good;
  ftl::detail::store_le<std::uint64_t>(b, 16, 1000);  // tensor count larger than index
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Corrupt);
  b = good;
  b.push_back(std::byte{0});
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Corrupt);  // trailing garbage
}

TEST(out_of_bounds_offset_and_length_rejected) {
  TempDir d;
  const auto good = read_file(write_sample(d));
  using ftl::detail::store_le;
  auto b = good;
  store_le<std::uint64_t>(b, entry(0), ftl::detail::align_up(good.size() + 64, 64));  // offset past EOF
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::OutOfBounds);

  b = good;
  store_le<std::uint64_t>(b, entry(0), 0);  // offset inside header
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::OutOfBounds);

  b = good;  // last tensor ("empty", 0 bytes): make it 16 x f32 hanging past EOF
  store_le<std::uint64_t>(b, entry(8) + 8, 64);
  store_le<std::uint64_t>(b, entry(8) + 32, 16);
  store_le<std::uint64_t>(b, entry(8) + 40, 0);
  b[entry(8) + 31] = std::byte{1};  // ndim = 1
  store_le<std::uint64_t>(b, entry(8), ftl::detail::align_up(good.size() - 32, 64));
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::OutOfBounds);

  b = good;
  store_le<std::uint64_t>(b, entry(0) + 8, 28);  // length disagrees with shape
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Corrupt);

  b = good;
  store_le<std::uint32_t>(b, entry(0) + 24, 0xFFFFFFF0u);  // name offset outside string table
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::OutOfBounds);

  b = good;  // offset + length wraps around 2^64
  store_le<std::uint64_t>(b, entry(0), 0xFFFFFFFFFFFFFFF8ULL);
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Overflow);

  b = good;  // tensor 1 aliases tensor 0
  store_le<std::uint64_t>(b, entry(1), ftl::detail::load_le<std::uint64_t>(good, entry(0)));
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Corrupt);
}

TEST(shape_product_overflow_rejected) {
  TempDir d;
  auto b = read_file(write_sample(d));
  using ftl::detail::store_le;
  store_le<std::uint64_t>(b, entry(0) + 32, 1ULL << 40);  // dims {2^40, 2^40}: numel overflows
  store_le<std::uint64_t>(b, entry(0) + 40, 1ULL << 40);
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Overflow);

  b = read_file(d.path / "sample.ftl");
  store_le<std::uint64_t>(b, entry(0) + 32, 1ULL << 62);  // numel fits, numel * 4 bytes does not
  store_le<std::uint64_t>(b, entry(0) + 40, 1);
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Overflow);

  b = read_file(d.path / "sample.ftl");
  b[entry(0) + 31] = std::byte{9};  // ndim > 8
  fix_index_checksum(b);
  CHECK_THROWS_CODE(ftl::Reader::from_bytes(b), Errc::Corrupt);
}

TEST(random_mutations_never_crash) {
  // Poor man's fuzzing: every mutated file must either parse or throw ftl::Error.
  TempDir d;
  const auto good = read_file(write_sample(d));
  std::mt19937_64 rng(1234);
  int parsed = 0;
  for (int iter = 0; iter < 3000; ++iter) {
    auto b = good;
    const int flips = 1 + static_cast<int>(rng() % 4);
    for (int k = 0; k < flips; ++k)
      b[rng() % (iter % 2 ? b.size() : ftl::kHeaderSize + 9 * ftl::kEntrySize)] ^=
          static_cast<std::byte>(1u << (rng() % 8));
    if (iter % 3 == 0) fix_index_checksum(b);
    try {
      const auto r = ftl::Reader::from_bytes(b);
      for (const auto& t : r.tensors())
        (void)std::accumulate(t.data.begin(), t.data.end(), 0,
                              [](int a, std::byte x) { return a + std::to_integer<int>(x); });
      ++parsed;
    } catch (const ftl::Error&) {
    }
  }
  CHECK(parsed < 3000);
}

TEST(dtype_mismatch_throws) {
  TempDir d;
  const auto r = ftl::Reader::open(write_sample(d));
  CHECK_THROWS_CODE(r.at("layers.0.weight").as<std::int32_t>(), Errc::DTypeMismatch);
  CHECK_THROWS_CODE(r.at("i8").as<std::uint8_t>(), Errc::DTypeMismatch);
  CHECK_THROWS_CODE(r.at("bf16").as<ftl::f16>(), Errc::DTypeMismatch);
}

TEST(prefetch_touches_all_tensors) {
  TempDir d;
  std::vector<std::vector<float>> data;
  ftl::Writer w({.alignment = 4096, .checksums = false, .fsync = false});
  std::uint64_t total = 0;
  for (int i = 0; i < 37; ++i) {
    data.emplace_back(static_cast<std::size_t>(1000 * (i + 1) + i), static_cast<float>(i));
    total += data.back().size() * sizeof(float);
    w.add<float>("t" + std::to_string(i), {data.back().size()}, data.back());
  }
  w.write(d.path / "p.ftl");
  const auto r = ftl::Reader::open(d.path / "p.ftl");
  ftl::Prefetcher pf(r, {.threads = 3, .chunk_bytes = 16 * 1024, .advise_willneed = true});
  pf.wait();
  CHECK(pf.done());
  CHECK(pf.tensors_done() == r.size());
  for (std::size_t i = 0; i < r.size(); ++i) CHECK(pf.touched(i));
  CHECK(pf.stats().bytes == total);
  CHECK(pf.stats().pages_touched >= total / 4096);
  CHECK(ftl::resident_fraction(r.bytes()) > 0.99);
}

TEST(writer_validates_input) {
  ftl::Writer w;
  const std::vector<float> v(6);
  CHECK_THROWS_CODE(w.add<float>("x", {2, 2}, v), Errc::InvalidArgument);  // size mismatch
  CHECK_THROWS_CODE(w.add<float>("", {6}, v), Errc::InvalidArgument);
  CHECK_THROWS_CODE(w.add<float>("x", {1, 1, 1, 1, 1, 1, 1, 1, 6}, v), Errc::InvalidArgument);
  w.add<float>("x", {6}, v);
  CHECK_THROWS_CODE(w.add<float>("x", {6}, v), Errc::InvalidArgument);  // duplicate
  CHECK_THROWS_CODE(ftl::Writer({.alignment = 100, .checksums = true, .fsync = true}), Errc::InvalidArgument);
}

TEST(writer_is_atomic) {
  TempDir d;
  const auto p = write_sample(d);
  const auto original = read_file(p);
  CHECK(d.file_count() == 1);

  // Failure mid-write (progress callback throws after the 2nd tensor).
  const Sample s;
  ftl::Writer w({.alignment = 64, .checksums = true, .fsync = false, .on_progress = [](std::size_t done, std::size_t) {
                   if (done == 2) throw std::runtime_error("simulated disk failure");
                 }});
  s.add_all(w);
  bool threw = false;
  try {
    w.write(p);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(read_file(p) == original);  // destination untouched
  CHECK(d.file_count() == 1);       // temp file cleaned up

  // Failure at rename (destination is a directory).
  fs::create_directory(d.path / "dir.ftl");
  ftl::Writer w2({.alignment = 64, .checksums = true, .fsync = false});
  s.add_all(w2);
  CHECK_THROWS_CODE(w2.write(d.path / "dir.ftl"), Errc::Io);
  CHECK(d.file_count() == 2);

  // Unwritable directory.
  CHECK_THROWS_CODE(w2.write(d.path / "no" / "such" / "dir.ftl"), Errc::Io);
}

TEST(mapped_file_hints_and_lock) {
  TempDir d;
  auto r =
      ftl::Reader::open(write_sample(d), {.map = {.populate = true}, .advice = ftl::Advice::Sequential, .lock = false});
  auto* m = r.mapping();
  CHECK(m != nullptr);
  CHECK(m->advise(ftl::Advice::WillNeed, 100, 5000));
  CHECK(m->advise(ftl::Advice::Random));
  const bool locked = m->lock();  // may be refused by RLIMIT_MEMLOCK; must not crash
  CHECK(m->locked() == locked);
  m->unlock();
  CHECK(!m->locked());
  CHECK(ftl::drop_page_cache(d.path / "sample.ftl"));
  CHECK_THROWS_CODE(ftl::MappedFile::open(d.path / "nope.ftl"), Errc::Io);
}

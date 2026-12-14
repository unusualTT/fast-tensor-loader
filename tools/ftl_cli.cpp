// SPDX-License-Identifier: MIT
// ftl: generate, inspect, verify and benchmark .ftl files.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "ftl/ftl.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// --key value / --flag parsing; positional arguments are collected in order.
struct Args {
  std::map<std::string, std::string> kv;
  std::vector<std::string> pos;
  Args(int argc, char** argv, int first) {
    for (int i = first; i < argc; ++i) {
      std::string a = argv[i];
      if (a.rfind("--", 0) == 0) {
        kv[a.substr(2)] = (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) ? argv[++i] : "1";
      } else {
        pos.push_back(a);
      }
    }
  }
  [[nodiscard]] std::string get(const std::string& k, const std::string& def) const {
    const auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
  [[nodiscard]] std::uint64_t num(const std::string& k, std::uint64_t def) const {
    const auto it = kv.find(k);
    return it == kv.end() ? def : std::stoull(it->second);
  }
};

std::string shape_str(const ftl::Shape& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.ndim(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
  return out + "]";
}

std::string human(double bytes) {
  const char* units[] = {"B", "KiB", "MiB", "GiB"};
  int u = 0;
  while (bytes >= 1024.0 && u < 3) bytes /= 1024.0, ++u;
  char buf[32];
  std::snprintf(buf, sizeof buf, u == 0 ? "%.0f %s" : "%.2f %s", bytes, units[u]);
  return buf;
}

// ---------------------------------------------------------------- gen
struct Spec {
  std::string name;
  ftl::DType dtype;
  ftl::Shape shape;
};

// A decoder-only transformer layout (embeddings, N x {norms, attention with
// grouped KV heads, gated MLP}, final norm, LM head), sized to the target.
std::vector<Spec> model_layout(std::uint64_t n_tensors, std::uint64_t target_bytes) {
  const std::uint64_t vocab = 32000;
  const std::uint64_t layers = (n_tensors - 3) / 9, extra = (n_tensors - 3) % 9;
  auto build = [&](std::uint64_t d) {
    const std::uint64_t kv = d / 4, ffn = (8 * d / 3 + 63) / 64 * 64;
    using ftl::DType;
    std::vector<Spec> s{{"model.embed_tokens.weight", DType::BF16, {vocab, d}}};
    for (std::uint64_t l = 0; l < layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      s.push_back({p + "input_layernorm.weight", DType::F32, {d}});
      s.push_back({p + "self_attn.q_proj.weight", DType::BF16, {d, d}});
      s.push_back({p + "self_attn.k_proj.weight", DType::BF16, {kv, d}});
      s.push_back({p + "self_attn.v_proj.weight", DType::BF16, {kv, d}});
      s.push_back({p + "self_attn.o_proj.weight", DType::BF16, {d, d}});
      s.push_back({p + "post_attention_layernorm.weight", DType::F32, {d}});
      s.push_back({p + "mlp.gate_proj.weight", DType::BF16, {ffn, d}});
      s.push_back({p + "mlp.up_proj.weight", DType::BF16, {ffn, d}});
      s.push_back({p + "mlp.down_proj.weight", DType::BF16, {d, ffn}});
      if (l < extra) s.push_back({p + "self_attn.q_proj.bias", DType::F32, {d}});
    }
    s.push_back({"model.norm.weight", DType::F32, {d}});
    s.push_back({"lm_head.weight", DType::BF16, {vocab, d}});
    return s;
  };
  auto bytes = [](const std::vector<Spec>& s) {
    std::uint64_t b = 0;
    for (const auto& t : s) b += t.shape.numel() * ftl::dtype_size(t.dtype);
    return b;
  };
  std::uint64_t d = 64;
  while (bytes(build(d + 64)) <= target_bytes) d += 64;
  return build(d);
}

int cmd_gen(const Args& a) {
  const std::string out = a.get("out", "");
  const auto n = a.num("tensors", 200), mb = a.num("size-mb", 1024), seed = a.num("seed", 42);
  if (out.empty() || n < 12) {
    std::fprintf(stderr, "usage: ftl gen --out FILE [--tensors N>=12] [--size-mb MB] [--seed S] [--align 64|4096]\n");
    return 2;
  }
  const auto specs = model_layout(n, mb << 20);
  std::vector<std::vector<std::byte>> storage;
  storage.reserve(specs.size());
  ftl::Writer w({.alignment = static_cast<std::uint32_t>(a.num("align", 64))});
  std::uint64_t state = seed;
  auto next = [&state] {  // splitmix64: fast and deterministic
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  const auto t0 = Clock::now();
  for (const auto& s : specs) {
    auto& buf = storage.emplace_back(s.shape.numel() * ftl::dtype_size(s.dtype));
    if (s.dtype == ftl::DType::F32) {  // norm weights / biases: values near 1.0
      for (std::size_t i = 0; i + 4 <= buf.size(); i += 4) {
        const float v = 1.0f + static_cast<float>(next() % 1000) * 1e-5f;
        std::memcpy(buf.data() + i, &v, 4);
      }
    } else {  // bf16 weights with small magnitudes (|x| in ~[2^-8, 2^-6))
      for (std::size_t i = 0; i + 8 <= buf.size(); i += 8) {
        const std::uint64_t r = (next() & 0x807F807F807F807FULL) | 0x3C003C003C003C00ULL;
        std::memcpy(buf.data() + i, &r, 8);
      }
    }
    w.add(s.name, s.dtype, s.shape, buf);
  }
  w.write(out);
  std::printf("wrote %s: %zu tensors, %s in %.2f s\n", out.c_str(), specs.size(),
              human(static_cast<double>(std::filesystem::file_size(out))).c_str(), seconds_since(t0));
  return 0;
}

// ---------------------------------------------------------------- info / verify
int cmd_info(const Args& a) {
  if (a.pos.empty()) return std::fprintf(stderr, "usage: ftl info FILE\n"), 2;
  const auto r = ftl::Reader::open(a.pos[0]);
  std::printf("%s: %zu tensors, %s, alignment %u, checksums %s\n\n", a.pos[0].c_str(), r.size(),
              human(static_cast<double>(r.bytes().size())).c_str(), r.alignment(),
              r.has_checksums() ? "xxh64" : "none");
  std::size_t w = 4;
  for (const auto& t : r.tensors()) w = std::max(w, t.name.size());
  const int nw = static_cast<int>(w);
  std::printf("%5s  %-*s  %-5s  %-20s  %12s  %12s\n", "#", nw, "name", "dtype", "shape", "offset", "bytes");
  for (std::size_t i = 0; i < r.size(); ++i) {
    const auto& t = r[i];
    std::printf("%5zu  %-*.*s  %-5s  %-20s  %12zu  %12zu\n", i, nw, static_cast<int>(t.name.size()), t.name.data(),
                ftl::dtype_name(t.dtype).data(), shape_str(t.shape).c_str(),
                static_cast<std::size_t>(t.data.data() - r.bytes().data()), t.data.size());
  }
  return 0;
}

int cmd_verify(const Args& a) {
  if (a.pos.empty()) return std::fprintf(stderr, "usage: ftl verify FILE\n"), 2;
  const auto t0 = Clock::now();
  const auto r = ftl::Reader::open(a.pos[0], {.advice = ftl::Advice::Sequential});
  if (!r.has_checksums()) return std::printf("%s: structure OK, no tensor checksums stored\n", a.pos[0].c_str()), 0;
  std::size_t bad = 0;
  for (const auto& t : r.tensors()) {
    try {
      r.verify(t.name);
    } catch (const ftl::Error& e) {
      std::printf("FAIL %s\n", e.what());
      ++bad;
    }
  }
  const double s = seconds_since(t0);
  std::printf("%s: %zu/%zu tensors OK, %s checked in %.3f s (%.2f GB/s)\n", a.pos[0].c_str(), r.size() - bad, r.size(),
              human(static_cast<double>(r.bytes().size())).c_str(), s, static_cast<double>(r.bytes().size()) / s / 1e9);
  return bad == 0 ? 0 : 1;
}

// ---------------------------------------------------------------- bench
std::uint64_t touch_pages(std::span<const std::byte> s) {
  std::uint64_t sum = 0;
  const auto* p = reinterpret_cast<const volatile unsigned char*>(s.data());
  for (std::size_t i = 0; i < s.size(); i += 4096) sum += p[i];
  return sum;
}

std::uint64_t g_sink = 0;  // defeats dead-code elimination

double naive_load(const std::string& path) {  // read + parse + copy each tensor
  const auto t0 = Clock::now();
  std::ifstream in(path, std::ios::binary);
  std::vector<char> buf(std::filesystem::file_size(path));
  in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
  const auto r = ftl::Reader::from_bytes(std::as_bytes(std::span(buf)));
  std::vector<std::vector<std::byte>> tensors;
  tensors.reserve(r.size());
  for (const auto& t : r.tensors()) tensors.emplace_back(t.data.begin(), t.data.end());
  for (const auto& t : tensors) g_sink += t.empty() ? 0 : std::to_integer<unsigned>(t.back());
  return seconds_since(t0);
}

double mmap_first(const std::string& path) {  // open + first tensor's pages touched
  const auto t0 = Clock::now();
  const auto r = ftl::Reader::open(path);
  g_sink += touch_pages(r[0].data);
  return seconds_since(t0);
}

double mmap_touch_all(const std::string& path) {  // open + single-threaded touch of every page
  const auto t0 = Clock::now();
  const auto r = ftl::Reader::open(path, {.advice = ftl::Advice::Sequential});
  for (const auto& t : r.tensors()) g_sink += touch_pages(t.data);
  return seconds_since(t0);
}

double mmap_prefetch(const std::string& path, unsigned threads) {  // open + parallel prefetch
  const auto t0 = Clock::now();
  const auto r = ftl::Reader::open(path);
  g_sink += ftl::prefetch(r, {.threads = threads, .chunk_bytes = 4u << 20, .advise_willneed = true}).pages_touched;
  return seconds_since(t0);
}

int cmd_bench(const Args& a) {
  if (a.pos.empty()) return std::fprintf(stderr, "usage: ftl bench FILE [--runs N] [--threads T]\n"), 2;
  const std::string path = a.pos[0];
  const auto runs = std::max<std::uint64_t>(1, a.num("runs", 3));
  const auto threads = static_cast<unsigned>(a.num("threads", 0));
  const auto file_bytes = static_cast<double>(std::filesystem::file_size(path));
  double first_bytes = 0, residency_after_drop = -1;
  {
    const auto r = ftl::Reader::open(path);
    first_bytes = static_cast<double>(r[0].data.size());
    r.verify();  // also warms the cache once
  }

  struct Mode {
    const char* name;
    std::function<double()> fn;
    double bytes;
  };
  const unsigned eff_threads = threads ? threads : std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
  const std::string pf_name = "mmap + prefetch (" + std::to_string(eff_threads) + " threads)";
  const std::vector<Mode> modes = {
      {"naive read+parse+copy", [&] { return naive_load(path); }, file_bytes},
      {"mmap open, 1st tensor", [&] { return mmap_first(path); }, first_bytes},
      {"mmap + touch all (1 thread)", [&] { return mmap_touch_all(path); }, file_bytes},
      {pf_name.c_str(), [&] { return mmap_prefetch(path, threads); }, file_bytes},
  };

  std::printf("file: %s (%s), first tensor %s, %llu runs per cell, median reported\n\n", path.c_str(),
              human(file_bytes).c_str(), human(first_bytes).c_str(), static_cast<unsigned long long>(runs));
  std::printf("%-30s  %-5s  %10s  %10s  %10s  %8s  %9s\n", "mode", "cache", "bytes", "median ms", "min ms", "GB/s",
              "vs naive");
  for (const bool cold : {true, false}) {
    double naive_median = 0;
    for (const auto& m : modes) {
      std::vector<double> t;
      for (std::uint64_t i = 0; i < runs; ++i) {
        if (cold) {
          ftl::drop_page_cache(path);
          if (residency_after_drop < 0) {  // check once whether eviction actually worked
            const auto probe = ftl::MappedFile::open(path);
            residency_after_drop = ftl::resident_fraction(probe.bytes());
          }
        }
        t.push_back(m.fn());
      }
      std::sort(t.begin(), t.end());
      const double med = t[t.size() / 2];
      if (naive_median == 0) naive_median = med;
      std::printf("%-30s  %-5s  %10s  %10.1f  %10.1f  %8.2f  %8.1fx\n", m.name, cold ? "cold" : "warm",
                  human(m.bytes).c_str(), med * 1e3, t.front() * 1e3, m.bytes / med / 1e9, naive_median / med);
    }
  }
  std::printf("\ncold = posix_fadvise(DONTNEED) before each run; page-cache residency right after drop: %.1f%%\n",
              residency_after_drop * 100.0);
  std::printf("(sink %llu)\n", static_cast<unsigned long long>(g_sink % 10));
  return 0;
}

void usage() {
  std::fprintf(stderr,
               "ftl - fast tensor loader\n\n"
               "  ftl gen --out FILE [--tensors 200] [--size-mb 1024] [--seed 42] [--align 64]\n"
               "  ftl info FILE\n"
               "  ftl verify FILE\n"
               "  ftl bench FILE [--runs 3] [--threads 0]\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage(), 2;
  const std::string cmd = argv[1];
  const Args args(argc, argv, 2);
  try {
    if (cmd == "gen") return cmd_gen(args);
    if (cmd == "info") return cmd_info(args);
    if (cmd == "verify") return cmd_verify(args);
    if (cmd == "bench") return cmd_bench(args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  usage();
  return 2;
}

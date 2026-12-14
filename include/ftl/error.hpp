// SPDX-License-Identifier: MIT
// Error handling: ftl reports all failures by throwing ftl::Error.
#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace ftl {

enum class Errc {
  Io,                  // OS-level failure (open, mmap, write, rename, ...)
  BadMagic,            // not an .ftl file
  UnsupportedVersion,  // newer/unknown format version
  Truncated,           // file shorter than the header claims
  Corrupt,             // structurally invalid header or index
  OutOfBounds,         // an offset/length points outside the file
  Overflow,            // arithmetic on untrusted values would overflow
  ChecksumMismatch,    // data does not match its stored checksum
  DTypeMismatch,       // typed access with the wrong element type
  NotFound,            // no tensor with that name
  InvalidArgument,     // bad input to the writer or API
};

[[nodiscard]] std::string_view errc_name(Errc c) noexcept;

class Error : public std::runtime_error {
 public:
  Error(Errc code, const std::string& message);
  [[nodiscard]] Errc code() const noexcept { return code_; }

 private:
  Errc code_;
};

}  // namespace ftl

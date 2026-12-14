// SPDX-License-Identifier: MIT
// Optional CUDA pinned-memory path. Built only with -DFTL_WITH_CUDA=ON.
// Not compiled or tested in CI (no GPU available there).
#include <cuda_runtime_api.h>

#include <string>

#include "ftl/error.hpp"
#include "ftl/mapped_file.hpp"

namespace ftl {

void MappedFile::cuda_register() {
  if (cuda_registered_ || data_ == nullptr) return;
  // The mapping is PROT_READ, so it must be registered read-only (CUDA >= 11.1).
  // Registration page-locks the range and maps it for DMA, which makes
  // cudaMemcpyAsync host->device copies from it truly asynchronous.
  const cudaError_t rc = cudaHostRegister(data_, size_, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
  if (rc != cudaSuccess) {
    throw Error(Errc::Io, std::string("cudaHostRegister failed: ") + cudaGetErrorString(rc));
  }
  cuda_registered_ = true;
}

void MappedFile::cuda_unregister() noexcept {
  if (!cuda_registered_) return;
  cudaHostUnregister(data_);
  cuda_registered_ = false;
}

}  // namespace ftl

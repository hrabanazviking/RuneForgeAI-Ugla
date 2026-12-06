#include "hip/logpartition.hpp"

#include <cmath>
#include <string>
#include <cstdint>
#include <stdexcept>

namespace gufo::models::gemma4::rocm {
namespace {

constexpr unsigned kThreads = 256;

/// One block per row. Pass 1 finds the row max (exact, order-free) and
/// flags non-finite entries; pass 2 accumulates exp(x - max) in double:
/// per-thread strided partials, then a fixed shared-memory tree, so the
/// sum is deterministic. The host reference sums sequentially in double;
/// the two orders differ only in double rounding (measured in
/// kernel_ops_test against the sequential sum at vocab 262144).
__global__ __launch_bounds__(kThreads) void LogPartitionKernel(
    const float* logits, std::uint32_t vocab, double* out,
    std::uint32_t* flags) {
  const unsigned row = blockIdx.x;
  const float* x = logits + std::size_t{row} * vocab;
  __shared__ float smax[kThreads];
  __shared__ double ssum[kThreads];
  __shared__ std::uint32_t sflag[kThreads];
  float mine = -INFINITY;
  std::uint32_t flag = 0;
  for (std::uint32_t i = threadIdx.x; i < vocab; i += kThreads) {
    const float v = x[i];
    if (isnan(v) || v == INFINITY) {
      flag |= kLogPartitionNonFinite;
    } else if (v > mine) {
      mine = v;
    }
  }
  smax[threadIdx.x] = mine;
  sflag[threadIdx.x] = flag;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride != 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + stride]);
      sflag[threadIdx.x] |= sflag[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float max = smax[0];
  const double dmax = static_cast<double>(max);
  double partial = 0.0;
  if (max != -INFINITY) {
    for (std::uint32_t i = threadIdx.x; i < vocab; i += kThreads) {
      const float v = x[i];
      if (isfinite(v)) {
        partial += exp(static_cast<double>(v) - dmax);
      }
    }
  }
  ssum[threadIdx.x] = partial;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride != 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      ssum[threadIdx.x] += ssum[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    std::uint32_t f = sflag[0];
    if (max == -INFINITY && (f & kLogPartitionNonFinite) == 0) {
      f |= kLogPartitionNoFinite;
    }
    flags[row] = f;
    out[row] = max == -INFINITY ? 0.0 : dmax + log(ssum[0]);
  }
}

}  // namespace

void LogitLogPartition(const float* logits, std::uint32_t rows,
                       std::uint32_t vocab, double* out,
                       std::uint32_t* flags, hipStream_t stream) {
  if (rows == 0 || vocab == 0 || vocab % 4 != 0) {
    throw std::invalid_argument("gemma4 log-partition shape unsupported");
  }
  LogPartitionKernel<<<rows, kThreads, 0, stream>>>(logits, vocab, out,
                                                    flags);
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess) {
    throw std::runtime_error(std::string("gemma4 log-partition launch: ") +
                             hipGetErrorString(error));
  }
}

}  // namespace gufo::models::gemma4::rocm

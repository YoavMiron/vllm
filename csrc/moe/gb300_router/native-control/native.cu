// SPDX-License-Identifier: Apache-2.0
// Reuse the production device function verbatim. Only native_only is launched
// by the control. Both launchers are exported by this library.
#include "../accept_moe.cu"

namespace {
template <int Warps>
__global__ __launch_bounds__(Warps * 32) void native_only(
    const BF* __restrict__ logits, float* __restrict__ weights,
    int* __restrict__ ids, const bool* __restrict__ padding, int rows) {
  int row = blockIdx.x * Warps + (threadIdx.x >> 5);
  if (row >= rows) return;
  int lane = threadIdx.x & 31;
  Row r = native(logits + row * 256, lane);
  if (lane < 8) {
    weights[row * 8 + lane] = r.weight;
    ids[row * 8 + lane] = (padding && padding[row]) ? -1 : r.id;
  }
}

template <int W>
void launch(const BF* logits, float* weights, int* ids, const bool* padding,
            int rows, cudaStream_t stream) {
  native_only<W><<<(rows + W - 1) / W, W * 32, 0, stream>>>(logits, weights,
                                                            ids, padding, rows);
}
}  // namespace

extern "C" int native_route(const BF* logits, float* weights, int* ids,
                            const bool* padding, int rows, int warps,
                            cudaStream_t stream) {
  switch (warps) {
    case 1:
      launch<1>(logits, weights, ids, padding, rows, stream);
      break;
    case 2:
      launch<2>(logits, weights, ids, padding, rows, stream);
      break;
    case 4:
      launch<4>(logits, weights, ids, padding, rows, stream);
      break;
    case 8:
      launch<8>(logits, weights, ids, padding, rows, stream);
      break;
    case 16:
      launch<16>(logits, weights, ids, padding, rows, stream);
      break;
    default:
      return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}

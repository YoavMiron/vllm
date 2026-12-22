// SPDX-License-Identifier: Apache-2.0
// Native softmax ordering follows vLLM csrc/moe/topk_softmax_kernels.cu
// (Copyright 2024 The vLLM team, Copyright 1993-2023 NVIDIA Corporation).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
constexpr unsigned FULL = 0xffffffffu;
// Re-evaluate close decisions in FP64. The margin covers rounding in the
// FP32 softmax, 7 weighted votes, and the entropy reduction for 64 slots.
// It is a conservative engineering threshold, not a universal error proof.
constexpr float MARGIN = 1.6e-5f;
using BF = __nv_bfloat16;
struct alignas(16) Vec {
  BF x[8];
};

template <typename T>
__device__ __forceinline__ T warp_sum(T x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(FULL, x, d);
  return x;
}

__device__ __forceinline__ unsigned max8(const unsigned (&v)[8]) {
  return max(max(max(v[0], v[1]), max(v[2], v[3])),
             max(max(v[4], v[5]), max(v[6], v[7])));
}

struct Row {
  float x[8];
  int id;
  float weight;
  float vote;
  float peak;
  bool invalid;
};

// Match the native BF16 vector layout, FP32 summation order and tie rule.
// Lanes 0..7 retain one winner each. Never reconstruct retained weights
// from a second, differently ordered softmax.
__device__ __forceinline__ Row native(const BF* input, int lane) {
  Row r;
  Vec v = reinterpret_cast<const Vec*>(input)[lane];
  float peak = -INFINITY;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    r.x[j] = __bfloat162float(v.x[j]);
    peak = fmaxf(peak, r.x[j]);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(FULL, peak, d));

  r.peak = peak;
  float sum = 0, p[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    p[j] = expf(r.x[j] - peak);
    sum += p[j];
  }
  sum = warp_sum(sum);
  r.invalid = !isfinite(sum);
  float inv = 1.f / sum;
  unsigned keys[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    keys[j] = r.invalid ? 0 : __float_as_uint(p[j] * inv) + 1;
  float selected = 0.f;
  r.id = 0;
  r.weight = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    unsigned local = max8(keys);
    unsigned winner = __reduce_max_sync(FULL, local);

    unsigned matches = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) matches |= (keys[j] == winner) << j;
    int id =
        __reduce_min_sync(FULL, matches ? lane * 8 + __ffs(matches) - 1 : 256);
    float prob = r.invalid ? 0.f : __uint_as_float(winner - 1);
    selected += prob;
    if (lane == k) {
      r.id = r.invalid ? k : id;
      r.weight = prob;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (id == lane * 8 + j) keys[j] = 0;
  }
  r.vote = r.weight;
  r.weight *= 1.f / (selected > 0.f ? selected : 1.f);
  return r;
}

struct Shared {
  union {
    struct {
      float votes[8][256];
      float score[64];
    };
    struct {
      double exact[8][256];
      double residual[64];
    };
  };
  int ids[64];
  int sig[64];
  int allowed[256];
  int count;
};

__device__ __forceinline__ float ent(float x) {
  return x > 0 ? -x * logf(x) : 0.f;
}

__device__ __forceinline__ unsigned ordered(float x, int id) {
  unsigned bits = x == 0.f ? 0u : __float_as_uint(x);
  unsigned key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
  return (key & 0xffff0000u) | (255 - id);
}

__device__ __forceinline__ float unpack(unsigned key) {
  unsigned bits = key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu);
  return __uint_as_float(bits & 0xffff0000u);
}

// A block takes this path only if rounding might change the chosen set.
// Preserve the FP64 support, entropy rule and tie-breaking of the reference.
__device__ __forceinline__ void precise(Shared& s, const Row& r,
                                        const BF* input, const double* alpha,
                                        int length) {
  int t = threadIdx.x, lane = t & 31, pos = t >> 5;
  s.allowed[t] = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) s.exact[j][t] = 0.;
  __syncthreads();
  if (pos < length && pos > 0) {
    // Match the Triton reduction tree. Serial summation can break
    // exact ties between rows whose logits are permutations.
    double p[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = exp(double(r.x[j]) - r.peak);
    double left = (p[0] + p[1]) + (p[2] + p[3]);
    double right = (p[4] + p[5]) + (p[6] + p[7]);
    double denom = warp_sum(left + right);
    if (lane < 8) {
      double x = __bfloat162float(input[pos * 256 + r.id]);
      s.exact[pos][r.id] = alpha[pos] * (exp(x - r.peak) / denom);
    }
  } else if (pos == 0 && lane < 8) {
    s.exact[0][r.id] = 1.;
    s.allowed[r.id] = 1;
  }
  __syncthreads();
  if (t < 64) {
    int id = s.ids[t], first = 8;
    double value = 0.;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      double v = s.exact[j][id];
      if (v > 0.) first = min(first, j);
      value += v;
    }
    s.residual[t] = first != 0 && first == t / 8 ? value : 0.;
  }
  __syncthreads();
  if (pos == 0) {
    double a = s.residual[lane], b = s.residual[lane + 32];
    double mass = warp_sum(a + b);
    int support =
        __popc(__ballot_sync(FULL, a > 0)) + __popc(__ballot_sync(FULL, b > 0));
    double den = mass > 0 ? mass : 1.;
    a /= den;
    b /= den;
    double h = -warp_sum((a > 0 ? a * log(a) : 0.) + (b > 0 ? b * log(b) : 0.));
    if (!lane) s.count = min(support, max(2, int(ceil(exp(h)))));
  }
  int idx = t >> 2, rank = 0;
  double mine = s.residual[idx];
#pragma unroll
  for (int j = 0; j < 64; j += 4) {
    int other = j + (t & 3);
    double v = s.residual[other];
    rank += v > mine || (v == mine && s.ids[other] < s.ids[idx]);
  }
  rank += __shfl_xor_sync(FULL, rank, 1);
  rank += __shfl_xor_sync(FULL, rank, 2);
  __syncthreads();
  if (!(t & 3) && mine > 0. && rank < s.count) s.allowed[s.ids[idx]] = 1;
  __syncthreads();
}

__global__ __launch_bounds__(256) void route(
    const BF* __restrict__ logits, const int* __restrict__ starts,
    const int* __restrict__ lengths, const double* __restrict__ alpha,
    float* __restrict__ weights, int* __restrict__ ids,
    const bool* __restrict__ padding, int rows, int requests) {
  int t = threadIdx.x, lane = t & 31, pos = t >> 5, req = blockIdx.x;
  int length = req < requests ? lengths[req] : 0;
  int start = req < requests ? starts[req] : 0;
  if (length < 2 || length > 8 || start < 0 || start > rows - length)
    length = 0;
  // A CTA owns its request plus uncovered rows of its aligned tile.
  // The common dense decode case skips the ownership scan entirely.
  int plain = req * 8 + pos;
  if ((start != req * 8 || length != 8) && plain < rows) {
    bool covered = false;
    for (int i = lane; i < requests; i += 32) {
      int n = lengths[i];
      int begin = starts[i];
      covered |= n >= 2 && n <= 8 && begin >= 0 && begin <= rows - n &&
                 unsigned(plain - begin) < unsigned(n);
    }
    if (!__any_sync(FULL, covered)) {
      Row p = native(logits + plain * 256, lane);
      if (lane < 8) {
        weights[plain * 8 + lane] = p.weight;
        ids[plain * 8 + lane] = (padding && padding[plain]) ? -1 : p.id;
      }
    }
  }
  if (!length) return;
  __shared__ Shared s;
  int row = start + pos;
  bool active = pos < length;
  bool pad = active && padding && padding[row];
  Row r = native(logits + (active ? row : start) * 256, lane);
  int slot = pos * 8 + lane;
  if (lane < 8) s.ids[slot] = r.id;
  s.allowed[t] = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) s.votes[j][t] = 0.f;
  bool invalid = __syncthreads_or(active && (r.invalid || pad));
  if (!invalid) {
    // Reuse the native full-softmax probabilities before renormalizing.
    bool uncertain = false;
    if (active && pos > 0) {
      if (lane < 8) {
        float vote = float(alpha[pos]) * r.vote;
        uncertain = vote < 1.e-30f && __double_as_longlong(alpha[pos]) != 0;
        s.votes[pos][r.id] = vote;
        // Equal BF16 logits from the same row make identical votes.
        s.sig[slot] =
            (pos << 16) | __bfloat16_as_ushort(logits[row * 256 + r.id]);
      }
    } else if (pos == 0 && lane < 8) {
      s.votes[0][r.id] = 1.f;
      s.allowed[r.id] = 1;
    }
    __syncthreads();
    // A repeated expert contributes exactly once, at its first
    // positive draft slot. Zero votes and root experts have no rank.
    int id = s.ids[t & 63];
    float value = 0.f;
    if (t < 64) {
      int first = 8, positive = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float v = s.votes[j][id];
        positive += v > 0.f;
        if (v > 0.f) first = min(first, j);
        value += v;
      }
      if (first == 0 || first != t / 8) value = 0.f;
      int signature = (positive == 1 && value > 0.f) ? s.sig[t] : 0x100000 + t;
      s.sig[t] = (signature << 8) | id;
      s.score[t] = value;
    }
    __syncthreads();
    if (pos == 2) {
      float a = s.score[lane], b = s.score[lane + 32];
      float mass = warp_sum(a + b);
      int support = __popc(__ballot_sync(FULL, a > 0)) +
                    __popc(__ballot_sync(FULL, b > 0));
      float den = mass > 0 ? mass : 1.f;
      float h = warp_sum(ent(a / den) + ent(b / den));
      float effective = expf(h);
      float nearest = nearbyintf(effective);
      uncertain |= nearest >= 2 && nearest < support &&
                   fabsf(effective - nearest) <= MARGIN * effective;
      if (!lane) s.count = min(support, max(2, int(ceilf(effective))));
    }
    // Four lanes compare one candidate against all 64 scores. A singleton
    // signature encodes the row and BF16 logit, with the expert ID as the
    // low byte for exact ties. Give other slots distinct signatures.
    int idx = t >> 2;
    float mine = s.score[idx];
    int expert_id = s.ids[idx];
    // Pack counts of definitely and possibly larger votes into
    // separate bytes. Only ambiguity at the cutoff requires a retry.
    int rank = 0;
    int tag = s.sig[idx];
    float hi = mine * (1.f + MARGIN), lo = mine * (1.f - MARGIN);
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
      int other_idx = i + (t & 3);
      float other = s.score[other_idx];
      int key = s.sig[other_idx];
      bool exact = (key >> 8) == (tag >> 8);
      rank += (exact ? key < tag : other > hi) +
              ((exact ? key <= tag : other >= lo) << 8);
    }
    rank += __shfl_xor_sync(FULL, rank, 1);
    rank += __shfl_xor_sync(FULL, rank, 2);
    __syncthreads();
    if (!(t & 3) && mine > 0.f && (rank & 255) < s.count) {
      s.allowed[expert_id] = 1;
      uncertain |= (rank >> 8) > s.count;
    }
    if (__syncthreads_or(uncertain))
      precise(s, r, logits + start * 256, alpha, length);
    bool change =
        active && pos > 0 && __any_sync(FULL, lane < 8 && !s.allowed[r.id]);
    float best = -INFINITY, chosen = 0;
    int expert = 0;
    if (change) {
      unsigned keys[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int e = lane * 8 + j;
        keys[j] = s.allowed[e] ? ordered(r.x[j], e) : 0;
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        unsigned winner = __reduce_max_sync(FULL, max8(keys));
        if (!k) best = unpack(winner);
        if (lane == k) {
          chosen = unpack(winner);
          expert = 255 - (winner & 255);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (keys[j] == winner) keys[j] = 0;
      }
    }
    bool failed = __syncthreads_or(change && best == -INFINITY);
    if (change && !failed) {
      // Match Triton's approximate exponential and FP32 division on
      // rewritten rows. The native path above uses precise math instead.
      float num = lane < 8 ? __expf(chosen - best) : 0.f;
      r.weight = __fdividef(num, warp_sum(num));
      r.id = expert;
    }
  }
  if (active && lane < 8) {
    weights[row * 8 + lane] = r.weight;
    ids[row * 8 + lane] = pad ? -1 : r.id;
  }
}
}  // namespace

extern "C" int accept_route(const BF* logits, const int* starts,
                            const int* lengths, const double* alpha,
                            float* weights, int* ids, const bool* padding,
                            int rows, int requests, cudaStream_t stream) {
  route<<<max(requests, (rows + 7) / 8), 256, 0, stream>>>(
      logits, starts, lengths, alpha, weights, ids, padding, rows, requests);
  return int(cudaGetLastError());
}

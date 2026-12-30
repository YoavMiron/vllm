// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// One thread block per position, one eight-block cluster per verification span.
// All communication stays in distributed shared memory, including the mask
// used to reroute each token. Build for SM 10.3 without --use_fast_math.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cub/block/block_scan.cuh>
#include <type_traits>
#include <cub/warp/warp_reduce.cuh>

namespace {
constexpr int E = 512;
constexpr int K = 22;
constexpr int P = 8;
constexpr int Threads = P * 32;
constexpr unsigned Full = 0xffffffffu;

constexpr int Shard = E / P;
static_assert(E == 2 * Threads && Shard == 64);
using Scan = cub::BlockScan<int, Threads>;
using Warp = cub::WarpReduce<double>;

// Smaller bins rank first. Saturation only adds work inside a bin. Neither
// the bin number nor the order of atomic updates breaks a tie. The two
// slopes give higher resolution around typical Nemotron selection cutoffs.
__device__ int bucket_index(float x) {
  return __float2int_rd(fminf(255.f, fmaxf(0.f, x)));
}

template <typename T>
__device__ bool precedes(T x, int i, T y, int j) {
  return (x > y) | ((x == y) & (i < j));
}

struct Tile {
  float raw[E], corrected[E];
  int rank_id[K], candidate[E];
  int bins[Threads], offset[Threads];
  float candidate_score[E];
  Scan::TempStorage scan;

  __device__ void init(const float* x, const float* bias, int t) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int e = t + Threads * j;
      float v = 1.f / (1.f + __expf(-x[e]));
      raw[e] = isnan(v) ? 0.f : v;
      corrected[e] = raw[e] + bias[e];
    }
  }
  __device__ __forceinline__ void select(int t, float center,
                                         const int* allowed, int& id,
                                         float& weight) {
    int bucket[2], within[2];
    bins[t] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int e = t + Threads * j;
      float d = corrected[e] - center;
      float f = fmaxf(219.f - d * 640.f, 66.f - d * 64.f);
      bucket[j] = bucket_index(f);
      within[j] =
          (!allowed || allowed[e]) ? atomicAdd(bins + bucket[j], 1) : -1;
    }
    __syncthreads();
    // Prefix sums give exact starting ranks. Scatter every candidate
    // from each bin intersecting [0,K), including the entire boundary bin.
    int start;
    Scan(scan).ExclusiveSum(bins[t], start);
    offset[t] = start;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int b = offset[bucket[j]];
      if (within[j] >= 0 && b < K) {
        int e = t + Threads * j;
        candidate[b + within[j]] = e;
        candidate_score[b + within[j]] = corrected[e];
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int base = offset[bucket[j]];
      if (within[j] >= 0 && base < K) {
        int e = t + Threads * j, rank = base;
        float v = corrected[e];

#pragma unroll 4
        for (int i = 0; i < bins[bucket[j]]; ++i) {
          int u = candidate[base + i];
          rank += precedes(candidate_score[base + i], u, v, e);
        }
        if (rank < K) rank_id[rank] = e;
      }
    }
    __syncthreads();
    // Match the native FP32 sum in rank order. Correction bias affects
    // selection only, never the weights used for votes or expert outputs.
    if (t < 32) {
      id = t < K ? rank_id[t] : 0;
      weight = raw[id];
      float sum = 0;
#pragma unroll
      for (int k = 0; k < K; ++k) sum += __shfl_sync(Full, weight, k);
      weight *= 1.f / (sum > 0.f ? sum : 1.f);
    }
  }
};

// Positive FP64 bit patterns are ordered like their values. This key
// retains every bit for comparisons within a bucket.
__device__ int demand_bin(long long bits) {
  return min(Threads - 1, max(0, 0x3ff0 - int(bits >> 48)));
}

template <bool Accept>
struct Block {
  using Key = std::conditional_t<Accept, long long, float>;
  int allowed[E];
  float votes[P][Accept ? Shard : E];
  int boundary, above, size;
  int bins[Threads];
  union {
    Scan::TempStorage scan;
    struct {
      Key score[E];
      int id[E];
    } ties;
  } scratch;

  // AcceptMoE only. Each block owns a disjoint range of 64 experts.
  Warp::TempStorage warp;
  double q[Shard], logs[Shard], mass, partial[P];
  long long demand[E];
  int count;
  __device__ double sum_partials() const {
    double result = partial[0];
#pragma unroll
    for (int i = 1; i < P; ++i) result += partial[i];
    return result;
  }
};

// Only the bucket straddling the budget needs a second ranking step.
// The leader already has AcceptMoE's histogram from vote aggregation.
template <bool Accept>
__device__ __forceinline__ void shortlist(
    Block<Accept>& s, int t, typename Block<Accept>::Key (&demand)[2], int want,
    int length, float center) {
  int bin[2];
  if constexpr (!Accept) s.bins[t] = 0;
  if (!t) s.size = 0;
  if constexpr (!Accept) __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if constexpr (Accept) {
      bin[i] = demand_bin(demand[i]);
    } else {
      float d = (demand[i] - center) / length;
      bin[i] = bucket_index(fmaxf(216.f - d * 768.f, 58.f - d * 48.f));
    }
    if constexpr (!Accept) atomicAdd(s.bins + bin[i], 1);
  }
  if constexpr (!Accept) __syncthreads();
  int count = s.bins[t], before;
  Scan(s.scratch.scan).ExclusiveSum(count, before);
  // When support is smaller than the minimum budget, keep all positives.
  if (before < want && (before + count >= want || t == Threads - 1)) {
    s.boundary = t;
    s.above = before;
  }
  __syncthreads();
  auto& ties = s.scratch.ties;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (Accept && demand[i] <= 0) continue;
    int e = 2 * t + i;
    if (bin[i] < s.boundary) s.allowed[e] = 1;
    if (bin[i] == s.boundary) {
      int idx = atomicAdd(&s.size, 1);
      ties.score[idx] = demand[i];
      ties.id[idx] = e;
    }
  }
  __syncthreads();
  for (int j = t; j < s.size; j += Threads) {
    auto mine = ties.score[j];
    int e = ties.id[j], rank = s.above;
    for (int i = 0; i < s.size; ++i)
      rank += precedes(ties.score[i], ties.id[i], mine, e);
    if (rank < want) s.allowed[e] = 1;
  }
}
template <bool Accept>
__global__ void __cluster_dims__(P, 1, 1)
    verify(const float* logits, const float* bias, const int* starts,
           const int* lengths, const double* alpha, const bool* padding,
           float* weights, int* ids, int rows, int requests, int budget,
           int positions) {
  auto cluster = cooperative_groups::this_cluster();
  int t = threadIdx.x, pos = blockIdx.x % P, req = blockIdx.x / P;
  __shared__ Block<Accept> s;
  __shared__ Tile tile;
  auto* hub = cluster.map_shared_rank(&s, 0);
  int start = req < requests ? starts[req] : 0;
  int length = req < requests ? lengths[req] : 0;
  if (length < 2 || length > positions || start < 0 || start > rows - length)
    length = 0;

  // Every uncovered row is owned by its aligned tile. In mixed batches
  // a verification span can cross a tile boundary or start after a prefill.
  int plain = req * P + pos;
  if ((start != req * P || length != P) && plain < rows) {
    bool covered = false;

    for (int i = t; i < requests; i += Threads) {
      int n = lengths[i], begin = starts[i];
      covered |= n >= 2 && n <= positions && begin >= 0 && begin <= rows - n &&
                 unsigned(plain - begin) < unsigned(n);
    }
    if (!__syncthreads_or(covered)) {
      int id = 0;
      float weight = 0;
      tile.init(logits + plain * E, bias, t);
      tile.select(t, bias[0], nullptr, id, weight);
      if (t < K) {
        ids[plain * K + t] = padding && padding[plain] ? -1 : id;
        weights[plain * K + t] = weight;
      }
      __syncthreads();
    }
  }
  if (!length) return;
  int row = start + pos;
  bool active = pos < length;
  int id = 0;
  float weight = 0;
  if (active) tile.init(logits + row * E, bias, t);
  if constexpr (Accept) {
    // Each token scatters its 22 votes to the blocks owning those experts.
    // Publish all zeroes before any remote write.
    s.votes[t / Shard][t % Shard] = s.votes[P / 2 + t / Shard][t % Shard] = 0.f;
    if (!pos) s.bins[t] = 0;
    cluster.sync();
    if (active) {
      tile.select(t, bias[0], nullptr, id, weight);
      if (t < K) {
        auto* owner = cluster.map_shared_rank(&s, id / Shard);
        owner->votes[pos][id % Shard] = pos ? weight : 1.f;
      }
    }
    cluster.sync();
    double demand[2];
    if (t < 32) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int e = t * 2 + j, global = pos * Shard + e;
        double value = 0.;
#pragma unroll
        for (int i = 1; i < P; ++i)
          if (i < length) value += double(s.votes[i][e]) * alpha[i];
        int anchor = s.votes[0][e] != 0.f;
        hub->allowed[global] = anchor;
        demand[j] = anchor ? 0. : value;
        long long key = __double_as_longlong(demand[j]);
        hub->demand[global] = key;
        if (key > 0) atomicAdd(&hub->bins[demand_bin(key)], 1);
      }
      // Preserve the previous CUB BlockReduce order for both sums. Each
      // lane owns two adjacent experts and block zero combines the eight
      // warp sums in order. Changing the tree can change ceil(exp(H)).
      double mass = Warp(s.warp).Sum(demand[0] + demand[1]);
      if (!t) hub->partial[pos] = mass;
    }
    cluster.sync();
    if (!pos && !t) {
      double mass = s.sum_partials();
      s.mass = mass > 0 ? mass : 1.;
    }
    cluster.sync();
    if (t < Shard) {
      double d = __longlong_as_double(hub->demand[pos * Shard + t]);
      if (d > 0.) {
        double q = d / hub->mass;
        s.q[t] = q;
        s.logs[t] = q > 0. ? log(q) : 0.;
      }
    }
    __syncthreads();
    if (t < 32) {
      double h = 0.;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (demand[i] > 0.) h -= s.q[2 * t + i] * s.logs[2 * t + i];
      }
      double entropy = Warp(s.warp).Sum(h);
      if (!t) hub->partial[pos] = entropy;
    }
    cluster.sync();
    if (!pos) {
      if (!t) {
        double entropy = s.sum_partials();
        s.count = max(2, int(ceil(exp(entropy))));
      }
      __syncthreads();
      long long pair[2] = {s.demand[t * 2], s.demand[t * 2 + 1]};
      shortlist<true>(s, t, pair, s.count, length, 0.f);
    }
  } else {
    // MoE-Spec sums corrected FP32 scores in position order.
    cluster.sync();
    hub->votes[pos][t] = active ? tile.corrected[t] : 0.f;
    hub->votes[pos][t + Threads] = active ? tile.corrected[t + Threads] : 0.f;
    cluster.sync();
    if (!pos) {
      float demand[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int e = 2 * t + j;
        float value = 0.f;
#pragma unroll
        for (int i = 0; i < P; ++i) value += s.votes[i][e];
        s.allowed[e] = 0;
        demand[j] = value;
      }
      __syncthreads();
      shortlist<false>(s, t, demand, budget, length, bias[0] * length);
    }
  }
  cluster.sync();
  if (active) {
    bool reroute = true;
    if constexpr (Accept)
      reroute = __syncthreads_or(t < K && !hub->allowed[id]);
    if (reroute) tile.select(t, bias[0], hub->allowed, id, weight);
    if (t < K) {
      ids[row * K + t] = padding && padding[row] ? -1 : id;
      weights[row * K + t] = weight;
    }
  }
  // Keep the leader alive until the last remote mask read completes.
  cluster.sync();
}
}  // namespace

extern "C" int nemotron_route(const float* logits, const float* bias,
                              const int* starts, const int* lengths,
                              const double* alpha, const bool* padding,
                              float* weights, int* ids, int rows, int requests,
                              int budget, int positions, cudaStream_t stream) {
  int blocks = max(requests, (rows + P - 1) / P);
  auto kernel = alpha ? verify<true> : verify<false>;
  kernel<<<blocks * P, Threads, 0, stream>>>(logits, bias, starts, lengths,
                                             alpha, padding, weights, ids, rows,
                                             requests, budget, positions);
  return int(cudaGetLastError());
}

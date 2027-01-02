// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Gemma 4 26B-A4B verification. One CTA per request, one warp per
// position. Compile without fast math to preserve FP64 AcceptMoE voting.
#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

#if defined(__FAST_MATH__) || (defined(__CUDA_FTZ) && __CUDA_FTZ)
  #error "Gemma AcceptMoE requires the default CUDA floating-point settings"
#endif

namespace {
constexpr int E = 128;
constexpr int K = 8;
constexpr unsigned Full = 0xffffffffu;

template <typename T>
__device__ T warp_sum(T x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(Full, x, i);
  return x;
}

// Same ordered FP32 representation as _gemma4_routing_kernel. In particular
// +0 precedes -0. Equal bit patterns are ordered by ascending expert ID.
__device__ unsigned key(float x) {
  unsigned u = __float_as_uint(x);
  return u ^ (u >> 31 ? 0xffffffffu : 0x80000000u);
}
__device__ float value(unsigned u) {
  return __uint_as_float(u ^ (u >> 31 ? 0x80000000u : 0xffffffffu));
}

__device__ float native_exp(float x) {
  float result;
  asm("ex2.approx.ftz.f32 %0, %1;"
      : "=f"(result)
      : "f"(x * 1.4426950408889634f));
  return result;
}

// MoE-Spec uses tl.exp, which retains subnormal probabilities even when
// the native Gemma output routine (tl.math.exp2) flushes them to zero.
__device__ float vote_exp(float x) {
  float result;
  asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(x * 1.4426950408889634f));
  return result;
}

struct Row {
  float x[4];
  int id;
  float selected;

  __device__ void load(const float* logits, int lane) {
#pragma unroll
    for (int i = 0; i < 4; i++) x[i] = logits[4 * lane + i];
  }

  __device__ void select(int lane, const int* allowed) {
    unsigned keys[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
      keys[i] = !allowed || allowed[4 * lane + i] ? key(x[i]) : 0;
    id = 0;
    selected = 0;
#pragma unroll
    for (int k = 0; k < K; k++) {
      unsigned best = __reduce_max_sync(
          Full, max(max(keys[0], keys[1]), max(keys[2], keys[3])));
      int candidate = E;
#pragma unroll
      for (int i = 3; i >= 0; i--)
        if (keys[i] == best) candidate = 4 * lane + i;
      int winner = __reduce_min_sync(Full, candidate);
      if (lane == k) {
        id = winner;
        selected = value(best);
      }
#pragma unroll
      for (int i = 0; i < 4; i++)
        if (winner == 4 * lane + i) keys[i] = 0;
    }
  }

  // Pack an ordered prefix and the ID into one warp reduction. Inspect
  // the ninth entry too. If any prefixes in the first nine coincide, the
  // order or membership could depend on the discarded bits: use the full
  // keys. Always gather the original FP32 value, never the prefix.
  __device__ void fast_select(int lane, const int* allowed) {
    unsigned keys[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int e = 4 * lane + i;
      keys[i] = !allowed || allowed[e] ? (key(x[i]) & ~127u) | (127 - e) : 0;
    }
    unsigned prev = 0, conflict = 0;
    id = 0;
#pragma unroll
    for (int k = 0; k <= K; k++) {
      unsigned best = __reduce_max_sync(
          Full, max(max(keys[0], keys[1]), max(keys[2], keys[3])));
      if (k) conflict |= (best >> 7) == (prev >> 7);
      prev = best;
      if (lane == k) id = 127 - (best & 127);
#pragma unroll
      for (int i = 0; i < 4; i++)
        if (keys[i] == best) keys[i] = 0;
    }
    if (conflict) {
      select(lane, allowed);
      return;
    }
    selected = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float v = __shfl_sync(Full, x[i], id / 4);
      if (id % 4 == i) selected = v;
    }
  }

  template <class Scale>
  __device__ void store(int row, int lane, const Scale* scale,
                        const bool* padding, float* weights, int* ids) {
    // Reproduce Triton's vector-of-four reduction and div.full reciprocal
    // before applying the learned output scale in either voting mode.
    float peak = __shfl_sync(Full, selected, 0);
    // Native Gemma orders by bits but computes the peak with max.f32,
    // which ignores NaNs. Nonfinite spans bypass the shortlist.
    if (isnan(peak)) {
      peak = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
      for (int i = 16; i; i >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(Full, peak, i));
    }
    float w = native_exp(selected - peak);
    float sum = w;
    sum += __shfl_xor_sync(Full, sum, 2);
    sum += __shfl_xor_sync(Full, sum, 1);
    sum += __shfl_xor_sync(Full, sum, 4);
    if (lane < K) {
      float inv;
      asm("div.full.f32 %0, %1, %2;"
          : "=f"(inv)
          : "f"(1.f), "f"(sum > 0.f ? sum : 1.f));
      bool pad = padding && padding[row];
      ids[row * K + lane] = pad ? -1 : id;
      weights[row * K + lane] = pad ? 0.f : w * inv * float(scale[id]);
    }
  }
};

// Enclose the FP64 reference with outward-rounded FP32 intervals. Addition,
// multiplication and division here operate on nonnegative inputs. Each
// directed endpoint also encloses the intervening round-to-nearest FP64
// result, since the endpoints themselves are representable as doubles.
struct Range {
  float lo, hi;
  __device__ Range operator+(Range b) const {
    return {__fadd_rd(lo, b.lo), __fadd_ru(hi, b.hi)};
  }
  __device__ Range operator*(Range b) const {
    return {__fmul_rd(lo, b.lo), __fmul_ru(hi, b.hi)};
  }
  __device__ Range operator/(Range b) const {
    return *this * Range{__frcp_rd(b.hi), __frcp_ru(b.lo)};
  }
};

// Widen nonnegative, finite function values by eight adjacent FP32
// values. CUDA Math API accuracy bounds (default nvcc flags) for exp2f,
// logf, exp and log are at most 2 ULP here. The margin covers both
// precisions and the spacing change across a power of two. Use monotone
// real endpoints, so no monotonicity assumption on libdevice is needed.
// Do not use --use_fast_math or --ftz=true.
__device__ float lower(float x) {
  return __int_as_float(max(0, __float_as_int(x) - 8));
}
__device__ float upper(float x) {
  return __int_as_float(__float_as_int(x) + 8);
}
__device__ Range bounded_exp(Range x) {
  // These adjacent FP32 constants bracket log2(e). Reverse the
  // endpoints for negative inputs before rounding the product outward.
  float lo = __fmul_rd(x.lo, x.lo < 0 ? 0x1.715478p+0f : 0x1.715476p+0f);
  float hi = __fmul_ru(x.hi, x.hi < 0 ? 0x1.715476p+0f : 0x1.715478p+0f);
  return {lower(exp2f(lo)), upper(exp2f(hi))};
}
__device__ Range logit_exp(float x, float peak) {
  return bounded_exp({__fsub_rd(x, peak), __fsub_ru(x, peak)});
}
__device__ Range warp_range(Range x) {
#pragma unroll
  for (int i = 16; i; i >>= 1)
    x = x +
        Range{__shfl_xor_sync(Full, x.lo, i), __shfl_xor_sync(Full, x.hi, i)};
  return x;
}

template <int P>
struct Bounds {
  Range votes[P][E];
  int ranks[E];
  float lower_score[E], upper_score[E];
  Range part[2][4];
  // Match CUB's warp reductions (offsets 1, 2, 4, 8, 16), followed
  // by the four warp sums in order. The remaining warps compute ranks.
  __device__ Range sum(int i) {
    return ((part[i][0] + part[i][1]) + part[i][2]) + part[i][3];
  }
  __device__ void reduce(Range x, int t, int stage) {
#pragma unroll
    for (int i = 1; i < 32; i *= 2)
      x = x + Range{__shfl_down_sync(Full, x.lo, i),
                    __shfl_down_sync(Full, x.hi, i)};
    if (t % 32 == 0) part[stage][t / 32] = x;
  }
  int min_count, max_count, uncertain;
};

template <int P>
__device__ bool certify(Bounds<P>& s, Row& row, int* allowed, int t, int pos,
                        int lane, int n, const double* alpha,
                        const float* scale, bool use_scale) {
  bool bad = false;
  if (!t) s.uncertain = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) s.votes[pos][4 * lane + i] = {0, 0};
  __syncwarp();
  if (pos < n) {
    if (!pos) {
      row.fast_select(lane, nullptr);
      if (lane < K) s.votes[0][row.id] = {1, 1};
    } else {
      float peak = value(
          __reduce_max_sync(Full, max(max(key(row.x[0]), key(row.x[1])),
                                      max(key(row.x[2]), key(row.x[3])))));
      double a = alpha[pos];
      Range weight{__double2float_rd(a), __double2float_ru(a)};
      // Keep the exponential endpoints normal. Out-of-domain rows force
      // a whole-request FP64 evaluation below.
      Range v[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        bad |= __fsub_rd(row.x[i], peak) < -80.f;
        v[i] = logit_exp(row.x[i], peak);
      }
      row.fast_select(lane, nullptr);
      Range sum = warp_range((v[0] + v[2]) + (v[1] + v[3]));
      if (lane < K) {
        s.votes[pos][row.id] = (logit_exp(row.selected, peak) / sum) * weight;
      }
    }
  }
  __syncthreads();
  Range d{0, 0};
  bool anchor = false;
  if (t < E) {
#pragma unroll
    for (int i = 1; i < P; i++) d = d + s.votes[i][t];
    anchor = s.votes[0][t].lo != 0;
    if (anchor) d = {0, 0};
    if (use_scale) {
      float w = scale[t];
      // Bound the intermediate range even for an unexpected checkpoint.
      bad |= !(w >= 0.f && w <= 16.f);
      w = fminf(16.f, fmaxf(0.f, w));
      d = d * Range{w, w};
    }
    s.lower_score[t] = d.lo;
    s.upper_score[t] = d.hi;
    s.reduce(d, t, 0);
  }
  __syncthreads();
  // The next four warps compute each expert's best possible rank while
  // the first four warps compute the entropy interval.
  if (t >= E && t < 2 * E) {
    int id = t - E;
    float mine = s.upper_score[id];
    int best = 0;
    if (mine > 0) {
#pragma unroll 32
      for (int i = 0; i < E; i++) {
        float other = s.lower_score[i];
        best += other > mine;
      }
    }
    s.ranks[id] = best;
  }

  Range h{0, 0};
  if (t < E && d.hi > 0) {
    // Reject ill-conditioned intervals. Clamping only keeps the discarded
    // path finite until the whole block can agree to retry.
    Range mass = s.sum(0);
    bad |= !(mass.lo > 0);
    Range q = d / Range{mass.lo > 0 ? mass.lo : 1.f, mass.hi};
    bad |= !(q.lo > 1.e-32f);
    // Positive normalized demands are at most one. Bound q and
    // -log(q) separately, since -q log(q) is not monotonic.
    float a = fminf(1.f, fmaxf(1.e-32f, q.lo)),
          b = fminf(1.f, fmaxf(1.e-32f, q.hi));
    h = Range{a, b} * Range{lower(fabsf(logf(b))), upper(fabsf(logf(a)))};
  }
  if (t < E) {
    s.reduce(h, t, 1);
    // Only the four entropy warps need these partials.
    asm volatile("barrier.sync 1, %0;" : : "n"(E) : "memory");
  }
  if (!t) {
    Range h = s.sum(1);
    if (!(h.hi < 8.f)) {
      bad = true;
      h = {0, 0};
    }
    Range num = bounded_exp(h);
    s.min_count = max(2, int(ceilf(num.lo)));
    s.max_count = max(2, int(ceilf(num.hi)));
  }
  __syncthreads();
  // Every FP64 winner is in this set. If even the smallest possible
  // budget fits the whole set, all its positive entries must be selected,
  // including when the available support is smaller than the budget.
  // Otherwise ties and close entropy cutoffs go to the FP64 path.
  bool possible = t < E && d.hi > 0 && s.ranks[t] < s.max_count;
  if (t < E) allowed[t] = anchor || possible;
  if (bad || (d.hi > 0 && !(d.lo > 0))) atomicExch(&s.uncertain, 1);
  int count = __syncthreads_count(possible);
  return !s.uncertain && count <= s.min_count;
}

template <int P, bool Accept>
struct Shared {
  using T = std::conditional_t<Accept, double, float>;
  T votes[P][E];
  int allowed[E];
  typename cub::BlockReduce<double, P * 32>::TempStorage temp;
  double mass;
  int count;
  std::conditional_t<Accept, unsigned long long, unsigned> score[E];
};

template <int P, bool Accept, class Scale>
__device__ void shortlist(Shared<P, Accept>& s, int t, int budget,
                          const Scale* scale, bool use_scale) {
  using T = typename Shared<P, Accept>::T;
  // CUB appends zero warp totals beyond the four expert warps, leaving
  // the old 128-thread reduction order intact.
  using Reduce = cub::BlockReduce<double, P * 32>;
  T total = 0;
  bool anchor = false;
  if (t < E) {
#pragma unroll
    for (int i = Accept ? 1 : 0; i < P; i++) total += s.votes[i][t];
    anchor = Accept && s.votes[0][t] != 0;
    if (anchor) total = 0;
    if (Accept && use_scale) total *= double(float(scale[t]));
  }
  if constexpr (Accept) {
    double mass = Reduce(s.temp).Sum(total);
    if (!t) s.mass = mass > 0 ? mass : 1.;
    __syncthreads();
    double q = total / s.mass;
    double entropy = Reduce(s.temp).Sum(q > 0 ? -q * log(q) : 0.);
    if (!t) s.count = max(2, int(ceil(exp(entropy))));
    if (t < E) s.score[t] = __double_as_longlong(total);
  } else {
    if (t < E) s.score[t] = __float_as_uint(total);
  }
  __syncthreads();
  // All demands are nonnegative, so integer comparisons retain every bit.
  if (t >= E) return;
  int rank = 0;
  auto mine = s.score[t];
  if (!Accept || mine) {
#pragma unroll 8
    for (int i = 0; i < E; i++)
      rank += (s.score[i] > mine) | ((s.score[i] == mine) & (i < t));
  }
  s.allowed[t] =
      anchor || ((!Accept || mine) && rank < (Accept ? s.count : budget));
}

template <int P, bool Accept, class Scale>
__global__ void gemma4_verify(const float* logits, const Scale* scale,
                              const int* starts, const int* lengths,
                              const double* alpha, const bool* padding,
                              float* weights, int* ids, int rows, int requests,
                              int budget, int positions, int use_scale) {
  __shared__ Shared<P, Accept> local;
  __shared__ float coeff[Accept ? E : 1];
  if constexpr (Accept) {
    if (threadIdx.x < E) coeff[threadIdx.x] = float(scale[threadIdx.x]);
  }
  int req = blockIdx.x;
  int t = threadIdx.x, lane = t % 32, pos = t / 32;
  int start = req < requests ? starts[req] : 0;
  int n = req < requests ? lengths[req] : 0;
  if (n < 2 || n > positions || start < 0 || start > rows - n) n = 0;

  // Aligned tiles own uncovered rows even when verification spans cross
  // a tile boundary. No ownership scan is needed in a full aligned batch.
  int plain = req * P + pos;
  if ((start != req * P || n != P) && plain < rows) {
    bool covered = false;
    for (int i = lane; i < requests; i += 32) {
      int len = lengths[i], begin = starts[i];
      covered |= len >= 2 && len <= positions && begin >= 0 &&
                 begin <= rows - len && unsigned(plain - begin) < unsigned(len);
    }
    if (!__any_sync(Full, covered)) {
      Row row;
      row.load(logits + plain * E, lane);
      row.select(lane, nullptr);
      row.store(plain, lane, scale, padding, weights, ids);
    }
  }
  if (!n) return;
  Row row;
  bool active = pos < n;
  bool bad = false;
  if (active) {
    row.load(logits + (start + pos) * E, lane);
#pragma unroll
    for (int i = 0; i < 4; i++) bad |= !isfinite(row.x[i]);
  }
  bool invalid = __syncthreads_or(bad);
  if (invalid) {
    if (active) {
      row.select(lane, nullptr);
      row.store(start + pos, lane, scale, padding, weights, ids);
    }
    return;
  }
  if constexpr (Accept) {
    __shared__ Bounds<P> bounds;
    if (certify(bounds, row, local.allowed, t, pos, lane, n, alpha, coeff,
                use_scale)) {
      if (active) {
        if (__any_sync(Full, lane < K && !local.allowed[row.id]))
          row.fast_select(lane, local.allowed);
        row.store(start + pos, lane, coeff, padding, weights, ids);
      }
      return;
    }
  }

  // MoE-Spec always uses this path. Ambiguous AcceptMoE spans use the
  // original FP64 calculation, retaining the natural top eight.
#pragma unroll
  for (int i = 0; i < 4; i++) local.votes[pos][4 * lane + i] = 0;
  __syncwarp();
  if (active) {
    float peak =
        value(__reduce_max_sync(Full, max(max(key(row.x[0]), key(row.x[1])),
                                          max(key(row.x[2]), key(row.x[3])))));
    if constexpr (Accept) {
      if (!pos) {
        if (lane < K) local.votes[0][row.id] = 1.;
      } else {
        // Full-softmax probabilities, limited to the natural top eight.
        double numerator[4];
#pragma unroll
        for (int i = 0; i < 4; i++) numerator[i] = exp(double(row.x[i]) - peak);
        double sum = warp_sum((numerator[0] + numerator[2]) +
                              (numerator[1] + numerator[3]));
        // Reuse the FP64 numerator from the lane that owns each winner.
        double chosen = 0.;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          double v = __shfl_sync(Full, numerator[i], row.id / 4);
          if (i == row.id % 4) chosen = v;
        }
        if (lane < K) local.votes[pos][row.id] = alpha[pos] * (chosen / sum);
      }
    } else {
      float numerator[4];
#pragma unroll
      for (int i = 0; i < 4; i++) numerator[i] = vote_exp(row.x[i] - peak);
      float sum = warp_sum((numerator[0] + numerator[2]) +
                           (numerator[1] + numerator[3]));
#pragma unroll
      for (int i = 0; i < 4; i++)
        local.votes[pos][4 * lane + i] = numerator[i] / sum;
    }
  }
  __syncthreads();
  shortlist(local, t, budget, scale, use_scale);
  __syncthreads();
  if (active) {
    if constexpr (Accept) {
      if (__any_sync(Full, lane < K && !local.allowed[row.id]))
        row.select(lane, local.allowed);
    } else {
      row.select(lane, local.allowed);
    }
    row.store(start + pos, lane, scale, padding, weights, ids);
  }
}

template <class Scale>
int launch(const float* logits, const Scale* scale, const int* starts,
           const int* lengths, const double* alpha, const bool* padding,
           float* weights, int* ids, int rows, int requests, int budget,
           int positions, int use_scale, cudaStream_t stream) {
  int p = positions <= 8 ? 8 : 16;
  int blocks = max(requests, (rows + p - 1) / p);
  auto kernel = p == 8 ? (alpha ? gemma4_verify<8, true, Scale>
                                : gemma4_verify<8, false, Scale>)
                       : (alpha ? gemma4_verify<16, true, Scale>
                                : gemma4_verify<16, false, Scale>);
  kernel<<<blocks, p * 32, 0, stream>>>(logits, scale, starts, lengths, alpha,
                                        padding, weights, ids, rows, requests,
                                        budget, positions, use_scale);
  return int(cudaGetLastError());
}
}  // namespace

#define GEMMA4_ROUTE(name, Scale)                                             \
  extern "C" int name(                                                        \
      const float* logits, const Scale* scale, const int* starts,             \
      const int* lengths, const double* alpha, const bool* padding,           \
      float* weights, int* ids, int rows, int requests, int budget,           \
      int positions, int use_scale, cudaStream_t stream) {                    \
    return launch(logits, scale, starts, lengths, alpha, padding, weights,    \
                  ids, rows, requests, budget, positions, use_scale, stream); \
  }
GEMMA4_ROUTE(gemma4_route_bf16, __nv_bfloat16)
GEMMA4_ROUTE(gemma4_route_fp32, float)

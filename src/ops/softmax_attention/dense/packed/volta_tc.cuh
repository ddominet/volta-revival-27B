#pragma once

// Tensor-core packed (vision) attention for sm_70: non-causal softmax attention over segments
// (one image or one video frame group each), head_dim 72, 16 heads, BF16 in/out.
//
// Volta has FP16 tensor cores only, so Q/K/V are widened from BF16 to FP16 on the way into shared
// memory (exact for every finite BF16 value inside FP16 range; values are clamped to +-65504) and
// the products accumulate in FP32 (wmma m16n16k16). Head dim 72 is zero-padded to 80. One CTA owns
// 64 query rows of one head (4 warps x 16 rows) and walks 32-key tiles of the union of its rows'
// segments; keys outside a row's own segment are masked. Softmax statistics stay in FP32 registers;
// probabilities are rounded to FP16 for the P.V product (as in FP16 flash attention), and the
// running output lives in FP32 shared memory.

#include "ops/softmax_attention/dense/packed/kernel.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kVisionTcThreads = 128;
inline constexpr int kVisionTcRows    = 64; // query rows per CTA
inline constexpr int kVisionTcKeys    = 32; // keys per tile
inline constexpr int kVisionTcD       = 80; // 72 padded to a multiple of 16
inline constexpr int kVisionTcLdKV    = 88; // halves; +8 to spread banks
inline constexpr int kVisionTcLdS     = 40; // floats
inline constexpr int kVisionTcLdP     = 40; // halves
inline constexpr int kVisionTcLdO     = 84; // floats

struct VisionTcSmem {
    __half k[kVisionTcKeys * kVisionTcLdKV];
    __half v[kVisionTcKeys * kVisionTcLdKV];
    union {
        __half q[kVisionTcRows * kVisionTcLdKV]; // staging only, before the key loop
        struct {
            float s[kVisionTcRows * kVisionTcLdS];
            __half p[kVisionTcRows * kVisionTcLdP];
        } sp;
    } u;
    float o[kVisionTcRows * kVisionTcLdO];
    int row_begin[kVisionTcRows];
    int row_end[kVisionTcRows];
    int range[2];
};

__device__ __forceinline__ __half vision_tc_to_half(__nv_bfloat16 x) {
    const float f = fminf(fmaxf(__bfloat162float(x), -65504.0f), 65504.0f);
    return __float2half_rn(f);
}

// Copies rows [row0, row0 + rows) of one head (72 BF16 values each, 16-byte aligned) into FP16
// shared memory, zero-filling d in [72, 80) and rows at or past `limit`.
__device__ __forceinline__ void vision_tc_stage(const __nv_bfloat16* __restrict__ base,
                                                std::int64_t stride_t, int row0, int rows,
                                                int limit, __half* dst) {
    constexpr int Vecs = kVisionTcD / 8; // 10 vectors of 8 per row, the last is padding
    for (int i = static_cast<int>(threadIdx.x); i < rows * Vecs; i += kVisionTcThreads) {
        const int r   = i / Vecs;
        const int vec = i % Vecs;
        const int tok = row0 + r;
        __half h[8];
        if (vec < 9 && tok < limit) {
            const uint4 raw =
                *reinterpret_cast<const uint4*>(base + static_cast<std::int64_t>(tok) * stride_t +
                                                vec * 8);
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) { h[j] = vision_tc_to_half(b[j]); }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { h[j] = __float2half_rn(0.0f); }
        }
        *reinterpret_cast<uint4*>(dst + r * kVisionTcLdKV + vec * 8) =
            *reinterpret_cast<const uint4*>(h);
    }
}

__launch_bounds__(kVisionTcThreads, 2) __global__ void packed_attention_volta_tc_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const std::int32_t* __restrict__ cu_seqlens,
    int segments, int uniform_segment_length, int tokens, __nv_bfloat16* __restrict__ out,
    std::int64_t q_stride_h, std::int64_t q_stride_t, std::int64_t k_stride_h,
    std::int64_t k_stride_t, std::int64_t v_stride_h, std::int64_t v_stride_t) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int D       = kPackedAttentionHeadDim;
    constexpr float Scale = 0.11785113019775792073f * 1.4426950408889634f; // 1/sqrt(72) * log2(e)

    __shared__ VisionTcSmem sm;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int head = static_cast<int>(blockIdx.y);
    const int q0   = static_cast<int>(blockIdx.x) * kVisionTcRows;

    // Per-row segment bounds and the CTA's key range.
    if (tid < kVisionTcRows) {
        const int token = q0 + tid;
        int begin = 0;
        int end   = 0;
        if (token < tokens) {
            if (uniform_segment_length > 0) {
                begin = (token / uniform_segment_length) * uniform_segment_length;
                end   = min(tokens, begin + uniform_segment_length);
            } else {
                for (int segment = 0; segment < segments; ++segment) {
                    const int b = cu_seqlens[segment];
                    const int e = cu_seqlens[segment + 1];
                    if (token >= b && token < e) {
                        begin = b;
                        end   = e;
                        break;
                    }
                }
            }
        }
        sm.row_begin[tid] = begin;
        sm.row_end[tid]   = end;
    }
    for (int i = tid; i < kVisionTcRows * kVisionTcLdO; i += kVisionTcThreads) { sm.o[i] = 0.0f; }
    vision_tc_stage(q + head * q_stride_h, q_stride_t, q0, kVisionTcRows, tokens, sm.u.q);
    __syncthreads();
    if (tid == 0) {
        int lo = tokens;
        int hi = 0;
        for (int r = 0; r < kVisionTcRows; ++r) {
            if (sm.row_end[r] > sm.row_begin[r]) {
                lo = min(lo, sm.row_begin[r]);
                hi = max(hi, sm.row_end[r]);
            }
        }
        sm.range[0] = lo;
        sm.range[1] = hi;
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[kVisionTcD / 16];
#pragma unroll
    for (int s = 0; s < kVisionTcD / 16; ++s) {
        wmma::load_matrix_sync(qf[s], sm.u.q + (warp * 16) * kVisionTcLdKV + s * 16,
                               kVisionTcLdKV);
    }
    __syncthreads(); // q staging is dead from here; s/p reuse its storage

    const int key_lo = sm.range[0];
    const int key_hi = sm.range[1];

    // Softmax bookkeeping: lane pair (2r, 2r+1) owns row r of the warp's 16, 16 columns each.
    const int my_row  = warp * 16 + (lane >> 1);
    const int my_half = lane & 1;
    const int rb      = sm.row_begin[my_row];
    const int re      = sm.row_end[my_row];
    float row_max     = -CUDART_INF_F;
    float row_sum     = 0.0f;

    for (int kt = key_lo; kt < key_hi; kt += kVisionTcKeys) {
        vision_tc_stage(k + head * k_stride_h, k_stride_t, kt, kVisionTcKeys, key_hi, sm.k);
        vision_tc_stage(v + head * v_stride_h, v_stride_t, kt, kVisionTcKeys, key_hi, sm.v);
        __syncthreads();

        // S = Q K^T for this warp's 16 rows x 32 keys.
#pragma unroll
        for (int j = 0; j < kVisionTcKeys / 16; ++j) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
            wmma::fill_fragment(sf, 0.0f);
#pragma unroll
            for (int s = 0; s < kVisionTcD / 16; ++s) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kf;
                wmma::load_matrix_sync(kf, sm.k + (j * 16) * kVisionTcLdKV + s * 16,
                                       kVisionTcLdKV);
                wmma::mma_sync(sf, qf[s], kf, sf);
            }
            wmma::store_matrix_sync(sm.u.sp.s + (warp * 16) * kVisionTcLdS + j * 16, sf,
                                    kVisionTcLdS, wmma::mem_row_major);
        }
        __syncwarp();

        // Online softmax on 16 columns per lane, combined across the lane pair.
        float sc[16];
        float tile_max = -CUDART_INF_F;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int col = my_half * 16 + c;
            const int key = kt + col;
            const float x = sm.u.sp.s[my_row * kVisionTcLdS + col] * Scale;
            sc[c]         = (key >= rb && key < re) ? x : -CUDART_INF_F;
            tile_max      = fmaxf(tile_max, sc[c]);
        }
        tile_max             = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
        const float next_max = fmaxf(row_max, tile_max);
        const float alpha =
            row_max == -CUDART_INF_F ? 0.0f : exp2f(row_max - next_max);
        float tile_sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const float p = next_max == -CUDART_INF_F ? 0.0f : exp2f(sc[c] - next_max);
            const __half ph = __float2half_rn(p);
            tile_sum += __half2float(ph);
            sm.u.sp.p[my_row * kVisionTcLdP + my_half * 16 + c] = ph;
        }
        tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 1);
        row_sum = row_sum * alpha + tile_sum;
        row_max = next_max;
        // Rescale this row's running output (40 of its 80 columns per lane).
        if (alpha != 1.0f) {
#pragma unroll
            for (int c = 0; c < kVisionTcD / 2; ++c) {
                sm.o[my_row * kVisionTcLdO + my_half * (kVisionTcD / 2) + c] *= alpha;
            }
        }
        __syncwarp();

        // O += P V for this warp's rows.
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf[kVisionTcKeys / 16];
#pragma unroll
        for (int s = 0; s < kVisionTcKeys / 16; ++s) {
            wmma::load_matrix_sync(pf[s], sm.u.sp.p + (warp * 16) * kVisionTcLdP + s * 16,
                                   kVisionTcLdP);
        }
#pragma unroll
        for (int n = 0; n < kVisionTcD / 16; ++n) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> of;
            float* o_tile = sm.o + (warp * 16) * kVisionTcLdO + n * 16;
            wmma::load_matrix_sync(of, o_tile, kVisionTcLdO, wmma::mem_row_major);
#pragma unroll
            for (int s = 0; s < kVisionTcKeys / 16; ++s) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
                wmma::load_matrix_sync(vf, sm.v + (s * 16) * kVisionTcLdKV + n * 16,
                                       kVisionTcLdKV);
                wmma::mma_sync(of, pf[s], vf, of);
            }
            wmma::store_matrix_sync(o_tile, of, kVisionTcLdO, wmma::mem_row_major);
        }
        __syncthreads(); // k/v and s/p are rewritten by the next tile
    }

    // Normalise and write: the lane pair writes its row's 72 values.
    const int token = q0 + my_row;
    if (token < tokens) {
        const float inv = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
        __nv_bfloat16* dst = out + (static_cast<std::int64_t>(token) * kPackedAttentionHeads + head) * D;
        for (int d = my_half; d < D; d += 2) {
            dst[d] = __float2bfloat16_rn(sm.o[my_row * kVisionTcLdO + d] * inv);
        }
    }
#endif
}

} // namespace ninfer::ops

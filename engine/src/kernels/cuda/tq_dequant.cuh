// src/kernels/cuda/tq_dequant.cuh - the APR trellis block decode (ggml 144 TQ2_T, 145 TQK6, 146 TQK7), as fp16,
// shared by the dequantizing kernels (iq_kernels.cu) and the fused prompt GEMM (src/prefill/wmma_gemm.cu).
//
// These definitions were moved verbatim out of iq_kernels.cu (2026-10-28) so that the fused kernel decodes with the
// SAME code the dequantizer it replaces runs: its fp16 values are then the dequantizer's own by construction, which
// is what tests/hip/prefill_tq_gemm_parity.cpp asserts.  Nothing here changed in the move.
//
// `tq_block_16` is new: one 128-value block into 16 lanes (8 values each) - the form the fused GEMM's LDS panel
// loader needs.  `dq_tq` (the dequant kernels' pair form) is expressed through it; the two produce the same values.
#pragma once

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include "ggml-common-tq.h"   // block structs, TQ_STATE_MASK, tq_lut_f16

namespace strata::kernels {

// ---------------------------------------------------------------- APR trellis types (ggml 144 TQ2_T, 145 TQK6, 146 TQK7)
// Transcribed from the agention llama.cpp fork's ggml-cuda/tq.cuh (6d3f2b1b8; format in ggml-common-tq.h).  A
// 128-value block is 8 lanes of 4 trellis steps (16 values).
template<int TY> struct TqInfo;
template<> struct TqInfo<144> { using block_t = block_tq2_t; };   // byte-aligned, no K
template<> struct TqInfo<145> { using block_t = block_tqk6; static constexpr int K = 6; };
template<> struct TqInfo<146> { using block_t = block_tqk7; static constexpr int K = 7; };
// Gyro-L: pair trellis (64 steps x K bits, 2 weights per step), the TQ2_T codebook's first pair
template<> struct TqInfo<147> { using block_t = block_tqp5; static constexpr int K = 5; };
template<> struct TqInfo<148> { using block_t = block_tqp6; static constexpr int K = 6; };
template<> struct TqInfo<149> { using block_t = block_tqp7; static constexpr int K = 7; };
__device__ __forceinline__ float tq_h2f(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
// the four unscaled weights of the step with state s: (a.x, a.y, b.x, b.y)
__device__ __forceinline__ void tq_step(uint32_t s, float2& a, float2& b) {
    const uint32_t* lut = (const uint32_t*) tq_lut_f16;
    const uint32_t x = (s & TQ_STATE_MASK) * 0x9e3779b1u;
    const uint32_t pa = lut[x >> 21], pb = lut[(x >> 10) & 2047u];
    a = make_float2(tq_h2f(pa & 0xFFFFu), tq_h2f(pa >> 16));
    b = make_float2(tq_h2f(pb & 0xFFFFu), tq_h2f(pb >> 16));
}
// the states of steps 4l..4l+3 of one block (qs is 2-byte aligned: every trellis block has an even size)
// Compute capability 6.0 (Tesla P100): the block's words are read with ld.global.nc (the weights are read-only; a generic
// pointer made these LD.E), and TQK6's lane window needs only three words (34 bits from a bit offset of 0 or 8), TQK7's
// four.  The same bits either way.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
#define STRATA_TQ_LD16(p) ((uint32_t) __ldg((const unsigned short*) (p)))
#else
#define STRATA_TQ_LD16(p) ((uint32_t) *(p))
#endif
template<int TY>
__device__ __forceinline__ void tq_states4(const uint8_t* qs, int l, uint32_t s[4]) {
    const uint16_t* qs16 = (const uint16_t*) qs;
    if constexpr (TY == 144) {   // s_t = qs[(t + 31) % 32] << 8 | qs[t]
        const uint32_t w01 = STRATA_TQ_LD16(qs16 + 2 * l + 0), w23 = STRATA_TQ_LD16(qs16 + 2 * l + 1);
        const uint32_t prev = qs[(4 * l + 31) & 31];
        const uint32_t b0 = w01 & 0xFF, b1 = w01 >> 8, b2 = w23 & 0xFF, b3 = w23 >> 8;
        s[0] = (prev << 8) | b0;
        s[1] = (b0 << 8) | b1;
        s[2] = (b1 << 8) | b2;
        s[3] = (b2 << 8) | b3;
    } else {
        // step t's state: the 16 stream bits from bit (31 - t)*K, circular over 2K u16 words; steps 4l..4l+3 all
        // lie in the four words from (28 - 4l)*K >> 4
        constexpr int K = TqInfo<TY>::K, nwords = 2 * K;
        const int off3 = (28 - 4 * l) * K, wb = off3 >> 4, r = off3 & 15;
        const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
        const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
        const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
        uint64_t v = (uint64_t) STRATA_TQ_LD16(qs16 + wb) | ((uint64_t) STRATA_TQ_LD16(qs16 + wi1) << 16) |
                     ((uint64_t) STRATA_TQ_LD16(qs16 + wi2) << 32);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
        if constexpr (K == 6) {   // r is 0 or 8 here: bits r .. r + 33 < 48, the fourth word is never read
        } else
#endif
        v |= (uint64_t) STRATA_TQ_LD16(qs16 + wi3) << 48;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = (uint32_t) (v >> (r + (3 - i) * K)) & 0xFFFFu;
    }
}

// ---------------------------------------------------------------- dequant (dequantize.cuh)
template<typename dst_t> __device__ __forceinline__ dst_t cvt(float v);
template<> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template<> __device__ __forceinline__ __half cvt<__half>(float v) { return __float2half(v); }
#if defined(__HIPCC__)
// the WMMA tile's element type (wmma_gemm.cu's WmmaTraits<_Float16>): the same fp16 format as __half above
template<> __device__ __forceinline__ _Float16 cvt<_Float16>(float v) { return (_Float16) v; }
#endif

// One 128-value trellis block, `block_index` of the matrix at `vx`, into y[0..127]: lane `hl` (0..15) writes
// y[8*hl .. 8*hl+7].  The four weights of a step are (a.x, a.y, b.x, b.y) times the block's scale, in the tree's
// order, rounded to fp16 once - the dequantizer's values.
template<int TY, typename dst_t>
__device__ __forceinline__ void tq_block_16(const void* vx, int64_t block_index, dst_t* y, int hl) {
    const auto* b = (const typename TqInfo<TY>::block_t*) vx + block_index;
    const float d = tq_h2f(b->d);
    const int l = hl >> 1, half = hl & 1;
    uint32_t s[4];
    tq_states4<TY>(b->qs, l, s);
    dst_t* yy = y + 8 * hl;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 a, c;
        tq_step(s[2 * half + i], a, c);
        yy[4 * i + 0] = cvt<dst_t>(d * a.x);
        yy[4 * i + 1] = cvt<dst_t>(d * a.y);
        yy[4 * i + 2] = cvt<dst_t>(d * c.x);
        yy[4 * i + 3] = cvt<dst_t>(d * c.y);
    }
}

// The dequant kernels' form: one 256-value call = two 128-blocks; thread tid decodes block tid/16, lane (tid/2)%8,
// steps 2(tid%2)..2(tid%2)+1 (8 values).  Expressed through tq_block_16 (same values: block tid/16, lane tid&15).
template<int TY, typename dst_t>
__device__ void dq_tq(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const int blk = tid >> 4;
    tq_block_16<TY, dst_t>(vx, 2 * ibs + blk, yy + blk * 128, tid & 15);
}

}  // namespace strata::kernels

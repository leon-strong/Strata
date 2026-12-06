// src/prefill/wmma_gemm.h - RDNA3 WMMA FP16 & BF16 GEMM for Strata prefill.
#pragma once

#include <cstdint>

/// Compute Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA instructions.
/// X: T x K row-major (leading dim K), fp16 (uint16_t)
/// W: N x K row-major (leading dim K), fp16 (uint16_t)
/// Y: T x N row-major with leading dimension ldy >= N, fp32 (float)
/// Returns true if executed on WMMA, false if unsupported shape/parameters (fall back to hipblas).
bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream = nullptr);

/// Compute Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA instructions.
/// X: T x K row-major (leading dim K), bf16 (uint16_t)
/// W: N x K row-major (leading dim K), bf16 (uint16_t)
/// Y: T x N row-major with leading dimension ldy >= N, fp32 (float)
/// Returns true if executed on WMMA, false if unsupported shape/parameters (fall back to hipblas).
/// S23 (opt-in STRATA_PF_GEMM=1): Y = beta * Y + X . W^T, FP16 in, FP32 out, beta 0 or 1, K a multiple of 32,
/// T >= 64, N >= 512; the 128 x 256 / 128 x 128 grouped-order WMMA kernel. False (nothing launched) otherwise / off gfx11.
bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream = nullptr);
/// The same with row strides ldx >= K and ldw >= K (multiples of 8): a 4 KB-multiple row stride (K 2048 / 4096 /
/// 6144) camps on the memory channels, K + 64 does not (S23 gemm_probe7/8: K 6144 19 -> 35 TFLOPS).
/// S23 (STRATA_PF_HCDOWN=1): lo[t, n] = sum_k X[t, k] Wd[n, k] (n < nd) and inj[t, n] = sum_k X[t, k] Wi[n, k]
/// (n < ni) in one BF16 WMMA GEMM over X (T x K, token stride ldx >= K, a multiple of 8; Wd / Wi row-major, stride
/// K); lo T x nd and inj T x ni, FP32.  K a multiple of 64, T >= 64.  False (nothing launched) otherwise / off gfx11.
#if defined(STRATA_USE_HIP)
bool strata_pf_hcdown_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream = nullptr);
#else
// wmma_gemm.cu is part of the AMD builds only: another build has no such kernel (prefill.cpp then stops with its error)
inline bool strata_pf_hcdown_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, float*, float*,
                                   int64_t, int64_t, void* = nullptr) { return false; }
#endif
/// S (STRATA_HCD_EXACT=1): Y[t, n] = sum_k X[t, k] W[n, k] for N 320, K 10240 (BF16, FP32 out, X token stride ldx >= K, a
/// multiple of 8), bitwise equal to hipBLASLt solution 1176 / 1177 for that shape (its k order, StaggerU included).
/// False (nothing launched) for any other shape / off gfx11.
bool strata_pf_hcdown_exact_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                 int64_t K, void* stream = nullptr);
bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream = nullptr);
/// True when the products above can run on the current device (the gfx11 matrix cores).  Host code that pads an
/// activation's row stride for them (STRATA_PF_PAD, prefill.cpp) must ask this first: on another card no kernel takes
/// a padded X, and Gemm::native would have to copy the rows unpadded.
#if defined(STRATA_USE_HIP)
bool strata_pf_padded_gemm_available();
#else
inline bool strata_pf_padded_gemm_available() { return false; }
#endif

bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream = nullptr);

/// The same product for a *group* of experts in ONE launch.  Expert `i` of the group has its activation rows at
/// `X_base + off[i]*K` (ne[i] rows of K elements, row-major), its weight at `W_base + i*N*K` (N rows of K - the
/// group's weight slots are contiguous in that order) and its fp32 output at `Y_base + off[i]*ldy` (ne[i] rows of
/// ldy).  `off` and `ne` are HOST arrays of `count` entries, copied into the launch's argument block: they are the
/// same for every block, so they live in the constant kernarg segment.
///
/// This is `strata_wmma_gemm_f16`'s 64x64x16 four-wave tile with the expert chosen by blockIdx.z, so every
/// element's accumulation order is that kernel's, unchanged - see gemm_wmma_grouped_4w.  What the group buys is
/// occupancy: one expert's gate/up product is ceil(N/64) tiles of 128 threads (20 at n=1280), a fifth of this
/// card's CUs, while the group's tiles fill it.
///
/// Returns true if the launch happened, false if the shape, the count or the device is unsupported (the caller
/// keeps its per-expert path - nothing is computed here on a false return).
bool strata_wmma_grouped_f16(const uint16_t* X_base, const uint16_t* W_base, float* Y_base,
                             const int32_t* off, const int32_t* ne, int count,
                             int64_t N, int64_t K, int64_t ldy, float beta = 0.0f,
                             void* stream = nullptr);

/// The fused trellis expert GEMM (STRATA_PF_TQ_GEMM=1, opt-in): the products of strata_wmma_grouped_f16, with each
/// expert's weights decoded from its packed blob (ggml 144 / 145 / 146) into the tile's LDS panel instead of read
/// back as fp16 - an expert's fp16 weights never reach memory (for Gyro-M, 2 x 9.83 MB of traffic an expert).
/// `blob[i]` is expert i's packed expert blob, the bytes the dequantizer reads; `gate_off` / `up_off` / `down_off`
/// are the role offsets inside it.  X and Y are the group's rows and fp32 output as in the grouped product.
///
/// gu: n_ff gate rows and n_ff up rows, interleaved (row 2r = gate r, 2r + 1 = up r) - the ring's layout.
/// down: n_embd rows of the down matrix.  False (nothing launched) for an unsupported type, shape or device.
bool strata_wmma_grouped_tq_gu(const uint8_t* const* blob, int type, int64_t gate_off, int64_t up_off,
                               const uint16_t* X_base, float* Y_base, const int32_t* off, const int32_t* ne,
                               int count, int64_t n_ff, int64_t n_embd, int64_t ldy, float beta = 0.0f,
                               void* stream = nullptr);
bool strata_wmma_grouped_tq_down(const uint8_t* const* blob, int type, int64_t down_off,
                                 const uint16_t* X_base, float* Y_base, const int32_t* off, const int32_t* ne,
                                 int count, int64_t n_ff, int64_t n_embd, int64_t ldy, float beta = 0.0f,
                                 void* stream = nullptr);
/// May the fused entry points run for this layout?  A gfx11 device and whole panels for the role: the trellis types
/// need 128-value panels on both K widths; the IQ types need a 256-value superblock (IQ2_S / IQ3_XXS / IQ4_XS) or a
/// 128-value panel (IQ4_NL / Q2_0) on the product's K (`down` picks n_ff, else n_embd).  The caller must ask BEFORE
/// it stops dequantizing: on false its per-expert dequantize-then-GEMM path is the only one.
bool strata_wmma_tq_supported(int type, int64_t n_ff, int64_t n_embd, bool down = false);

/// The Q4_K / Q5_K / Q6_K fused roles are for the UD-Q4_K_XL pack, whose layer 0 gate/up is Q4_K or Q5_K.
/// The IQ3_XXS pack also has a Q4_K down role on layers 24-31; that generic tile is not used there, so the
/// flag keeps the IQ3 plan and its resident fast path unchanged.
void strata_wmma_set_q4_fused(bool on);

/// The widest group `strata_wmma_grouped_f16` accepts: the size of the per-group kernarg table.  A wider batch
/// must be split by the caller.  (Gemm::kMaxGroupExperts is the engine-side spelling of the same bound.)
constexpr int STRATA_WMMA_GROUP_MAX = 32;

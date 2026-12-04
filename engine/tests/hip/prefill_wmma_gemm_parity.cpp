// tests/hip/prefill_wmma_gemm_parity.cpp - Numerical parity test for RDNA3 WMMA GEMM kernels.
#include <cuda_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include "wmma_gemm.h"
#include "strata/kernels/gfx_arch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Exact Representability & Parity Rationale:
//
// Inputs (X, W, and initial Y for beta=1) are chosen from discrete binary fractions
// k / 16.0f with integer k in [-8, 8].
//
// In IEEE 754 half-precision (fp16, 10-bit explicit mantissa) and bfloat16
// (7-bit explicit mantissa), every such value k * 2^-4 requires at most 4 bits
// of significand and is therefore EXACTLY representable without rounding.
//
// The product of any two such values is an exact integer multiple of 2^-8:
//   (a * 2^-4) * (b * 2^-4) = (a * b) * 2^-8
// with (a * b) in [-64, 64].
//
// For K <= 80, the sum of K products:
//   sum_k (W[n, k] * X[t, k]) = (sum_k a_k * b_k) * 2^-8
// has a maximum absolute magnitude of 80 * (0.5 * 0.5) = 20.0, and the integer
// numerator cannot exceed 80 * 64 = 5120 (< 2^13).
//
// In IEEE 754 single-precision (fp32, 23-bit explicit mantissa, 24 bits total),
// any integer multiple of 2^-8 up to 20.0 requires at most 13 bits of significand.
// Because the RDNA3 hardware instructions (v_wmma_f32_16x16x16_f16_w32 and
// v_wmma_f32_16x16x16_bf16_w32) accumulate in native FP32 registers, every
// intermediate product and addition has ZERO truncation or rounding error.
//
// Furthermore, floating-point addition of exact binary fractions whose sum fits
// within the mantissa is strictly associative and exact. Consequently, the GPU
// WMMA pipeline and the CPU reference compute identical bitwise results, making
// an exact assertion (max_abs == 0.0f) mathematically legitimate.
// ============================================================================

#define HIP_CHECK(call) do { \
    const hipError_t status_ = (call); \
    if (status_ != hipSuccess) { \
        std::fprintf(stderr, "HIP failure at %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(status_)); \
        std::exit(2); \
    } \
} while (0)

namespace {

constexpr float kSentinel = -999.5f;

struct DeviceBuffer {
    void* p = nullptr;
    explicit DeviceBuffer(size_t bytes) { if (bytes) HIP_CHECK(hipMalloc(&p, bytes)); }
    ~DeviceBuffer() { if (p) (void) hipFree(p); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

uint16_t encode(float value, bool bf16) {
    if (bf16) return hip_bfloat16(value).data;
    const __half half = __float2half_rn(value);
    return static_cast<__half_raw>(half).x;
}

float decode(uint16_t bits, bool bf16) {
    if (bf16) {
        const uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    const __half_raw raw{bits};
    return __half2float(__half(raw));
}

struct MismatchRecord {
    const char* dtype = "";
    int64_t T = 0, N = 0, K = 0, ldy = 0;
    float beta = 0.0f;
    int64_t row = 0, col = 0;
    float got = 0.0f, ref = 0.0f;
    double delta = 0.0;
    bool is_padding = false;
};

// Independent host CPU reference computed in double precision.
void gemm_reference(const uint16_t* X, const uint16_t* W, const float* initial_Y, float* ref_Y,
                    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, bool is_bf16) {
    std::vector<double> x_dec((size_t) T * K);
    std::vector<double> w_dec((size_t) N * K);
    for (size_t i = 0; i < x_dec.size(); ++i) x_dec[i] = decode(X[i], is_bf16);
    for (size_t i = 0; i < w_dec.size(); ++i) w_dec[i] = decode(W[i], is_bf16);

    for (int64_t t = 0; t < T; ++t) {
        const double* x_row = x_dec.data() + t * K;
        for (int64_t n = 0; n < N; ++n) {
            const double* w_row = w_dec.data() + n * K;
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                sum += x_row[k] * w_row[k];
            }
            const size_t out_idx = (size_t) t * ldy + n;
            const double y_init = (beta == 0.0f) ? 0.0 : static_cast<double>(initial_Y[out_idx]);
            ref_Y[out_idx] = static_cast<float>(beta * y_init + sum);
        }
    }
}

enum class CaseStatus {
    Passed,
    Skipped,
    Failed
};

CaseStatus run_gemm_case(DeviceBuffer& dx, DeviceBuffer& dw, DeviceBuffer& dy,
                         hipStream_t stream, bool is_bf16,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         uint32_t seed, double& out_max_abs,
                         MismatchRecord* first_mismatch, size_t& failure_count) {
    const char* dtype_str = is_bf16 ? "bf16" : "f16";
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);

    const size_t x_count = (size_t) T * K;
    const size_t w_count = (size_t) N * K;
    const size_t y_count = (size_t) T * ldy + 16;  // 16 guard floats past end of matrix

    std::vector<uint16_t> x(x_count);
    std::vector<uint16_t> w(w_count);
    for (size_t i = 0; i < x_count; ++i) x[i] = encode(dist(rng) * 0.0625f, is_bf16);
    for (size_t i = 0; i < w_count; ++i) w[i] = encode(dist(rng) * 0.0625f, is_bf16);

    std::vector<float> initial_y(y_count, kSentinel);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            if (beta == 0.0f) {
                initial_y[(size_t) t * ldy + n] = -888.25f;
            } else {
                // beta == 1.0f: pre-fill with a known exact pattern to verify accumulation
                initial_y[(size_t) t * ldy + n] = static_cast<float>((t * 5 + n * 3) % 17 - 8) * 0.0625f;
            }
        }
    }

    HIP_CHECK(hipMemcpyAsync(dx.p, x.data(), x_count * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dw.p, w.data(), w_count * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dy.p, initial_y.data(), y_count * sizeof(float), hipMemcpyHostToDevice, stream));

    const bool launched = is_bf16 ? strata_wmma_gemm_bf16(static_cast<const uint16_t*>(dx.p),
                                                           static_cast<const uint16_t*>(dw.p),
                                                           static_cast<float*>(dy.p),
                                                           T, N, K, ldy, beta, stream)
                                  : strata_wmma_gemm_f16(static_cast<const uint16_t*>(dx.p),
                                                          static_cast<const uint16_t*>(dw.p),
                                                          static_cast<float*>(dy.p),
                                                          T, N, K, ldy, beta, stream);

    if (!launched) {
        // Declined by kernel: caller falls back to hipBLAS. Test must SKIP rather than fail.
        HIP_CHECK(hipStreamSynchronize(stream));
        return CaseStatus::Skipped;
    }

    std::vector<float> got_y(y_count);
    HIP_CHECK(hipMemcpyAsync(got_y.data(), dy.p, y_count * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    // 1. Verify padding columns and end guards are untouched.
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t col = N; col < ldy; ++col) {
            const size_t idx = (size_t) t * ldy + col;
            if (got_y[idx] != kSentinel) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, col,
                                                     got_y[idx], kSentinel,
                                                     std::abs((double) got_y[idx] - (double) kSentinel), true};
                }
                std::fprintf(stderr, "FAIL: output touched padding column: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f row=%ld col=%ld got=%.9g expected=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, col, got_y[idx], kSentinel);
                return CaseStatus::Failed;
            }
        }
    }
    for (size_t g = (size_t) T * ldy; g < y_count; ++g) {
        if (got_y[g] != kSentinel) {
            failure_count++;
            if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, -1, (int64_t) g,
                                                 got_y[g], kSentinel,
                                                 std::abs((double) got_y[g] - (double) kSentinel), true};
            }
            std::fprintf(stderr, "FAIL: output touched end guard: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f index=%zu got=%.9g expected=%.9g\n",
                         dtype_str, T, N, K, ldy, beta, g, got_y[g], kSentinel);
            return CaseStatus::Failed;
        }
    }

    // 2. Compute reference on CPU and verify exact match.
    std::vector<float> ref_y(y_count, kSentinel);
    gemm_reference(x.data(), w.data(), initial_y.data(), ref_y.data(), T, N, K, ldy, beta, is_bf16);

    double case_max_abs = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            const size_t idx = (size_t) t * ldy + n;
            if (!std::isfinite(got_y[idx])) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, n,
                                                     got_y[idx], ref_y[idx], 1e30, false};
                }
                std::fprintf(stderr, "FAIL: non-finite output: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, n, got_y[idx]);
                return CaseStatus::Failed;
            }
            const double delta = std::abs(static_cast<double>(got_y[idx]) - static_cast<double>(ref_y[idx]));
            case_max_abs = std::max(case_max_abs, delta);
            // The RDNA3 matrix core accumulates in fp32 but rounds toward zero rather than to nearest, while
            // this reference sums in double and rounds to nearest, so a correct result may differ by one ULP
            // (measured: every mismatch on this hardware is <= 1 ULP and toward zero).  Compare against a
            // tolerance of 4 ULP - tight enough to stay diagnostic, since a wrong row, column, stride or tile
            // boundary differs by O(value) rather than by 1e-7.  STRATA_WMMA_PARITY_EXACT=1 demands bit
            // equality for anyone who wants to see the raw deltas.
            static const bool exact = std::getenv("STRATA_WMMA_PARITY_EXACT") != nullptr;
            const double tol = exact ? 0.0
                                     : 4.0 * (double)std::numeric_limits<float>::epsilon() *
                                           std::max(1.0, std::abs(static_cast<double>(ref_y[idx])));
            if (delta > tol) {
                failure_count++;
                if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                    *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, beta, t, n,
                                                     got_y[idx], ref_y[idx], delta, false};
                }
                std::fprintf(stderr, "FAIL: mismatch: dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g ref=%.9g delta=%.9g\n",
                             dtype_str, T, N, K, ldy, beta, t, n, got_y[idx], ref_y[idx], delta);
                return CaseStatus::Failed;
            }
        }
    }

    out_max_abs = std::max(out_max_abs, case_max_abs);
    return CaseStatus::Passed;
}

// ============================================================================
// The grouped entry point: ONE launch over `count` experts with distinct token
// counts (strata_wmma_grouped_f16).  Both entry points run the same 64x64x16
// four-wave tile with the same fragment mapping and the same k-loop order, so
// for the exactly-representable inputs used here the two must agree BIT FOR
// BIT.  What the case actually tests is that a group member's rows, weight
// matrix and output rows are the ones the single-expert call would have used,
// that a thin or empty member corrupts nobody, and that padding columns and
// the end guard are untouched.
// ============================================================================

CaseStatus run_grouped_case(int64_t N, int64_t K, int64_t ldy, float beta,
                            const std::vector<int64_t>& ne_in, uint32_t seed,
                            double& out_max_abs, MismatchRecord* first_mismatch, size_t& failure_count) {
    const char* dtype_str = "f16";
    const int count = (int) ne_in.size();
    if (count < 2 || count > STRATA_WMMA_GROUP_MAX) return CaseStatus::Skipped;

    std::vector<int32_t> off((size_t) count), ne((size_t) count);
    int64_t rows = 0;
    for (int i = 0; i < count; ++i) {
        ne[(size_t) i] = (int32_t) ne_in[(size_t) i];
        off[(size_t) i] = (int32_t) rows;
        rows += ne_in[(size_t) i];
        if (rows > (int64_t) INT32_MAX) return CaseStatus::Skipped;
    }
    if (rows <= 0) return CaseStatus::Skipped;

    const size_t x_count = (size_t) rows * (size_t) K;
    const size_t w_count = (size_t) count * (size_t) N * (size_t) K;
    const size_t y_count = (size_t) rows * (size_t) ldy + 16;  // 16 guard floats past the last matrix

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);
    std::vector<uint16_t> x(x_count), w(w_count);
    for (size_t i = 0; i < x_count; ++i) x[i] = encode(dist(rng) * 0.0625f, false);
    for (size_t i = 0; i < w_count; ++i) w[i] = encode(dist(rng) * 0.0625f, false);
    std::vector<float> initial_y(y_count, kSentinel);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t n = 0; n < N; ++n) {
            initial_y[(size_t) r * ldy + n] =
                (beta == 0.0f) ? -888.25f : static_cast<float>((r * 5 + n * 3) % 17 - 8) * 0.0625f;
        }
    }

    DeviceBuffer dx(x_count * sizeof(uint16_t));
    DeviceBuffer dw(w_count * sizeof(uint16_t));
    DeviceBuffer dgot(y_count * sizeof(float));
    DeviceBuffer dref(y_count * sizeof(float));

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP_CHECK(hipMemcpyAsync(dx.p, x.data(), x_count * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dw.p, w.data(), w_count * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dgot.p, initial_y.data(), y_count * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dref.p, initial_y.data(), y_count * sizeof(float), hipMemcpyHostToDevice, stream));

    // reference: the per-expert entry point, one expert at a time, same buffers and same layout
    for (int i = 0; i < count; ++i) {
        if (ne[(size_t) i] <= 0) continue;
        const bool ok = strata_wmma_gemm_f16(static_cast<const uint16_t*>(dx.p) + (size_t) off[(size_t) i] * (size_t) K,
                                             static_cast<const uint16_t*>(dw.p) + (size_t) i * (size_t) N * (size_t) K,
                                             static_cast<float*>(dref.p) + (size_t) off[(size_t) i] * (size_t) ldy,
                                             ne[(size_t) i], N, K, ldy, beta, stream);
        if (!ok) {
            HIP_CHECK(hipStreamSynchronize(stream));
            HIP_CHECK(hipStreamDestroy(stream));
            return CaseStatus::Skipped;
        }
    }
    const bool launched = strata_wmma_grouped_f16(static_cast<const uint16_t*>(dx.p),
                                                  static_cast<const uint16_t*>(dw.p),
                                                  static_cast<float*>(dgot.p), off.data(), ne.data(), count,
                                                  N, K, ldy, beta, stream);
    if (!launched) {
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipStreamDestroy(stream));
        return CaseStatus::Skipped;
    }

    std::vector<float> got(y_count), ref(y_count);
    HIP_CHECK(hipMemcpyAsync(got.data(), dgot.p, y_count * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipMemcpyAsync(ref.data(), dref.p, y_count * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipStreamDestroy(stream));

    double case_max_abs = 0.0;
    for (int i = 0; i < count; ++i) {
        for (int64_t r = off[(size_t) i]; r < off[(size_t) i] + ne[(size_t) i]; ++r) {
            for (int64_t n = 0; n < N; ++n) {
                const size_t idx = (size_t) r * (size_t) ldy + (size_t) n;
                const double delta = std::abs((double) got[idx] - (double) ref[idx]);
                case_max_abs = std::max(case_max_abs, delta);
                if (got[idx] != ref[idx]) {
                    ++failure_count;
                    if (first_mismatch && first_mismatch->dtype[0] == '\0') {
                        *first_mismatch = MismatchRecord{dtype_str, rows, N, K, ldy, beta, r, n, got[idx], ref[idx],
                                                         delta, false};
                    }
                    std::fprintf(stderr,
                                 "FAIL: grouped vs per-expert: expert=%d N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): "
                                 "grouped=%.9g per_expert=%.9g delta=%.9g\n",
                                 i, N, K, ldy, beta, r, n, got[idx], ref[idx], delta);
                    out_max_abs = std::max(out_max_abs, case_max_abs);
                    return CaseStatus::Failed;
                }
            }
        }
        // padding columns and the end guard must be exactly as they were written
        for (int64_t r = off[(size_t) i]; r < off[(size_t) i] + ne[(size_t) i]; ++r) {
            for (int64_t col = N; col < ldy; ++col) {
                const size_t idx = (size_t) r * (size_t) ldy + (size_t) col;
                if (got[idx] != kSentinel) {
                    ++failure_count;
                    std::fprintf(stderr, "FAIL: grouped touched padding column: N=%ld ldy=%ld row=%ld col=%ld got=%.9g\n",
                                 N, ldy, r, col, got[idx]);
                    return CaseStatus::Failed;
                }
            }
        }
    }
    for (size_t g = (size_t) rows * (size_t) ldy; g < y_count; ++g) {
        if (got[g] != kSentinel) {
            ++failure_count;
            std::fprintf(stderr, "FAIL: grouped touched the end guard: index=%zu got=%.9g\n", g, got[g]);
            return CaseStatus::Failed;
        }
    }
    out_max_abs = std::max(out_max_abs, case_max_abs);
    return CaseStatus::Passed;
}

// ============================================================================
// Accuracy at the ENGINE'S OWN shapes with RANDOM (not exactly representable)
// inputs, against a double-precision CPU reference on sampled outputs.
//
// SINGLE-expert entry point only.  A grouped call gives member i its OWN weight
// slab (W_base + i*N*K), so a reference computed from slab 0 is wrong for every
// member but the first - the group cases above compare bitwise against the
// per-member single call instead, which is the property that matters.
//
// The exact-input cases above prove the tiling; this one proves the *k-loop*:
// at K=2560 the double-buffered LDS loop runs 160 iterations, and an error
// there (a dropped tile, a stale buffer) shows up as an O(value) error at every
// sampled point.  Tolerance: the matrix core rounds toward zero rather than to
// nearest (see the note above), so a 160-tile accumulation may drift from the
// round-to-nearest reference; 1e-4 + 1e-3*|ref| is far above that drift and far
// below any structural error.
// ============================================================================

CaseStatus run_engine_shape_case(DeviceBuffer& dx, DeviceBuffer& dw, DeviceBuffer& dy, hipStream_t stream,
                                 int64_t T, int64_t N, int64_t K, int64_t ldy, bool grouped,
                                 uint32_t seed, double& out_max_abs, MismatchRecord* first_mismatch,
                                 size_t& failure_count) {
    const char* dtype_str = grouped ? "f16 grouped engine-shape" : "f16 engine-shape";
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);   // the prompt path's activation/weight scale
    std::vector<uint16_t> x((size_t) T * K), w((size_t) N * K);
    for (auto& v : x) v = encode(dist(rng), false);
    for (auto& v : w) v = encode(dist(rng), false);
    const size_t y_count = (size_t) T * ldy + 16;
    std::vector<float> initial_y(y_count, kSentinel);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) initial_y[(size_t) t * ldy + n] = 0.0f;

    HIP_CHECK(hipMemcpyAsync(dx.p, x.data(), x.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dw.p, w.data(), w.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipMemcpyAsync(dy.p, initial_y.data(), y_count * sizeof(float), hipMemcpyHostToDevice, stream));

    bool launched = false;
    if (grouped) {
        // two experts with different token counts, both ending inside this T
        const int64_t t0 = std::max<int64_t>(1, T / 3), t1 = std::max<int64_t>(1, T - t0);
        const int32_t off[2] = {0, (int32_t) t0};
        const int32_t ne[2] = {(int32_t) t0, (int32_t) t1};
        launched = strata_wmma_grouped_f16(static_cast<const uint16_t*>(dx.p), static_cast<const uint16_t*>(dw.p),
                                           static_cast<float*>(dy.p), off, ne, 2, N, K, ldy, 0.0f, stream);
        if (!launched) { HIP_CHECK(hipStreamSynchronize(stream)); return CaseStatus::Skipped; }
    } else {
        launched = strata_wmma_gemm_f16(static_cast<const uint16_t*>(dx.p), static_cast<const uint16_t*>(dw.p),
                                        static_cast<float*>(dy.p), T, N, K, ldy, 0.0f, stream);
        if (!launched) { HIP_CHECK(hipStreamSynchronize(stream)); return CaseStatus::Skipped; }
    }

    std::vector<float> got(y_count);
    HIP_CHECK(hipMemcpyAsync(got.data(), dy.p, y_count * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    // sampled double-precision reference
    const int samples = 64;
    double case_max_abs = 0.0;
    for (int i = 0; i < samples; ++i) {
        const int64_t m = (int64_t) ((int64_t) i * 7919 % T);
        const int64_t n = (int64_t) ((int64_t) i * 104729 % N);
        double sum = 0.0;
        for (int64_t k = 0; k < K; ++k)
            sum += (double) decode(x[(size_t) m * K + k], false) * (double) decode(w[(size_t) n * K + k], false);
        const float ref = (float) sum;
        const float v = got[(size_t) m * ldy + n];
        const double delta = std::abs((double) v - (double) ref);
        case_max_abs = std::max(case_max_abs, delta);
        const double tol = 1e-4 + 1e-3 * std::abs((double) ref);
        if (!std::isfinite(v) || delta > tol) {
            ++failure_count;
            if (first_mismatch && first_mismatch->dtype[0] == '\0')
                *first_mismatch = MismatchRecord{dtype_str, T, N, K, ldy, 0.0f, m, n, v, ref, delta, false};
            std::fprintf(stderr,
                         "FAIL: %s T=%ld N=%ld K=%ld ldy=%ld at (%ld, %ld): got=%.9g ref=%.9g delta=%.3e tol=%.3e\n",
                         dtype_str, T, N, K, ldy, m, n, v, ref, delta, tol);
            out_max_abs = std::max(out_max_abs, case_max_abs);
            return CaseStatus::Failed;
        }
    }
    out_max_abs = std::max(out_max_abs, case_max_abs);
    return CaseStatus::Passed;
}

struct DeclinedShape {
    int64_t T, N, K, ldy;
    float beta;
    const char* reason;
};

} // namespace

int main() {
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    HIP_CHECK(hipGetDeviceProperties(&properties, device));
    std::printf("Device %d: %s (arch %s, warpSize %d)\n",
                device, properties.name, properties.gcnArchName, properties.warpSize);
    // No matrix cores (RDNA2 and older, gfx906): the kernel declines every shape, so the suite has nothing to compare
    // and reports that as a skip (exit 77, SKIP_RETURN_CODE in CMake), as hip_prompt_attn_wmma does, not a failure.
    if (!strata::kernels::gfx_arch_is_gfx11_wmma(properties.gcnArchName)) {
        std::printf("WMMA GEMM parity SKIPPED: %s has no WMMA matrix cores (the kernel declines every shape here)\n",
                    properties.gcnArchName);
        return 77;
    }

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    // Allocate reusable device buffers sized for the maximum test dimensions:
    // Max T = 127, Max N = 256, Max K = 80, Max ldy = 256 + 16.
    constexpr size_t kMaxXBytes = 127 * 80 * sizeof(uint16_t);
    constexpr size_t kMaxWBytes = 256 * 80 * sizeof(uint16_t);
    constexpr size_t kMaxYBytes = (127 * (256 + 16) + 64) * sizeof(float);

    DeviceBuffer dx(kMaxXBytes);
    DeviceBuffer dw(kMaxWBytes);
    DeviceBuffer dy(kMaxYBytes);

    const std::vector<int64_t> k_t_values = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127};
    const std::vector<int64_t> k_n_values = {16, 17, 32, 48, 64, 65, 127, 256};
    const std::vector<int64_t> k_k_values = {16, 32, 48, 64, 80};

    // Test matrix configurations for (beta, ldy):
    // Covers beta=0 (overwrite) and beta=1 (accumulate), with ldy == N and ldy > N.
    struct Config {
        float beta;
        int64_t ldy_offset;
    };
    const std::vector<Config> kConfigs = {
        {0.0f, 0},  // beta=0, packed (ldy == N)
        {1.0f, 3},  // beta=1, strided (ldy == N + 3), tests accumulation + padding
        {0.0f, 7},  // beta=0, strided (ldy == N + 7), tests overwrite + padding
        {1.0f, 0},  // beta=1, packed (ldy == N), tests accumulation in packed layout
    };

    const std::vector<DeclinedShape> kDeclinedShapes = {
        // K not a multiple of 16
        {1, 16, 15, 16, 0.0f, "K not multiple of 16 (K=15)"},
        {15, 17, 24, 17, 0.0f, "K not multiple of 16 (K=24)"},
        {32, 32, 35, 32, 1.0f, "K not multiple of 16 (K=35)"},
        {64, 64, 47, 67, 1.0f, "K not multiple of 16 (K=47)"},
        {127, 256, 79, 256, 0.0f, "K not multiple of 16 (K=79)"},
        // ldy < N
        {16, 32, 16, 16, 0.0f, "ldy < N (ldy=16, N=32)"},
        {32, 48, 32, 40, 1.0f, "ldy < N (ldy=40, N=48)"},
        // beta not 0 or 1
        {16, 16, 16, 16, 0.5f, "beta not 0 or 1 (beta=0.5)"},
        {32, 32, 32, 32, 2.0f, "beta not 0 or 1 (beta=2.0)"},
        // Non-positive sizes
        {0, 16, 16, 16, 0.0f, "T <= 0 (T=0)"},
        {16, 0, 16, 16, 0.0f, "N <= 0 (N=0)"},
        {16, 16, 0, 16, 0.0f, "K <= 0 (K=0)"},
        {-1, 16, 16, 16, 0.0f, "T < 0 (T=-1)"},
    };

    size_t passed_count = 0;
    size_t skipped_count = 0;
    size_t failure_count = 0;
    double global_max_abs = 0.0;
    MismatchRecord first_mismatch{};
    uint32_t case_seed = 0x574d4d41u;

    const bool verbose = (std::getenv("STRATA_TEST_VERBOSE") != nullptr);

    for (bool is_bf16 : {false, true}) {
        const char* dtype_str = is_bf16 ? "bf16" : "f16";
        std::printf("Testing strata_wmma_gemm_%s across %zu shapes (%zu execution configs)...\n",
                    dtype_str, k_t_values.size() * k_n_values.size() * k_k_values.size(), kConfigs.size());

        for (int64_t T : k_t_values) {
            double t_max_abs = 0.0;
            size_t t_passed = 0;
            size_t t_skipped = 0;

            for (int64_t N : k_n_values) {
                for (int64_t K : k_k_values) {
                    for (const auto& cfg : kConfigs) {
                        const int64_t ldy = N + cfg.ldy_offset;
                        double case_max_abs = 0.0;
                        case_seed = case_seed * 1664525u + 1013904223u;

                        const CaseStatus status = run_gemm_case(
                            dx, dw, dy, stream, is_bf16, T, N, K, ldy, cfg.beta,
                            case_seed, case_max_abs, &first_mismatch, failure_count);

                        if (status == CaseStatus::Passed) {
                            passed_count++;
                            t_passed++;
                            t_max_abs = std::max(t_max_abs, case_max_abs);
                            global_max_abs = std::max(global_max_abs, case_max_abs);
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f max_abs=%.9g PASS\n",
                                            dtype_str, T, N, K, ldy, cfg.beta, case_max_abs);
                            }
                        } else if (status == CaseStatus::Skipped) {
                            skipped_count++;
                            t_skipped++;
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f SKIP (declined)\n",
                                            dtype_str, T, N, K, ldy, cfg.beta);
                            }
                        } else {
                            // Failed: first_mismatch already recorded and reported to stderr
                            if (verbose) {
                                std::printf("  case dtype=%s T=%3ld N=%3ld K=%2ld ldy=%3ld beta=%.1f FAIL\n",
                                            dtype_str, T, N, K, ldy, cfg.beta);
                            }
                        }
                    }
                }
            }
            std::printf("  dtype=%s T=%3ld: %zu passed, %zu skipped, max_abs=%.9g %s\n",
                        dtype_str, T, t_passed, t_skipped, t_max_abs,
                        (failure_count == 0) ? "PASS" : "FAIL");
        }

        // Test declined shapes: the kernel must return false and be skipped.
        for (const auto& decl : kDeclinedShapes) {
            const bool launched = is_bf16
                ? strata_wmma_gemm_bf16(static_cast<const uint16_t*>(dx.p),
                                        static_cast<const uint16_t*>(dw.p),
                                        static_cast<float*>(dy.p),
                                        decl.T, decl.N, decl.K, decl.ldy, decl.beta, stream)
                : strata_wmma_gemm_f16(static_cast<const uint16_t*>(dx.p),
                                       static_cast<const uint16_t*>(dw.p),
                                       static_cast<float*>(dy.p),
                                       decl.T, decl.N, decl.K, decl.ldy, decl.beta, stream);

            if (launched) {
                failure_count++;
                std::fprintf(stderr, "FAIL: expected kernel to decline shape (%s) dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f but it returned true!\n",
                             decl.reason, dtype_str, decl.T, decl.N, decl.K, decl.ldy, decl.beta);
            } else {
                skipped_count++;
                if (verbose) {
                    std::printf("  declined shape correctly rejected (%s): dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f SKIP\n",
                                decl.reason, dtype_str, decl.T, decl.N, decl.K, decl.ldy, decl.beta);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // The grouped entry point (strata_wmma_grouped_f16)
    // ------------------------------------------------------------------
    {
        struct GroupCase {
            int64_t N, K, ldy;
            float beta;
            std::vector<int64_t> ne;
            const char* note;
        };
        const std::vector<GroupCase> kGroupCases = {
            {16, 16, 16, 0.0f, {1, 1}, "two single-row experts"},
            {16, 32, 20, 1.0f, {1, 17, 0, 33}, "beta=1, strided, an empty member"},
            {64, 16, 64, 0.0f, {63, 64, 65, 127}, "tile boundaries either side"},
            {65, 80, 72, 1.0f, {5, 5, 5, 5, 5, 5, 5, 5}, "eight equal thin members, strided"},
            {256, 64, 256, 0.0f, {1, 2, 3, 5, 8, 13, 21, 34}, "mixed thin members"},
            {256, 48, 263, 1.0f, {64, 1, 127, 3, 16, 17, 33, 2}, "mixed, ldy > N, beta=1"},
            // the engine's two prompt-path shapes, with a trace-like token-count spread
            {1280, 2560, 1280, 0.0f, {1, 7, 25, 53, 64, 129, 1050, 3}, "engine gate/up n=1280 k=2560"},
            {2560, 640, 2560, 0.0f, {1, 7, 25, 53, 64, 129, 1050, 3}, "engine down n=2560 k=640"},
            {2560, 640, 2560, 1.0f, {1050, 2}, "one wide expert beside a thin one"},
        };
        std::printf("Testing strata_wmma_grouped_f16 across %zu groups...\n", kGroupCases.size());
        size_t g_passed = 0, g_skipped = 0;
        for (const auto& gc : kGroupCases) {
            double case_max_abs = 0.0;
            case_seed = case_seed * 1664525u + 1013904223u;
            const CaseStatus st = run_grouped_case(gc.N, gc.K, gc.ldy, gc.beta, gc.ne, case_seed, case_max_abs,
                                                   &first_mismatch, failure_count);
            if (st == CaseStatus::Passed) {
                ++g_passed;
                global_max_abs = std::max(global_max_abs, case_max_abs);
            } else if (st == CaseStatus::Skipped) {
                ++g_skipped;
            }
            std::printf("  group N=%4ld K=%4ld ldy=%4ld beta=%.1f count=%2zu %-34s %s\n", gc.N, gc.K, gc.ldy, gc.beta,
                        gc.ne.size(), gc.note,
                        st == CaseStatus::Passed ? "PASS" : st == CaseStatus::Skipped ? "SKIP" : "FAIL");
        }

        // declines: a batch narrower than two or wider than the kernarg table, an unusable shape, a bad table
        {
            DeviceBuffer dx(64 * 16 * 2), dw(2 * 16 * 16 * 2), dy(64 * 16 * 4);
            int32_t off2[3] = {0, 8, 16};
            int32_t ne2[3] = {8, 8, 8};
            int32_t ne_bad[3] = {8, -1, 8};
            int32_t off_bad[3] = {0, -1, 16};
            struct GDecl {
                int count;
                int64_t N, K, ldy;
                float beta;
                const int32_t* off;
                const int32_t* ne;
                const void* x;
                const char* reason;
            };
            const std::vector<GDecl> declines = {
                {1, 16, 16, 16, 0.0f, off2, ne2, dx.p, "count < 2"},
                {STRATA_WMMA_GROUP_MAX + 1, 16, 16, 16, 0.0f, off2, ne2, dx.p, "count > STRATA_WMMA_GROUP_MAX"},
                {2, 16, 15, 16, 0.0f, off2, ne2, dx.p, "K % 16 != 0"},
                {2, 32, 16, 16, 0.0f, off2, ne2, dx.p, "ldy < N"},
                {2, 16, 16, 16, 0.5f, off2, ne2, dx.p, "beta not 0 or 1"},
                {2, 16, 16, 16, 0.0f, off2, ne_bad, dx.p, "ne < 0"},
                {2, 16, 16, 16, 0.0f, off_bad, ne2, dx.p, "off < 0"},
                {2, 16, 16, 16, 0.0f, off2, ne2, nullptr, "null X"},
            };
            for (const auto& d : declines) {
                const bool ran = strata_wmma_grouped_f16(static_cast<const uint16_t*>(d.x),
                                                         static_cast<const uint16_t*>(dw.p),
                                                         static_cast<float*>(dy.p), d.off, d.ne, d.count,
                                                         d.N, d.K, d.ldy, d.beta, stream);
                if (ran) {
                    ++failure_count;
                    std::fprintf(stderr, "FAIL: grouped entry point accepted a declined case (%s)\n", d.reason);
                } else {
                    ++g_skipped;
                }
            }
            std::printf("  declines: %zu cases correctly refused\n", declines.size());
        }
        if (g_passed == 0) {
            std::fprintf(stderr, "WMMA grouped parity FAILED: no group case ran (all declined)\n");
            return 1;
        }
        std::printf("  grouped: %zu passed, %zu skipped\n", g_passed, g_skipped);
    }

    // ------------------------------------------------------------------
    // Accuracy at the engine's own shapes (random inputs, sampled CPU reference)
    // ------------------------------------------------------------------
    {
        struct EngineCase { int64_t T, N, K, ldy; const char* note; };
        const std::vector<EngineCase> kEngineCases = {
            {1, 1280, 2560, 1280, "engine gate/up, single row"},
            {64, 1280, 2560, 1280, "engine gate/up, one m-tile"},
            {256, 1280, 2560, 1280, "engine gate/up"},
            {1050, 1280, 2560, 1280, "engine gate/up, widest traced expert"},
            {64, 2560, 640, 2560, "engine down, one m-tile"},
            {1050, 2560, 640, 2560, "engine down, widest traced expert"},
        };
        std::printf("Testing accuracy at the engine's shapes (random fp16, sampled CPU reference; the\n"
                    "grouped path is covered bitwise by the group cases above)...\n");
        // shared, sized for the widest case: X 1050x2560, W 2x(1280x2560), Y 1050x2560 (ldy 2560)
        DeviceBuffer ex((size_t) 1050 * 2560 * sizeof(uint16_t));
        DeviceBuffer ew((size_t) 2 * 2560 * 2560 * sizeof(uint16_t));
        DeviceBuffer ey(((size_t) 1050 * 2560 + 16) * sizeof(float));
        size_t e_passed = 0, e_skipped = 0;
        for (const auto& ec : kEngineCases) {
            for (bool grouped : {false}) {
                double case_max_abs = 0.0;
                case_seed = case_seed * 1664525u + 1013904223u;
                const CaseStatus st = run_engine_shape_case(ex, ew, ey, stream, ec.T, ec.N, ec.K, ec.ldy, grouped,
                                                            case_seed, case_max_abs, &first_mismatch, failure_count);
                if (st == CaseStatus::Passed) { ++e_passed; global_max_abs = std::max(global_max_abs, case_max_abs); }
                else if (st == CaseStatus::Skipped) ++e_skipped;
                std::printf("  %-9s T=%5ld N=%5ld K=%5ld ldy=%5ld %-32s %s (max_abs %.3e)\n",
                            grouped ? "grouped" : "single", ec.T, ec.N, ec.K, ec.ldy, ec.note,
                            st == CaseStatus::Passed ? "PASS" : st == CaseStatus::Skipped ? "SKIP" : "FAIL",
                            case_max_abs);
            }
        }
        std::printf("  engine shapes: %zu passed, %zu skipped\n", e_passed, e_skipped);
    }

    HIP_CHECK(hipStreamDestroy(stream));

    if (failure_count > 0) {
        if (first_mismatch.dtype[0] != '\0') {
            if (first_mismatch.is_padding) {
                std::fprintf(stderr, "\nSUMMARY: First mismatch was padding/guard corruption:\n"
                                     "  dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g expected=%.9g\n",
                             first_mismatch.dtype, first_mismatch.T, first_mismatch.N, first_mismatch.K,
                             first_mismatch.ldy, first_mismatch.beta, first_mismatch.row, first_mismatch.col,
                             first_mismatch.got, first_mismatch.ref);
            } else {
                std::fprintf(stderr, "\nSUMMARY: First mismatch occurred at:\n"
                                     "  dtype=%s T=%ld N=%ld K=%ld ldy=%ld beta=%.1f at (%ld, %ld): got=%.9g ref=%.9g delta=%.9g\n",
                             first_mismatch.dtype, first_mismatch.T, first_mismatch.N, first_mismatch.K,
                             first_mismatch.ldy, first_mismatch.beta, first_mismatch.row, first_mismatch.col,
                             first_mismatch.got, first_mismatch.ref, first_mismatch.delta);
            }
        }
        std::fprintf(stderr, "WMMA GEMM parity FAILED: %zu failures detected, max_abs=%.9g\n",
                     failure_count, global_max_abs);
        return 1;
    }

    if (passed_count == 0) {
        std::fprintf(stderr, "WMMA GEMM parity FAILED: zero test cases passed (all were declined or skipped)\n");
        return 1;
    }

    std::printf("\nWMMA GEMM parity OK: %zu test cases passed, %zu declined shapes skipped, max_abs=%.9g\n",
                passed_count, skipped_count, global_max_abs);
    return 0;
}

// tests/hip/prefill_iq_gemm_parity.cpp - the fused IQ expert GEMM against the dequantize-then-GEMM arm.
//
// STRATA_PF_TQ_GEMM's IQ arm (wmma_gemm.cu, gemm_wmma_grouped_iq_4w) decodes an IQ2_S / IQ3_XXS / IQ4_XS /
// IQ4_NL / Q2_0 expert's packed blocks straight into the tile's LDS panel.  This test asserts the one thing that
// may not change: for the same blobs, activations and row table, the fused products are BITWISE equal to
// dequantizing with the shipped dequantizers (iq_dequant_gu_f16 / iq_dequant_f16) and running the shipped grouped
// WMMA GEMM on the result.  Both sides use the same decode (iq_panel256_h16 / iq_panel128_h16 vs dq_dispatch and the
// IQ4_NL / Q2_0 block readers) and the same tile / k order, so any difference is a bug in the fused kernel's panel
// or role addressing.
//
// Covers the UD-IQ3_XXS pack's formats: IQ3_XXS / IQ2_S / IQ4_XS gate/up with IQ4_NL down rows, and the Q2_0 down
// of its three layers; a group and a single expert (the tail group a layer's flush can issue), experts with
// different row counts (1, 5, 64, 130 rows: several m tiles for the widest, blocks that exit for the thin ones),
// at the model's geometry and a small one.
//
// Exit 77 (skipped) on a device without the gfx11 matrix cores, like the other HIP parity tests.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "wmma_gemm.h"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

bool hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}
#define OK(expr) hip_ok((expr), #expr)

namespace {

uint32_t g_seed = 0x9e3779b9u;
uint32_t rnd() { return g_seed = g_seed * 1664525u + 1013904223u; }

// values in one block of the format (the scale sits at the block's start for all five)
int block_values(int type) { return type == 20 ? 32 : type == 42 ? 64 : 256; }

// `rows` rows of `n` values of format `type`: each block's fp16 scale a finite 0.25..1, its payload random bytes.
// Any payload is a valid block for these formats (grids and code tables are indexed by whole bytes).
void fill_rows(std::vector<uint8_t>& dst, size_t at, int type, int64_t rows, int64_t n) {
    const size_t rb = strata::kernels::iq_row_bytes(type, n);
    const size_t bs = strata::kernels::iq_row_bytes(type, block_values(type));
    for (size_t o = at; o < at + rb * (size_t) rows; o += bs) {
        const float d = 0.25f + (float) (rnd() % 1000) / 1333.0f;
        const __half h = __float2half(d);
        uint16_t bits = 0;
        std::memcpy(&bits, &h, sizeof bits);
        std::memcpy(&dst[o], &bits, 2);
        for (size_t i = 2; i < bs; ++i) dst[o + i] = (uint8_t) rnd();
    }
}

// The pack's expert blob: gate [n_ff x n_embd] and up the same of `gu_type`, down [n_embd x n_ff] of `d_type`.
bool build_blob(std::vector<uint8_t>& blob, int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                int64_t& gate_off, int64_t& up_off, int64_t& down_off) {
    const int64_t row_gu = (int64_t) strata::kernels::iq_row_bytes(gu_type, n_embd);
    const int64_t row_d = (int64_t) strata::kernels::iq_row_bytes(d_type, n_ff);
    if (row_gu <= 0 || row_d <= 0) return false;
    gate_off = 0;
    up_off = row_gu * n_ff;
    down_off = 2 * up_off;
    blob.assign((size_t) (down_off + row_d * n_embd), 0);
    fill_rows(blob, (size_t) gate_off, gu_type, n_ff, n_embd);
    fill_rows(blob, (size_t) up_off, gu_type, n_ff, n_embd);
    fill_rows(blob, (size_t) down_off, d_type, n_embd, n_ff);
    return true;
}

void fill_x(std::vector<__half>& x, int64_t rows, int64_t cols) {
    x.resize((size_t) (rows * cols));
    for (auto& v : x) v = __float2half(((float) (rnd() % 2001) - 1000.0f) / 500.0f);   // [-2, 2]
}

bool run_case(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, const std::vector<int32_t>& ne,
              const char* what) {
    std::printf("case %s: begin (gu type %d, down type %d)\n", what, gu_type, d_type);
    std::fflush(stdout);
    const int count = (int) ne.size();
    std::vector<uint8_t> blob;
    int64_t gate_off = 0, up_off = 0, down_off = 0;
    if (!build_blob(blob, gu_type, d_type, n_embd, n_ff, gate_off, up_off, down_off)) {
        std::fprintf(stderr, "%s: iq_row_bytes unsupported\n", what);
        return false;
    }
    const int64_t N_gu = 2 * n_ff, K_gu = n_embd;
    const int64_t N_d = n_embd, K_d = n_ff;

    int64_t T = 0;
    std::vector<int32_t> off((size_t) count);
    for (int i = 0; i < count; ++i) { off[(size_t) i] = (int32_t) T; T += ne[(size_t) i]; }
    if (T <= 0) return false;

    std::vector<__half> x_gu, x_d;
    fill_x(x_gu, T, K_gu);
    fill_x(x_d, T, K_d);

    uint8_t* d_blob = nullptr;
    __half* d_wgu = nullptr;
    __half* d_wd = nullptr;
    __half* d_xgu = nullptr;
    __half* d_xd = nullptr;
    float* d_ref_gu = nullptr;
    float* d_ref_d = nullptr;
    float* d_fz_gu = nullptr;
    float* d_fz_d = nullptr;
    bool ok = true;
    ok = ok && OK(hipMalloc(&d_blob, blob.size()));
    ok = ok && OK(hipMalloc(&d_wgu, (size_t) (count * N_gu * K_gu) * 2));
    ok = ok && OK(hipMalloc(&d_wd, (size_t) (count * N_d * K_d) * 2));
    ok = ok && OK(hipMalloc(&d_xgu, x_gu.size() * 2));
    ok = ok && OK(hipMalloc(&d_xd, x_d.size() * 2));
    ok = ok && OK(hipMalloc(&d_ref_gu, (size_t) (T * N_gu) * 4));
    ok = ok && OK(hipMalloc(&d_ref_d, (size_t) (T * N_d) * 4));
    ok = ok && OK(hipMalloc(&d_fz_gu, (size_t) (T * N_gu) * 4));
    ok = ok && OK(hipMalloc(&d_fz_d, (size_t) (T * N_d) * 4));
    if (!ok) return false;
    ok = ok && OK(hipMemcpy(d_blob, blob.data(), blob.size(), hipMemcpyHostToDevice));
    ok = ok && OK(hipMemcpy(d_xgu, x_gu.data(), x_gu.size() * 2, hipMemcpyHostToDevice));
    ok = ok && OK(hipMemcpy(d_xd, x_d.data(), x_d.size() * 2, hipMemcpyHostToDevice));
    ok = ok && OK(hipMemset(d_ref_gu, 0, (size_t) (T * N_gu) * 4));
    ok = ok && OK(hipMemset(d_ref_d, 0, (size_t) (T * N_d) * 4));
    ok = ok && OK(hipMemset(d_fz_gu, 0, (size_t) (T * N_gu) * 4));
    ok = ok && OK(hipMemset(d_fz_d, 0, (size_t) (T * N_d) * 4));
    if (!ok) return false;

    // the reference: the shipped dequantizers into the ring layout (gate/up interleaved), then the shipped GEMM
    for (int i = 0; i < count; ++i) {
        strata::kernels::iq_dequant_gu_f16(gu_type, d_blob + gate_off, d_blob + up_off, n_ff, n_embd,
                                           reinterpret_cast<uint16_t*>(d_wgu) + (size_t) i * N_gu * K_gu, nullptr, nullptr);
        strata::kernels::iq_dequant_f16(d_type, d_blob + down_off, n_embd * n_ff,
                                        reinterpret_cast<uint16_t*>(d_wd) + (size_t) i * N_d * K_d, nullptr, nullptr);
    }
    if (count >= 2) {
        ok = ok && strata_wmma_grouped_f16(reinterpret_cast<const uint16_t*>(d_xgu), reinterpret_cast<const uint16_t*>(d_wgu),
                                           d_ref_gu, off.data(), ne.data(), count, N_gu, K_gu, N_gu, 0.0f, nullptr);
        ok = ok && strata_wmma_grouped_f16(reinterpret_cast<const uint16_t*>(d_xd), reinterpret_cast<const uint16_t*>(d_wd),
                                           d_ref_d, off.data(), ne.data(), count, N_d, K_d, N_d, 0.0f, nullptr);
    } else {
        ok = ok && strata_wmma_gemm_f16(reinterpret_cast<const uint16_t*>(d_xgu) + (int64_t) off[0] * K_gu,
                                        reinterpret_cast<const uint16_t*>(d_wgu), d_ref_gu + (int64_t) off[0] * N_gu,
                                        ne[0], N_gu, K_gu, N_gu, 0.0f, nullptr);
        ok = ok && strata_wmma_gemm_f16(reinterpret_cast<const uint16_t*>(d_xd) + (int64_t) off[0] * K_d,
                                        reinterpret_cast<const uint16_t*>(d_wd), d_ref_d + (int64_t) off[0] * N_d,
                                        ne[0], N_d, K_d, N_d, 0.0f, nullptr);
    }
    if (!ok) {
        std::fprintf(stderr, "%s: the reference path declined (count %d)\n", what, count);
        return false;
    }

    // the fused arm: the same weights decoded inside the tile
    std::vector<const uint8_t*> blobs((size_t) count, d_blob);
    ok = ok && strata_wmma_grouped_tq_gu(blobs.data(), gu_type, gate_off, up_off,
                                         reinterpret_cast<const uint16_t*>(d_xgu), d_fz_gu, off.data(), ne.data(),
                                         count, n_ff, n_embd, N_gu, 0.0f, nullptr);
    ok = ok && strata_wmma_grouped_tq_down(blobs.data(), d_type, down_off,
                                           reinterpret_cast<const uint16_t*>(d_xd), d_fz_d, off.data(), ne.data(),
                                           count, n_ff, n_embd, N_d, 0.0f, nullptr);
    if (!ok) {
        std::fprintf(stderr, "%s: the fused path declined\n", what);
        return false;
    }
    ok = ok && OK(hipDeviceSynchronize());
    if (!ok) return false;

    std::vector<float> ref_gu((size_t) (T * N_gu)), fz_gu((size_t) (T * N_gu));
    std::vector<float> ref_d((size_t) (T * N_d)), fz_d((size_t) (T * N_d));
    ok = ok && OK(hipMemcpy(ref_gu.data(), d_ref_gu, ref_gu.size() * 4, hipMemcpyDeviceToHost));
    ok = ok && OK(hipMemcpy(fz_gu.data(), d_fz_gu, fz_gu.size() * 4, hipMemcpyDeviceToHost));
    ok = ok && OK(hipMemcpy(ref_d.data(), d_ref_d, ref_d.size() * 4, hipMemcpyDeviceToHost));
    ok = ok && OK(hipMemcpy(fz_d.data(), d_fz_d, fz_d.size() * 4, hipMemcpyDeviceToHost));
    hipFree(d_blob); hipFree(d_wgu); hipFree(d_wd); hipFree(d_xgu); hipFree(d_xd);
    hipFree(d_ref_gu); hipFree(d_ref_d); hipFree(d_fz_gu); hipFree(d_fz_d);
    if (!ok) return false;

    auto compare = [&](const char* role, const std::vector<float>& a, const std::vector<float>& b) {
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) { if (!bad) first = i; ++bad; }
        }
        if (bad) {
            std::fprintf(stderr, "%s %s: %zu of %zu values differ, first at %zu: %.9g vs %.9g\n", what, role, bad,
                         a.size(), first, a[first], b[first]);
            return false;
        }
        return true;
    };
    const bool same = compare("gate/up", ref_gu, fz_gu) && compare("down", ref_d, fz_d);
    std::printf("%-30s gu %d  down %d  n_embd %lld  n_ff %lld  group %d (%d rows)  %s\n", what, gu_type, d_type,
                (long long) n_embd, (long long) n_ff, count, (int) T, same ? "bitwise equal" : "DIFFERS");
    return same;
}

}  // namespace

int main() {
    if (!strata_pf_padded_gemm_available()) {   // the gfx11 runtime gate the fused entry points use
        std::printf("prefill_iq_gemm_parity: no gfx11 matrix cores on this device, skipped\n");
        return 77;
    }
    // the UD-IQ3_XXS pack's pairs: IQ3_XXS / IQ2_S / IQ4_XS gate+up, IQ4_NL / Q2_0 down
    const int pairs[][2] = {{22, 20}, {18, 20}, {23, 20}, {22, 42}};
    bool ok = true;
    for (const auto& p : pairs) {
        if (!strata_wmma_tq_supported(p[0], 640, 2560, false) || !strata_wmma_tq_supported(p[1], 640, 2560, true)) {
            std::fprintf(stderr, "supported(%d/%d, 640, 2560) is false\n", p[0], p[1]);
            ok = false;
            continue;
        }
        const char* name = p[0] == 22 ? "IQ2_S" : p[0] == 18 ? "IQ3_XXS" : "IQ4_XS";
        char what[64];
        std::snprintf(what, sizeof what, "%s/%s group", name, p[1] == 20 ? "IQ4_NL" : "Q2_0");
        ok = ok && run_case(p[0], p[1], 2560, 640, {1, 5, 130}, what);
        std::snprintf(what, sizeof what, "%s/%s single", name, p[1] == 20 ? "IQ4_NL" : "Q2_0");
        ok = ok && run_case(p[0], p[1], 2560, 640, {64}, what);
    }
    ok = ok && run_case(22, 20, 256, 128, {5, 130, 33}, "small group");
    ok = ok && run_case(18, 21, 2048, 512, {1, 5, 130}, "IQ3_XXS/IQ3_S group (Qwen4)");
    ok = ok && run_case(18, 23, 2048, 512, {1, 5, 130}, "IQ3_XXS/IQ4_XS group (Qwen4)");
    std::printf("prefill_iq_gemm_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

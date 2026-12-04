// src/core/requant_test.cpp - the gate for the load-time requantizer's PARALLEL row loop.
//
// `requantize_rows_append` fans its rows out across the host's cores (rows are independent: `to_float` is pure
// and ggml's quantizers are per-row).  A wrong split would silently ship DIFFERENT WEIGHTS, so the contract is
// not "fast" but "byte-identical to the serial form" - which is what this test checks, by converting the same
// rows in one call (parallel) and in 16-row pieces (serial, far under the fan-out threshold) and comparing.
//
// The reason the loop is parallel at all: ggml has no fast IQ4_NL quantizer (`ggml-cpu/quants.c` wraps
// quantize_row_iq4_nl_ref, a per-block scale/weight SEARCH), so the model's dense projections cost 426 s and
// the head 96 s of EVERY load single-threaded - measured 2026-10-05 with STRATA_TRACE=1 and
// bench/gyro/requant-probe.cpp.
#include "strata/core/requant.hpp"

#include <ggml.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_failures = 0;

static void one(int src_type, int dst_type, int64_t rows, int64_t cols, const char* name, bool expect_ok = true) {
    if (!expect_ok) {
        std::vector<uint8_t> out;
        std::string why;
        const bool ok = strata::core::requantize_rows_append(src_type, nullptr, rows, cols, dst_type, out, why);
        std::printf("%-30s %6lld x %-5lld %s\n", name, (long long) rows, (long long) cols,
                    ok ? "*** ACCEPTED (should decline) ***" : "declined as expected");
        if (ok) ++g_failures;
        return;
    }
    const uint64_t row_src = strata::core::requant_row_bytes(src_type, cols);
    if (row_src == 0) { std::printf("FAIL %s: row geometry\n", name); ++g_failures; return; }
    std::vector<float> f((size_t) rows * cols);
    uint32_t rng = 0x12345678u;
    for (auto& v : f) {
        rng = rng * 1664525u + 1013904223u;
        v = ((float) (rng >> 8) / 8388608.0f - 1.0f) * 0.05f;
    }
    std::vector<uint8_t> src((size_t) rows * row_src);
    ggml_quantize_chunk((ggml_type) src_type, f.data(), src.data(), 0, rows, cols, nullptr);

    std::vector<uint8_t> par, ser;
    std::string why;
    if (!strata::core::requantize_rows_append(src_type, src.data(), rows, cols, dst_type, par, why)) {
        std::printf("FAIL %s: %s\n", name, why.c_str());
        ++g_failures;
        return;
    }
    for (int64_t r = 0; r < rows; r += 16) {
        const int64_t k = (rows - r) < 16 ? rows - r : 16;
        if (!strata::core::requantize_rows_append(src_type, src.data() + (size_t) r * row_src, k, cols, dst_type,
                                                  ser, why)) {
            std::printf("FAIL %s: serial piece: %s\n", name, why.c_str());
            ++g_failures;
            return;
        }
    }
    const bool same = par.size() == ser.size() && par.size() > 0 &&
                      std::memcmp(par.data(), ser.data(), par.size()) == 0;
    if (!same) {
        std::printf("FAIL %s: parallel and serial bytes DIFFER (%zu vs %zu)\n", name, par.size(), ser.size());
        ++g_failures;
    } else {
        std::printf("%-30s %6lld x %-5lld %8zu bytes  identical\n", name, (long long) rows, (long long) cols,
                    par.size());
    }
}

int main() {
    one(13, 20, 1024, 2560, "Q5_K -> IQ4_NL (dense)");
    one(13, 20, 4096, 2560, "Q5_K -> IQ4_NL (head)");
    one(8, 20, 1024, 2560, "Q8_0 -> IQ4_NL");
    one(8, 2, 1024, 2560, "Q8_0 -> Q4_0 (drafter)");
    one(13, 2, 512, 512, "Q5_K -> Q4_0 (256-wide)");
    one(2, 20, 512, 2560, "Q4_0 -> IQ4_NL");
    // Q5_K needs cols % 256 == 0, so a 640-wide row is DECLINED rather than mangled (the engine relies on it)
    one(13, 20, 8, 640, "Q5_K at n_ff 640 (declined)", false);
    one(13, 20, 1, 2560, "one row");
    one(13, 20, 97, 2560, "97 rows (ragged split)");
    one(13, 20, 2048, 2560, "2048 rows (chunk boundary)");
    std::printf("%s\n", g_failures == 0 ? "requant_test: OK" : "requant_test: FAILURES");
    return g_failures == 0 ? 0 : 1;
}

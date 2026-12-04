// include/strata/core/requant.hpp - the ONE load-time requantizer.
//
// `STRATA_DENSE_IQ4=1` requantizes the model's dense projection weights to `GGML_TYPE_IQ4_NL` (ggml type 20,
// 4.5 bpw, 18 B / 32 elements) at load, so the VRAM they hold goes to the expert cache instead.  The type is
// chosen, not assumed: Q4_0 measured NEGATIVE in this tree for the drafter's dense (that arm is upstream's
// `--mtp-q4 proj` now), and IQ4_XS needs an importance matrix, so IQ4_NL - whose kernel
// `native_mmvq` already carries and which `ggml_quantize_chunk` can write - is the one that fits.
//
// The work is the same at every site (the MTP drafter's dense, `NativeDense`'s GDN/QSA projections, the native
// head, and the pack's quantized dense rows): dequantize the source blocks to f32 on the host, re-quantize
// them with ggml's OWN quantizer (the one the packs are built with, so no new numerics enters the tree), and
// hand back contiguous blocks.  That body lives here once rather than four times.
#pragma once

#include <ggml.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

inline bool env_iq4_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != 0 && std::atoi(v) != 0;
}

/// `1` (or any non-zero) enables the requant of the GGUF-native dense projections; unset or `0` is exactly
/// the pre-knob behaviour.  Read from the environment inside the load paths, so every caller (serve, generate,
/// a layer split's stage) gets it without an argv flag.
inline bool dense_iq4_enabled() { return env_iq4_on("STRATA_DENSE_IQ4"); }

/// The native head is its OWN knob, because it is a different trade from the dense projections: it saves far
/// less VRAM per byte of risk, and it is the tensor that shapes the output distribution directly, so it has
/// to be adoptable or droppable on its own evidence.
inline bool head_iq4_enabled() { return env_iq4_on("STRATA_HEAD_IQ4"); }

/// Can `src_type` be dequantized on the host at all, and does a `cols`-wide row have whole blocks of both
/// forms?  Callers use this to DECLINE a tensor (keeping its original type and bytes) rather than fail a load.
inline bool requantizable(int src_type, int dst_type, int64_t cols) {
    if (src_type == dst_type) return false;
    const ggml_type_traits* trs = ggml_get_type_traits((ggml_type) src_type);
    if (trs == nullptr || trs->to_float == nullptr) return false;
    const int64_t sb = (int64_t) ggml_blck_size((ggml_type) src_type);
    const int64_t db = (int64_t) ggml_blck_size((ggml_type) dst_type);
    if (sb <= 0 || db <= 0 || cols <= 0) return false;
    return cols % sb == 0 && cols % db == 0;
}

/// Bytes one `cols`-wide row of `type` occupies (GGUF block layout).
inline uint64_t requant_row_bytes(int type, int64_t cols) {
    const int64_t bs = (int64_t) ggml_blck_size((ggml_type) type);
    if (bs <= 0 || cols <= 0 || cols % bs != 0) return 0;
    return (uint64_t) (cols / bs) * (uint64_t) ggml_type_size((ggml_type) type);
}

/// Dequantize `rows` x `cols` elements from GGUF blocks of `src_type` at `src`, re-quantize them to
/// `dst_type`, and APPEND the contiguous result to `out`.  One chunk of rows is staged at a time so the f32
/// image stays small (the head's pattern).  Returns false with a reason in `why` and leaves `out` unchanged
/// only if it failed before appending anything; a caller that must fall back keeps the source and discards
/// `out`.
inline bool requantize_rows_append(int src_type, const uint8_t* src, int64_t rows, int64_t cols, int dst_type,
                                   std::vector<uint8_t>& out, std::string& why) {
    if (src == nullptr || rows <= 0) {
        why = "no source rows";
        return false;
    }
    if (!requantizable(src_type, dst_type, cols)) {
        why = "type " + std::to_string(src_type) + " cannot be requantized at width " + std::to_string(cols);
        return false;
    }
    const ggml_type_traits* trs = ggml_get_type_traits((ggml_type) src_type);
    const uint64_t row_src = requant_row_bytes(src_type, cols);
    const uint64_t row_dst = requant_row_bytes(dst_type, cols);
    if (row_src == 0 || row_dst == 0) {
        why = "block geometry is not a whole number of blocks";
        return false;
    }
    const int64_t chunk = (std::max<int64_t>)(1, (int64_t) ((8u << 20) / row_src));
    // ROWS ARE INDEPENDENT: `to_float` is pure and ggml's quantizers are per-row (a row's blocks are whole), so
    // the loop fans out across the host's cores and the bytes are IDENTICAL to the serial form.  This matters
    // because ggml has no fast IQ4_NL quantizer at all - `ggml-cpu/quants.c`'s quantize_row_iq4_nl is a wrapper
    // over quantize_row_iq4_nl_ref, which runs a per-block scale/weight SEARCH - so the dense projections cost
    // 426 s and the head 96 s of EVERY load at ~6.5M elements/s single-threaded (measured: STRATA_TRACE=1 and
    // bench/gyro/requant-probe.cpp, 2026-10-05).  The DEQUANTIZE half is not the problem (to_float runs at
    // 4109M elements/s for Q5_K), IQ4_NL has no SIMD quantizer to switch on, and re-implementing one would put
    // new numerics in the tree - so the loop fans out instead.
    unsigned nthreads = std::thread::hardware_concurrency();
    if (nthreads == 0) nthreads = 1;
    const int64_t rows_per_thread_min = 32;   // below this the spawn costs more than the rows save (a 640-row
                                              // dense tensor is 1.6M elements: 20 threads of ~250 ms/20 each)
    if ((int64_t) nthreads > rows / rows_per_thread_min)
        nthreads = (unsigned) (std::max<int64_t>)(1, rows / rows_per_thread_min);
    if ((uint64_t) rows * row_src < (1u << 20)) nthreads = 1;   // under a MiB, stay on the caller's thread
    if (nthreads > 1) {
        ggml_quantize_init((ggml_type) dst_type);   // once, before the fan-out (it allocates)
        const int64_t per = (rows + (int64_t) nthreads - 1) / (int64_t) nthreads;
        std::vector<std::vector<uint8_t>> parts((size_t) nthreads);
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (unsigned t = 0; t < nthreads; ++t) {
            const int64_t r0 = (int64_t) t * per;
            const int64_t r1 = (std::min<int64_t>)(rows, r0 + per);
            if (r0 >= r1) break;
            pool.emplace_back([&, t, r0, r1] {
                std::vector<uint8_t>& o = parts[t];
                o.resize((size_t) (r1 - r0) * (size_t) row_dst);
                std::vector<float> f32((size_t) chunk * (size_t) cols);
                std::vector<uint8_t> q((size_t) chunk * (size_t) row_dst);
                size_t at = 0;
                for (int64_t r = r0; r < r1; r += chunk) {
                    const int64_t n = (std::min<int64_t>)(chunk, r1 - r);
                    for (int64_t k = 0; k < n; ++k)
                        trs->to_float(src + (size_t) (r + k) * row_src, f32.data() + (size_t) k * (size_t) cols,
                                      cols);
                    ggml_quantize_chunk((ggml_type) dst_type, f32.data(), q.data(), 0, n, cols, nullptr);
                    std::memcpy(o.data() + at, q.data(), (size_t) n * (size_t) row_dst);
                    at += (size_t) n * (size_t) row_dst;
                }
            });
        }
        for (std::thread& th : pool) th.join();
        for (const std::vector<uint8_t>& p : parts) out.insert(out.end(), p.begin(), p.end());
        return true;
    }
    std::vector<float> f32((size_t) chunk * (size_t) cols);
    std::vector<uint8_t> q((size_t) chunk * (size_t) row_dst);
    for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
        const int64_t n = (std::min<int64_t>)(chunk, rows - r0);
        for (int64_t r = 0; r < n; ++r)
            trs->to_float(src + (size_t) (r0 + r) * row_src, f32.data() + (size_t) r * (size_t) cols, cols);
        ggml_quantize_chunk((ggml_type) dst_type, f32.data(), q.data(), 0, n, cols, nullptr);
        out.insert(out.end(), q.begin(), q.begin() + (std::ptrdiff_t) ((size_t) n * (size_t) row_dst));
    }
    return true;
}

}  // namespace strata::core

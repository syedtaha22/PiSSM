/**
 * @file c_api.cpp
 * @brief The exported C interface, a thin layer over the C++ engine.
 *
 * Every function catches all exceptions and turns them into a status code, so nothing
 * unwinds across the language boundary.
 */

#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <unistd.h>

#include "pissm/core/threadpool.hpp"
#include "pissm/model/handles.hpp"
#include "pissm/pissm.h"
#include "pissm/quant/matmul.hpp"
#include "pissm/quant/quantize.hpp"

namespace {

    /**
     * @brief Runs a function and converts exceptions into status codes.
     *
     * @tparam F Callable returning an int status.
     * @param fn The work.
     * @return fn's result, ::PISSM_ERR_NOMEM on allocation failure or ::PISSM_ERR_ARG otherwise.
     */
    template <typename F> int guarded(F &&fn) {
        try {
            return fn();
        } catch (const std::bad_alloc &) {
            return PISSM_ERR_NOMEM;
        } catch (...) {
            return PISSM_ERR_ARG;
        }
    }

}  // namespace

extern "C" {

PISSM_API int pissm_abi_version(void) {
    return PISSM_ABI_VERSION;
}

PISSM_API const char *pissm_simd_name(void) {
#if defined(__AVX2__) && defined(__FMA__)
    return "avx2+fma";
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return "neon+dotprod";
#elif defined(__aarch64__)
    return "neon";
#else
    return "generic";
#endif
}

PISSM_API const char *pissm_strerror(int status) {
    switch (status) {
    case PISSM_OK:              return "ok";
    case PISSM_ERR_ARG:         return "invalid argument";
    case PISSM_ERR_SHAPE:       return "tensor shape does not match the model configuration";
    case PISSM_ERR_NOMEM:       return "out of memory";
    case PISSM_ERR_MISSING:     return "a required tensor has not been set";
    case PISSM_ERR_RANGE:       return "token position or id out of range";
    case PISSM_ERR_UNSUPPORTED: return "unsupported configuration";
    case PISSM_ERR_NONFINITE:   return "non-finite value produced during the forward pass";
    default:                    return "unknown error";
    }
}

PISSM_API int pissm_init(int n_threads) {
    if (n_threads <= 0) {
        const long n = sysconf(_SC_NPROCESSORS_ONLN);
        n_threads = n > 0 ? static_cast<int>(n) : 1;
    }

    pissm::ThreadPool::instance().start(n_threads);
    return PISSM_OK;
}

PISSM_API void pissm_shutdown(void) {
    pissm::ThreadPool::instance().stop();
}

PISSM_API int pissm_threads(void) {
    return pissm::ThreadPool::instance().size();
}

PISSM_API pissm_model *pissm_model_new(const pissm_config *cfg, int *status) {
    int st = cfg == nullptr ? PISSM_ERR_ARG : pissm::Model::validate(*cfg);
    pissm_model *m = nullptr;

    if (st == PISSM_OK) {
        try {
            m = new pissm_model(*cfg);
        } catch (const std::bad_alloc &) {
            st = PISSM_ERR_NOMEM;
        } catch (...) {
            st = PISSM_ERR_ARG;
        }
    }

    if (status != nullptr) {
        *status = st;
    }

    return m;
}

PISSM_API void pissm_model_free(pissm_model *m) {
    delete m;
}

PISSM_API int pissm_set_tensor(pissm_model *m, int slot, int layer, int src_dtype, const void *data,
                               int64_t rows, int64_t cols) {
    if (m == nullptr) {
        return PISSM_ERR_ARG;
    }

    return guarded([&] { return m->impl.setTensor(slot, layer, src_dtype, data, rows, cols); });
}

PISSM_API int pissm_get_matrix(const pissm_model *m, int slot, int layer, int *fmt, int64_t *rows,
                               int64_t *cols, const void **data, int64_t *nbytes) {
    if (m == nullptr || fmt == nullptr || rows == nullptr || cols == nullptr || data == nullptr ||
        nbytes == nullptr) {
        return PISSM_ERR_ARG;
    }

    return guarded(
        [&] { return m->impl.getMatrix(slot, layer, *fmt, *rows, *cols, *data, *nbytes); });
}

PISSM_API int pissm_set_matrix_external(pissm_model *m, int slot, int layer, int fmt, int64_t rows,
                                        int64_t cols, const void *data, int64_t nbytes) {
    if (m == nullptr) {
        return PISSM_ERR_ARG;
    }

    return guarded(
        [&] { return m->impl.setMatrixExternal(slot, layer, fmt, rows, cols, data, nbytes); });
}

PISSM_API int64_t pissm_model_external_bytes(const pissm_model *m) {
    return m == nullptr ? 0 : m->impl.externalBytes();
}

PISSM_API int pissm_tie_lm_head(pissm_model *m) {
    return m == nullptr ? PISSM_ERR_ARG : guarded([&] { return m->impl.tieLmHead(); });
}

PISSM_API int pissm_model_check(const pissm_model *m, char *msg, size_t msg_len) {
    if (m == nullptr) {
        return PISSM_ERR_ARG;
    }

    std::string text;
    const int st = guarded([&] { return m->impl.check(text); });

    if (st != PISSM_OK && msg != nullptr && msg_len > 0) {
        std::snprintf(msg, msg_len, "%s", text.c_str());
    }

    return st;
}

PISSM_API int64_t pissm_model_weight_bytes(const pissm_model *m) {
    return m == nullptr ? 0 : m->impl.weightBytes();
}

PISSM_API int64_t pissm_session_bytes(const pissm_model *m, int32_t max_ctx) {
    return m == nullptr ? 0 : m->impl.sessionBytes(max_ctx);
}

PISSM_API pissm_session *pissm_session_new(pissm_model *m, int32_t max_ctx, int *status) {
    int st = PISSM_OK;
    pissm_session *s = nullptr;

    if (m == nullptr || max_ctx < 0 ||
        (m->impl.config().arch == PISSM_ARCH_LLAMA && max_ctx <= 0)) {
        st = PISSM_ERR_ARG;
    } else {
        try {
            s = new pissm_session(m->impl, max_ctx);
        } catch (const std::bad_alloc &) {
            st = PISSM_ERR_NOMEM;
        } catch (...) {
            st = PISSM_ERR_ARG;
        }
    }

    if (status != nullptr) {
        *status = st;
    }

    return s;
}

PISSM_API void pissm_session_free(pissm_session *s) {
    delete s;
}

PISSM_API void pissm_session_reset(pissm_session *s) {
    if (s != nullptr) {
        s->impl.reset();
    }
}

PISSM_API int32_t pissm_session_pos(const pissm_session *s) {
    return s == nullptr ? 0 : s->impl.position();
}

PISSM_API int pissm_session_commit(pissm_session *s, int32_t keep_tokens) {
    return s == nullptr ? PISSM_ERR_ARG : guarded([&] { return s->impl.commit(keep_tokens); });
}

PISSM_API int pissm_session_copy(pissm_session *dst, const pissm_session *src, int32_t tokens) {
    if (dst == nullptr || src == nullptr) {
        return PISSM_ERR_ARG;
    }

    return guarded([&] { return dst->impl.copyFrom(src->impl, tokens); });
}

PISSM_API int pissm_forward(pissm_model *m, const pissm_seq *seqs, int n_seqs,
                            const void *tokens_in, float *hidden_out, int32_t *tokens_out,
                            float *logits_out) {
    if (m == nullptr) {
        return PISSM_ERR_ARG;
    }

    return guarded([&] {
        return m->impl.forward(seqs, n_seqs, tokens_in, hidden_out, tokens_out, logits_out);
    });
}

PISSM_API void pissm_quantize_q8(const float *x, int64_t n, void *out) {
    pissm::quantizeQ8(x, n, static_cast<pissm::BlockQ8 *>(out));
}

PISSM_API void pissm_dequantize_q8(const void *in, int64_t n, float *out) {
    pissm::dequantizeQ8(static_cast<const pissm::BlockQ8 *>(in), n, out);
}

PISSM_API void pissm_quantize_q4(const float *x, int64_t n, void *out) {
    pissm::quantizeQ4(x, n, static_cast<pissm::BlockQ4 *>(out));
}

PISSM_API void pissm_dequantize_q4(const void *in, int64_t n, float *out) {
    pissm::dequantizeQ4(static_cast<const pissm::BlockQ4 *>(in), n, out);
}

PISSM_API void pissm_matvec_bench(int quant, int64_t rows, int64_t cols, int iters, double *seconds,
                                  double *bytes) {
    try {
        pissm::matvecBench(quant, rows, cols, iters, *seconds, *bytes);
    } catch (...) {
        *seconds = 0.0;
        *bytes = 0.0;
    }
}

}  // extern "C"

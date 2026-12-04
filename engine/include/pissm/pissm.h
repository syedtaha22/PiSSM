/**
 * @file pissm.h
 * @brief Public C ABI of the PiSSM CPU inference engine.
 *
 * The engine executes a contiguous slice of a model (a shard) on the CPU. A shard
 * owns an optional token embedding (first shard), a range of layers, and an optional
 * final norm plus language model head (last shard). Weights are stored quantized
 * (int8 or int4 blocks with scales) or in half or single precision. Every large matrix
 * product runs on SIMD kernels over a persistent thread pool.
 *
 * Per-request state (recurrent state for Mamba, key/value cache for transformers)
 * lives in a session. One forward call may carry several sessions, so concurrent
 * decode steps share a single pass over the weights. A forward call may also carry
 * several tokens per sequence and report a sampled token for each of the trailing
 * positions, which is what speculative decoding needs to verify drafted tokens.
 *
 * The interface is plain C so it can be loaded from any language. No function throws
 * across the boundary. All functions return a ::pissm_status unless noted otherwise.
 */

#ifndef PISSM_PISSM_H
#define PISSM_PISSM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Marks a function as part of the exported interface. */
#define PISSM_API __attribute__((visibility("default")))

/** @brief Version of this interface. Changes whenever a struct or signature changes. */
#define PISSM_ABI_VERSION 10

/** @brief Most sequences one forward call may carry. */
#define PISSM_MAX_SEQS 16

/** @brief Most positions one forward call may sample in total on the last shard. */
#define PISSM_MAX_SAMPLES 32

/** @brief Model architectures. */
enum pissm_arch {
    PISSM_ARCH_MAMBA = 1, /**< Selective state space (Mamba, Falcon-Mamba). */
    PISSM_ARCH_LLAMA = 2, /**< Llama-family decoder (Llama, Mistral, Qwen2). */
};

/** @brief Element types a tensor may have when handed to pissm_set_tensor(). */
enum pissm_src_dtype {
    PISSM_SRC_F32 = 0,  /**< IEEE single precision. */
    PISSM_SRC_F16 = 1,  /**< IEEE half precision. */
    PISSM_SRC_BF16 = 2, /**< Brain floating point, as raw 16-bit patterns. */
};

/** @brief Storage formats of a weight matrix inside the engine. */
enum pissm_quant {
    PISSM_Q_F32 = 0, /**< Single precision. */
    PISSM_Q_F16 = 1, /**< Half precision. */
    PISSM_Q_Q8 = 2,  /**< Blocks of 32 int8 values with a half-precision scale. */
    PISSM_Q_Q4 = 3,  /**< Blocks of 32 4-bit values with a half-precision scale. */
};

/** @brief Tensor slots. Layer slots take the global layer index. */
enum pissm_slot {
    PISSM_T_EMBED = 0,     /**< Token embedding, vocab x d_model. */
    PISSM_T_NORM_F = 1,    /**< Final norm weight. */
    PISSM_T_LM_HEAD = 2,   /**< Language model head, vocab x d_model. */
    PISSM_T_ROPE_FREQ = 3, /**< Rotary inverse frequencies, head_dim / 2 floats. */

    PISSM_T_NORM = 10, /**< Per layer: pre-mixer or pre-attention norm. */

    PISSM_M_IN_PROJ = 20,  /**< Mamba input projection. */
    PISSM_M_CONV_W = 21,   /**< Mamba depthwise convolution kernel. */
    PISSM_M_CONV_B = 22,   /**< Mamba convolution bias. */
    PISSM_M_X_PROJ = 23,   /**< Mamba x projection (time step, B, C). */
    PISSM_M_DT_W = 24,     /**< Mamba time-step projection. */
    PISSM_M_DT_B = 25,     /**< Mamba time-step bias. */
    PISSM_M_A_LOG = 26,    /**< Mamba log of the state matrix. */
    PISSM_M_D = 27,        /**< Mamba skip parameter. */
    PISSM_M_OUT_PROJ = 28, /**< Mamba output projection. */

    PISSM_A_Q = 40,      /**< Attention query projection. */
    PISSM_A_K = 41,      /**< Attention key projection. */
    PISSM_A_V = 42,      /**< Attention value projection. */
    PISSM_A_O = 43,      /**< Attention output projection. */
    PISSM_A_Q_BIAS = 44, /**< Query bias. */
    PISSM_A_K_BIAS = 45, /**< Key bias. */
    PISSM_A_V_BIAS = 46, /**< Value bias. */
    PISSM_A_O_BIAS = 47, /**< Output bias. */
    PISSM_F_NORM = 48,   /**< Pre-MLP norm weight. */
    PISSM_F_GATE = 49,   /**< MLP gate projection. */
    PISSM_F_UP = 50,     /**< MLP up projection. */
    PISSM_F_DOWN = 51,   /**< MLP down projection. */
};

/** @brief Status codes returned by the API. Zero is success. */
enum pissm_status {
    PISSM_OK = 0,               /**< Success. */
    PISSM_ERR_ARG = -1,         /**< Invalid argument. */
    PISSM_ERR_SHAPE = -2,       /**< Tensor shape does not match the configuration. */
    PISSM_ERR_NOMEM = -3,       /**< Allocation failed. */
    PISSM_ERR_MISSING = -4,     /**< A required tensor has not been set. */
    PISSM_ERR_RANGE = -5,       /**< Token id or position out of range. */
    PISSM_ERR_UNSUPPORTED = -6, /**< Configuration the engine cannot run. */
    PISSM_ERR_NONFINITE = -7,   /**< A forward pass produced a non-finite value. */
};

/**
 * @brief Shard configuration. All fields are 32 bits wide so the layout is the same in
 * every language binding.
 */
typedef struct pissm_config {
    int32_t arch;           /**< One of ::pissm_arch. */
    int32_t layer_start;    /**< First layer of the shard, inclusive. */
    int32_t layer_end;      /**< Last layer of the shard, exclusive. */
    int32_t is_first;       /**< Non-zero if the shard owns the embedding. */
    int32_t is_last;        /**< Non-zero if the shard owns the final norm and head. */
    int32_t n_layers_total; /**< Layer count of the whole model. */
    int32_t d_model;        /**< Hidden size. */
    int32_t vocab;          /**< Vocabulary size. */
    int32_t quant;          /**< Default storage format, one of ::pissm_quant. */
    int32_t max_chunk;      /**< Tokens processed per internal chunk. Zero selects 64. */

    int32_t d_inner;   /**< Mamba inner width. */
    int32_t d_state;   /**< Mamba state size per channel. */
    int32_t d_conv;    /**< Mamba convolution kernel width. */
    int32_t dt_rank;   /**< Mamba time-step rank. */
    int32_t bcdt_norm; /**< Non-zero to normalize B, C and the time step (Falcon-Mamba). */
    float mixer_eps;   /**< Epsilon of that normalization. */

    int32_t n_heads;     /**< Attention heads. */
    int32_t n_kv_heads;  /**< Key and value heads. */
    int32_t head_dim;    /**< Width of one head. */
    int32_t ffn_dim;     /**< MLP intermediate width. */
    int32_t qkv_bias;    /**< Non-zero if q, k and v projections have biases. */
    int32_t o_bias;      /**< Non-zero if the output projection has a bias. */
    int32_t tie_lm_head; /**< Non-zero if the head shares the embedding. */
    int32_t reserved0;   /**< Reserved, must be zero. */

    float norm_eps;  /**< Epsilon of every RMSNorm. */
    float reserved1; /**< Reserved, must be zero. */
} pissm_config;

/** @brief Opaque model handle. */
typedef struct pissm_model pissm_model;

/** @brief Opaque session handle. */
typedef struct pissm_session pissm_session;

/** @brief Token selection settings of one sequence. */
typedef struct pissm_sampling {
    float temperature;        /**< Zero selects the most likely token. */
    float top_p;              /**< Nucleus threshold in (0, 1]. One disables. */
    float repetition_penalty; /**< Above one discourages tokens in the history. */
    float min_p;              /**< Drop tokens below this fraction of the best. Zero disables. */
    int32_t top_k;            /**< Keep only the k most likely tokens. Zero disables. */
    int32_t n_history;        /**< Entries in history. */
    const int32_t *history;   /**< Recent token ids for the penalty, may be null. */
    uint64_t seed;            /**< Generator seed, used when the session is first sampled. */
} pissm_sampling;

/** @brief One sequence taking part in a forward call. */
typedef struct pissm_seq {
    pissm_session *session;         /**< The sequence's state. */
    int32_t n_tokens;               /**< Tokens this call adds to the sequence. */
    int32_t want_logits_copy;       /**< Copy the final logits row into logits_out. */
    const pissm_sampling *sampling; /**< Null selects greedy decoding. */
    /**
     * Trailing positions to sample on the last shard. Zero means one, negative means none
     * (the head is not run).
     */
    int32_t n_sample;
    /** Non-zero to keep per-token state for pissm_session_commit(). */
    int32_t capture;
} pissm_seq;

/** @brief Returns the interface version the library was built with. */
PISSM_API int pissm_abi_version(void);

/** @brief Returns the name of the kernel set in use, such as "avx2+fma" or "neon+dotprod". */
PISSM_API const char *pissm_simd_name(void);

/**
 * @brief Describes a status code.
 *
 * @param status A ::pissm_status value.
 * @return A static, human-readable string.
 */
PISSM_API const char *pissm_strerror(int status);

/**
 * @brief Checks the compiled kernels, quantization, conversions, vector math and the
 * thread pool against plain C++ references.
 *
 * @param msg Receives a description of the first failure. May be null.
 * @param msg_len Size of msg in bytes.
 * @return Zero on success, otherwise the number of failed groups.
 */
PISSM_API int pissm_selftest(char *msg, size_t msg_len);

/**
 * @brief Starts the global thread pool. Safe to call again with a different count.
 *
 * @param n_threads Threads including the caller. Zero or less selects the online CPU count.
 * @return A ::pissm_status.
 */
PISSM_API int pissm_init(int n_threads);

/** @brief Stops the global thread pool. */
PISSM_API void pissm_shutdown(void);

/** @brief Returns the number of threads the pool uses, counting the caller. */
PISSM_API int pissm_threads(void);

/**
 * @brief Creates a model shard.
 *
 * @param cfg The configuration.
 * @param status Receives a ::pissm_status. May be null.
 * @return The model, or null on failure.
 */
PISSM_API pissm_model *pissm_model_new(const pissm_config *cfg, int *status);

/**
 * @brief Destroys a model. Sessions created from it must be freed first.
 *
 * @param m The model, may be null.
 */
PISSM_API void pissm_model_free(pissm_model *m);

/**
 * @brief Copies and, for matrices, quantizes one tensor into the model.
 *
 * @param m The model.
 * @param slot A ::pissm_slot.
 * @param layer Global layer index. Ignored for global slots.
 * @param src_dtype A ::pissm_src_dtype.
 * @param data The tensor data in row-major order.
 * @param rows Row count, or 1 for a vector.
 * @param cols Column count, or the vector length.
 * @return A ::pissm_status.
 */
PISSM_API int pissm_set_tensor(pissm_model *m, int slot, int layer, int src_dtype, const void *data,
                               int64_t rows, int64_t cols);

/**
 * @brief Reads back a weight matrix in the engine's storage format, so it can be saved
 * and attached again later without quantizing.
 *
 * @param m The model.
 * @param slot A matrix slot.
 * @param layer Global layer index.
 * @param fmt Receives the ::pissm_quant format.
 * @param rows Receives the row count.
 * @param cols Receives the column count.
 * @param data Receives a pointer valid until the model is freed.
 * @param nbytes Receives the byte length.
 * @return A ::pissm_status.
 */
PISSM_API int pissm_get_matrix(const pissm_model *m, int slot, int layer, int *fmt, int64_t *rows,
                               int64_t *cols, const void **data, int64_t *nbytes);

/**
 * @brief Attaches a weight matrix that is already in the engine's format and lives in
 * memory the caller owns, such as a read-only file mapping.
 *
 * The memory must outlive the model and is never written. The format must be the one the
 * model's quantization setting selects for the slot.
 *
 * @param m The model.
 * @param slot A matrix slot.
 * @param layer Global layer index.
 * @param fmt The ::pissm_quant format of the data.
 * @param rows Row count.
 * @param cols Column count.
 * @param data The matrix bytes.
 * @param nbytes Byte length, which must match the shape.
 * @return A ::pissm_status.
 */
PISSM_API int pissm_set_matrix_external(pissm_model *m, int slot, int layer, int fmt, int64_t rows,
                                        int64_t cols, const void *data, int64_t nbytes);

/**
 * @brief Returns the bytes of weights that live in caller-owned memory.
 *
 * @param m The model.
 */
PISSM_API int64_t pissm_model_external_bytes(const pissm_model *m);

/**
 * @brief Makes the language model head share the embedding matrix.
 *
 * @param m A model whose shard owns both ends.
 * @return A ::pissm_status.
 */
PISSM_API int pissm_tie_lm_head(pissm_model *m);

/**
 * @brief Verifies that every tensor the shard needs has been set.
 *
 * @param m The model.
 * @param msg Receives a description of the first missing tensor. May be null.
 * @param msg_len Size of msg in bytes.
 * @return ::PISSM_OK or ::PISSM_ERR_MISSING.
 */
PISSM_API int pissm_model_check(const pissm_model *m, char *msg, size_t msg_len);

/** @brief Returns the bytes held by the model's weights. */
PISSM_API int64_t pissm_model_weight_bytes(const pissm_model *m);

/**
 * @brief Returns the bytes a session of the given context bound reserves.
 *
 * @param m The model.
 * @param max_ctx Context bound in tokens.
 */
PISSM_API int64_t pissm_session_bytes(const pissm_model *m, int32_t max_ctx);

/**
 * @brief Creates a session.
 *
 * @param m The model.
 * @param max_ctx Context bound in tokens. Required for transformers, zero for no bound on
 * state space models.
 *
 * @param status Receives a ::pissm_status. May be null.
 * @return The session, or null on failure.
 */
PISSM_API pissm_session *pissm_session_new(pissm_model *m, int32_t max_ctx, int *status);

/**
 * @brief Destroys a session.
 *
 * @param s The session, may be null.
 */
PISSM_API void pissm_session_free(pissm_session *s);

/**
 * @brief Returns a session to its initial state.
 *
 * @param s The session.
 */
PISSM_API void pissm_session_reset(pissm_session *s);

/**
 * @brief Returns the number of tokens a session has consumed.
 *
 * @param s The session.
 */
PISSM_API int32_t pissm_session_pos(const pissm_session *s);

/**
 * @brief Rolls a session back to the first keep_tokens tokens of its latest captured call.
 *
 * Applies to the most recent forward call made with pissm_seq::capture set. Afterwards the
 * session is exactly as if only those tokens had been processed.
 *
 * @param s The session.
 * @param keep_tokens Tokens of that call to keep, from 1 to the call's length.
 * @return A ::pissm_status.
 */
PISSM_API int pissm_session_commit(pissm_session *s, int32_t keep_tokens);

/**
 * @brief Replaces a session's state with a copy of another session's state.
 *
 * Both sessions must belong to the same model. The destination may have a different context
 * bound as long as it can hold the copied tokens. The sampler state of the destination is
 * reset.
 *
 * @param dst The session to overwrite.
 * @param src The session to copy.
 * @param tokens Tokens of src to copy, or zero for all of them. Only a transformer can copy
 *        fewer tokens than src has consumed.
 *
 * @return A ::pissm_status.
 */
PISSM_API int pissm_session_copy(pissm_session *dst, const pissm_session *src, int32_t tokens);

/**
 * @brief Runs the shard over several sequences.
 *
 * tokens_in holds int32 token ids on a first shard and float32 hidden states otherwise,
 * packed per sequence in order. A shard that is not last writes float32 hidden states for
 * every input token into hidden_out. The last shard samples a token for each of the final
 * pissm_seq::n_sample positions of every sequence into tokens_out, packed per sequence in
 * order, and optionally copies each sequence's final logits row into logits_out.
 *
 * @param m The model.
 * @param seqs The sequences.
 * @param n_seqs Number of sequences, from 1 to ::PISSM_MAX_SEQS.
 * @param tokens_in Token ids or hidden states.
 * @param hidden_out Output activations, required unless the shard is last.
 * @param tokens_out Sampled tokens, required on the last shard.
 * @param logits_out Final logits per sequence (vocab floats each), may be null.
 * @return A ::pissm_status. After an error the sessions involved must be discarded.
 */
PISSM_API int pissm_forward(pissm_model *m, const pissm_seq *seqs, int n_seqs,
                            const void *tokens_in, float *hidden_out, int32_t *tokens_out,
                            float *logits_out);

/** @brief Quantizes n floats to Q8 blocks. n must be a multiple of 32. */
PISSM_API void pissm_quantize_q8(const float *x, int64_t n, void *out);

/** @brief Expands Q8 blocks to n floats. */
PISSM_API void pissm_dequantize_q8(const void *in, int64_t n, float *out);

/** @brief Quantizes n floats to Q4 blocks. n must be a multiple of 32. */
PISSM_API void pissm_quantize_q4(const float *x, int64_t n, void *out);

/** @brief Expands Q4 blocks to n floats. */
PISSM_API void pissm_dequantize_q4(const void *in, int64_t n, float *out);

/**
 * @brief Times a matrix-vector product, the operation that bounds decode speed.
 *
 * @param quant A ::pissm_quant format.
 * @param rows Matrix rows.
 * @param cols Matrix columns, a multiple of 32 for quantized formats.
 * @param iters Repetitions.
 * @param seconds Receives the elapsed time.
 * @param bytes Receives the weight bytes streamed.
 */
PISSM_API void pissm_matvec_bench(int quant, int64_t rows, int64_t cols, int iters, double *seconds,
                                  double *bytes);

#ifdef __cplusplus
}
#endif

#endif /* PISSM_PISSM_H */

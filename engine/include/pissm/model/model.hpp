/**
 * @file model.hpp
 * @brief A model shard and the sessions that run on it.
 *
 * A Model owns the weights of a contiguous layer range plus, depending on its position in the
 * pipeline, the token embedding and the final norm and head. A Session owns one sequence's
 * state: the convolution window and recurrent state for Mamba, the key/value cache for
 * transformers. Forward passes over several sessions share one pass over the weights.
 */

#ifndef PISSM_MODEL_MODEL_HPP
#define PISSM_MODEL_MODEL_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pissm/core/memory.hpp"
#include "pissm/pissm.h"
#include "pissm/quant/formats.hpp"
#include "pissm/quant/qmatrix.hpp"

namespace pissm {

    class Session;

    /** @brief Most tokens of one sequence whose state a forward call may capture. */
    constexpr int kMaxCaptureTokens = 8;

    /** @brief Weights of one Mamba layer. */
    struct MambaLayer {
        QMatrix inProj;             /**< Input projection, 2 * d_inner rows. */
        QMatrix xProj;              /**< Projection to time step, B and C. */
        QMatrix dtW;                /**< Time-step projection, kept in float. */
        QMatrix outProj;            /**< Output projection. */
        AlignedBuffer<float> norm;  /**< Pre-mixer norm weight. */
        AlignedBuffer<float> convW; /**< Convolution kernel, transposed to [d_conv][d_inner]. */
        AlignedBuffer<float> convB; /**< Convolution bias. */
        AlignedBuffer<float> dtB;   /**< Time-step bias. */
        AlignedBuffer<float> A;     /**< Negated exponential of A_log, [d_inner][d_state]. */
        AlignedBuffer<float> D;     /**< Skip parameter. */
    };

    /** @brief Weights of one transformer layer. */
    struct LlamaLayer {
        QMatrix wq;                    /**< Query projection. */
        QMatrix wk;                    /**< Key projection. */
        QMatrix wv;                    /**< Value projection. */
        QMatrix wo;                    /**< Attention output projection. */
        QMatrix gate;                  /**< MLP gate projection. */
        QMatrix up;                    /**< MLP up projection. */
        QMatrix down;                  /**< MLP down projection. */
        AlignedBuffer<float> attnNorm; /**< Pre-attention norm weight. */
        AlignedBuffer<float> ffnNorm;  /**< Pre-MLP norm weight. */
        AlignedBuffer<float> bq;       /**< Optional query bias. */
        AlignedBuffer<float> bk;       /**< Optional key bias. */
        AlignedBuffer<float> bv;       /**< Optional value bias. */
        AlignedBuffer<float> bo;       /**< Optional output bias. */
    };

    /** @brief Per-sequence work item of one forward chunk. */
    struct ChunkSeq {
        Session *session = nullptr; /**< The sequence's session. */
        int offset = 0;             /**< First row of this sequence within the chunk. */
        int length = 0;             /**< Rows this sequence contributes to the chunk. */
        bool capture = false;       /**< Whether per-token state is recorded. */
    };

    /** @brief A shard of a model together with the scratch buffers its forward pass uses. */
    class Model {
    public:
        /**
         * @brief Validates a configuration and allocates the shard's scratch memory.
         *
         * @param cfg The configuration.
         * @throws std::invalid_argument If the configuration is invalid. what() holds the status.
         * @throws std::bad_alloc If memory cannot be allocated.
         */
        explicit Model(const pissm_config &cfg);

        /**
         * @brief Validates a configuration without building a model.
         *
         * @param cfg The configuration.
         * @return ::PISSM_OK or the reason it is invalid.
         */
        static int validate(const pissm_config &cfg);

        /** @brief Returns the configuration. */
        const pissm_config &config() const {
            return cfg_;
        }
        /** @brief Returns the number of layers this shard holds. */
        int localLayers() const {
            return nLocal_;
        }
        /** @brief Returns the bytes held by the weights. */
        int64_t weightBytes() const {
            return weightBytes_;
        }
        /** @brief Returns the bytes of weights living in memory the caller owns. */
        int64_t externalBytes() const {
            return externalBytes_;
        }
        /** @brief Returns the bytes a session with the given context bound reserves. */
        int64_t sessionBytes(int32_t maxCtx) const;

        /**
         * @brief Copies a tensor into the shard, quantizing matrices.
         *
         * @param slot A ::pissm_slot.
         * @param layer Global layer index, ignored for global slots.
         * @param dtype A ::pissm_src_dtype.
         * @param data Tensor data.
         * @param rows Row count, or 1 for a vector.
         * @param cols Column count or vector length.
         * @return A ::pissm_status.
         */
        int setTensor(int slot, int layer, int dtype, const void *data, int64_t rows, int64_t cols);

        /** @brief Implements pissm_get_matrix(). */
        int getMatrix(int slot, int layer, int &fmt, int64_t &rows, int64_t &cols,
                      const void *&data, int64_t &nbytes) const;

        /** @brief Implements pissm_set_matrix_external(). */
        int setMatrixExternal(int slot, int layer, int fmt, int64_t rows, int64_t cols,
                              const void *data, int64_t nbytes);

        /**
         * @brief Makes the language model head share the embedding matrix.
         *
         * @return A ::pissm_status.
         */
        int tieLmHead();

        /**
         * @brief Verifies that every required tensor has been set.
         *
         * @param msg Receives a description of the first missing tensor.
         * @return ::PISSM_OK or ::PISSM_ERR_MISSING.
         */
        int check(std::string &msg) const;

        /** @brief Implements pissm_forward(). */
        int forward(const pissm_seq *seqs, int nSeqs, const void *tokensIn, float *hiddenOut,
                    int32_t *tokensOut, float *logitsOut);

    private:
        friend class Session;

        /** @brief Scratch buffers reused by every forward chunk. */
        struct Scratch {
            AlignedBuffer<float> h, xn, s1, s2, s3, s4, s5, s6, logits, last, scores;
            AlignedBuffer<ActBlock> xq;
            int scoresCap = 0;
            int scoresThreads = 0;
        };

        /** @brief Returns the matrix a slot refers to, with its expected shape, or null. */
        QMatrix *matrixSlot(int slot, int layer, int64_t &rows, int64_t &cols);
        /** @brief Marks a tensor as present. */
        void markHave(int slot, int layer);
        /** @brief Returns whether a tensor has been set. */
        bool has(int slot, int li) const;
        /**
         * @brief Returns the storage format selected for a matrix slot by the quantization
         * setting.
         */
        int matrixFormat(int slot) const;
        /** @brief Sets a float vector tensor. */
        int setVector(AlignedBuffer<float> &dst, const void *data, int dtype, int64_t rows,
                      int64_t cols, int64_t expect);
        /** @brief Sets a matrix tensor. */
        int setMatrix(QMatrix &dst, int slot, const void *data, int dtype, int64_t rows,
                      int64_t cols, int64_t expRows, int64_t expCols);
        /** @brief Grows the attention score scratch to fit a context bound. */
        void ensureScores(int maxCtx);

        /**
         * @brief Runs the Mamba layers over a chunk of rows.
         *
         * @param seqs Sequences in the chunk.
         * @param T Total rows.
         * @param h Hidden states, updated in place.
         */
        void forwardMamba(const ChunkSeq *seqs, int nSeqs, int T, float *h);

        /**
         * @brief Runs the transformer layers over a chunk of rows.
         *
         * @param seqs Sequences in the chunk.
         * @param T Total rows.
         * @param h Hidden states, updated in place.
         */
        void forwardLlama(const ChunkSeq *seqs, int nSeqs, int T, float *h);

        pissm_config cfg_{};
        int nLocal_ = 0;
        int chunk_ = 64;
        QMatrix embed_;
        QMatrix lmHead_;
        bool lmTied_ = false;
        AlignedBuffer<float> normF_;
        AlignedBuffer<float> invFreq_;
        std::vector<MambaLayer> mamba_;
        std::vector<LlamaLayer> llama_;
        std::vector<uint8_t> have_;
        int64_t weightBytes_ = 0;
        int64_t externalBytes_ = 0;
        Scratch sc_;
    };

    /** @brief One sequence's state on a shard. */
    class Session {
    public:
        /**
         * @brief Allocates state for a sequence.
         *
         * @param model The shard the session runs on. Must outlive the session.
         * @param maxCtx Context bound in tokens.
         * @throws std::bad_alloc If memory cannot be allocated.
         */
        Session(Model &model, int32_t maxCtx);

        /** @brief Returns the session to its initial state. */
        void reset();

        /** @brief Returns the number of tokens consumed. */
        int32_t position() const {
            return pos_;
        }
        /** @brief Returns the context bound. */
        int32_t maxContext() const {
            return maxCtx_;
        }

        /**
         * @brief Rolls back to the first tokens of the latest captured call.
         *
         * @param keepTokens Tokens to keep, from 1 to the call's length.
         * @return A ::pissm_status.
         */
        int commit(int32_t keepTokens);

        /**
         * @brief Replaces this session's state with a copy of another session's state.
         *
         * The sampler state is reset, so the copy draws from its own seed. The two sessions may
         * have different context bounds.
         *
         * @param src A session of the same shard.
         * @param tokens Tokens of src to copy, or zero for all of them. A transformer can copy
         *        a prefix of its cache. A state space model has only its latest state, so it
         *        accepts zero or the full count.
         *
         * @return A ::pissm_status, PISSM_ERR_RANGE if the copy is longer than this session's
         *         context bound, PISSM_ERR_ARG if tokens is not possible.
         */
        int copyFrom(const Session &src, int32_t tokens = 0);

    private:
        friend class Model;

        Model *model_;
        int32_t maxCtx_;
        int32_t pos_ = 0;
        uint64_t rng_ = 0;
        int32_t basePos_ = 0;
        int32_t capturedTokens_ = 0;
        AlignedBuffer<float> convState_;
        AlignedBuffer<float> ssmState_;
        AlignedBuffer<float> capConv_;
        AlignedBuffer<float> capSsm_;
        AlignedBuffer<uint16_t> kCache_;
        AlignedBuffer<uint16_t> vCache_;

        /** @brief Floats of convolution state per layer. */
        std::size_t convPerLayer() const;
        /** @brief Floats of recurrent state per layer. */
        std::size_t ssmPerLayer() const;
        /** @brief Makes sure capture buffers exist for the given token count. */
        void ensureCapture(int tokens);
    };

}  // namespace pissm

#endif  // PISSM_MODEL_MODEL_HPP

/**
 * @file model.cpp
 * @brief Model construction, tensor loading and weight inspection.
 */

#include "pissm/model/model.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <algorithm>

#include "pissm/core/simd.hpp"
#include "pissm/core/threadpool.hpp"
#include "pissm/quant/matmul.hpp"

namespace pissm {

    namespace {

        /** @brief Number of tensor slots tracked per layer. */
        constexpr int kMaxSlot = 64;

        /** @brief Returns true for slots that belong to a layer. */
        bool isLayerSlot(int slot) {
            return slot >= PISSM_T_NORM && slot < kMaxSlot;
        }

        /**
         * @brief Converts a float, half or bfloat16 vector to floats.
         *
         * @param dst Destination.
         * @param data Source.
         * @param dtype A ::pissm_src_dtype.
         * @param n Element count.
         * @return ::PISSM_OK or ::PISSM_ERR_ARG.
         */
        int vectorToF32(float *dst, const void *data, int dtype, int64_t n) {
            switch (dtype) {
            case PISSM_SRC_F32:
                std::memcpy(dst, data, static_cast<std::size_t>(n) * 4);
                return PISSM_OK;

            case PISSM_SRC_F16:
                for (int64_t i = 0; i < n; i++) {
                    dst[i] = f16_to_f32(static_cast<const uint16_t *>(data)[i]);
                }

                return PISSM_OK;

            case PISSM_SRC_BF16:
                for (int64_t i = 0; i < n; i++) {
                    dst[i] = bf16_to_f32(static_cast<const uint16_t *>(data)[i]);
                }

                return PISSM_OK;
            default: return PISSM_ERR_ARG;
            }
        }

    }  // namespace

    int Model::validate(const pissm_config &c) {
        if (c.layer_start < 0 || c.layer_end <= c.layer_start || c.layer_end > c.n_layers_total) {
            return PISSM_ERR_RANGE;
        }

        if (c.d_model <= 0 || c.d_model % 8 != 0 || c.vocab <= 0) {
            return PISSM_ERR_UNSUPPORTED;
        }

        if (c.quant < PISSM_Q_F32 || c.quant > PISSM_Q_Q4) {
            return PISSM_ERR_ARG;
        }

        if (c.arch == PISSM_ARCH_MAMBA) {
            if (c.d_inner <= 0 || c.d_inner % 8 != 0 || c.d_state <= 0 || c.d_state % 8 != 0 ||
                c.d_conv < 2 || c.dt_rank <= 0) {
                return PISSM_ERR_UNSUPPORTED;
            }
        } else if (c.arch == PISSM_ARCH_LLAMA) {
            if (c.n_heads <= 0 || c.n_kv_heads <= 0 || c.n_heads % c.n_kv_heads != 0 ||
                c.head_dim <= 0 || c.head_dim % 8 != 0 || c.head_dim > 256 || c.ffn_dim <= 0) {
                return PISSM_ERR_UNSUPPORTED;
            }
        } else {
            return PISSM_ERR_UNSUPPORTED;
        }

        return PISSM_OK;
    }

    Model::Model(const pissm_config &cfg) : cfg_(cfg) {
        const int status = validate(cfg);

        if (status != PISSM_OK) {
            throw std::invalid_argument(std::to_string(status));
        }

        if (cfg_.max_chunk <= 0) {
            cfg_.max_chunk = 64;
        }

        if (cfg_.max_chunk > 512) {
            cfg_.max_chunk = 512;
        }

        chunk_ = cfg_.max_chunk;
        nLocal_ = cfg_.layer_end - cfg_.layer_start;
        have_.assign(static_cast<std::size_t>(nLocal_ + 1) * kMaxSlot, 0);

        if (cfg_.arch == PISSM_ARCH_MAMBA) {
            mamba_.resize(static_cast<std::size_t>(nLocal_));
        } else {
            llama_.resize(static_cast<std::size_t>(nLocal_));
        }

        const std::size_t C = static_cast<std::size_t>(chunk_);
        const std::size_t d = static_cast<std::size_t>(cfg_.d_model);
        std::size_t sz[6] = {0, 0, 0, 0, 0, 8};
        std::size_t widest = d;

        if (cfg_.arch == PISSM_ARCH_MAMBA) {
            const std::size_t di = static_cast<std::size_t>(cfg_.d_inner);
            const std::size_t ld = static_cast<std::size_t>(cfg_.dt_rank + 2 * cfg_.d_state);
            sz[0] = C * 2 * di;
            sz[1] = C * di;
            sz[2] = C * ld;
            sz[3] = C * di;
            sz[4] = C * di;
            widest = std::max(widest, std::max(di, static_cast<std::size_t>(cfg_.dt_rank)));
        } else {
            const std::size_t qd = static_cast<std::size_t>(cfg_.n_heads) * cfg_.head_dim;
            const std::size_t kd = static_cast<std::size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
            const std::size_t ffn = static_cast<std::size_t>(cfg_.ffn_dim);
            sz[0] = C * qd;
            sz[1] = C * kd;
            sz[2] = C * kd;
            sz[3] = C * qd;
            sz[4] = C * ffn;
            sz[5] = C * ffn;
            widest = std::max(widest, std::max(qd, ffn));
        }

        sc_.h.allocate(C * d);
        sc_.xn.allocate(C * d);
        sc_.s1.allocate(sz[0]);
        sc_.s2.allocate(sz[1]);
        sc_.s3.allocate(sz[2]);
        sc_.s4.allocate(sz[3]);
        sc_.s5.allocate(sz[4]);
        sc_.s6.allocate(sz[5]);
        sc_.xq.allocate(C * (widest / QK + 1));

        if (cfg_.is_last) {
            sc_.logits.allocate(static_cast<std::size_t>(PISSM_MAX_SAMPLES) * cfg_.vocab);
            sc_.last.allocate(static_cast<std::size_t>(PISSM_MAX_SAMPLES) * d);
        }
    }

    int64_t Model::sessionBytes(int32_t maxCtx) const {
        const pissm_config &c = cfg_;

        if (c.arch == PISSM_ARCH_MAMBA) {
            const int64_t conv = static_cast<int64_t>(nLocal_) * (c.d_conv - 1) * c.d_inner * 4;
            const int64_t ssm = static_cast<int64_t>(nLocal_) * c.d_inner * c.d_state * 4;
            return conv + ssm;
        }

        return 2 * static_cast<int64_t>(nLocal_) * c.n_kv_heads * maxCtx * c.head_dim * 2;
    }

    int Model::matrixFormat(int slot) const {
        const int q = cfg_.quant;

        if (q == PISSM_Q_F32 || q == PISSM_Q_F16) {
            return q;
        }

        switch (slot) {
        case PISSM_T_EMBED:
        case PISSM_T_LM_HEAD:
        case PISSM_M_X_PROJ:
        case PISSM_A_K:
        case PISSM_A_V:       return PISSM_Q_Q8;
        case PISSM_M_DT_W:    return PISSM_Q_F32;
        default:              return q;
        }
    }

    void Model::markHave(int slot, int layer) {
        const int block = isLayerSlot(slot) ? (layer - cfg_.layer_start + 1) : 0;
        have_[static_cast<std::size_t>(block) * kMaxSlot + slot] = 1;
    }

    bool Model::has(int slot, int li) const {
        const int block = isLayerSlot(slot) ? li + 1 : 0;
        return have_[static_cast<std::size_t>(block) * kMaxSlot + slot] != 0;
    }

    int Model::setVector(AlignedBuffer<float> &dst, const void *data, int dtype, int64_t rows,
                         int64_t cols, int64_t expect) {
        if (rows * cols != expect) {
            return PISSM_ERR_SHAPE;
        }

        dst.allocate(static_cast<std::size_t>(expect) + 8);
        const int st = vectorToF32(dst.data(), data, dtype, expect);

        if (st == PISSM_OK) {
            weightBytes_ += expect * 4;
        }

        return st;
    }

    int Model::setMatrix(QMatrix &dst, int slot, const void *data, int dtype, int64_t rows,
                         int64_t cols, int64_t expRows, int64_t expCols) {
        if (rows != expRows || cols != expCols) {
            return PISSM_ERR_SHAPE;
        }

        dst.load(matrixFormat(slot), data, dtype, rows, cols);
        weightBytes_ += dst.bytes();
        return PISSM_OK;
    }

    QMatrix *Model::matrixSlot(int slot, int layer, int64_t &rows, int64_t &cols) {
        const pissm_config &c = cfg_;
        const int64_t d = c.d_model;

        if (slot == PISSM_T_EMBED) {
            rows = c.vocab;
            cols = d;
            return c.is_first ? &embed_ : nullptr;
        }

        if (slot == PISSM_T_LM_HEAD) {
            rows = c.vocab;
            cols = d;
            return (c.is_last && !lmTied_) ? &lmHead_ : nullptr;
        }

        if (!isLayerSlot(slot) || layer < c.layer_start || layer >= c.layer_end) {
            return nullptr;
        }

        const std::size_t li = static_cast<std::size_t>(layer - c.layer_start);

        if (c.arch == PISSM_ARCH_MAMBA) {
            MambaLayer &L = mamba_[li];
            const int64_t di = c.d_inner;

            switch (slot) {
            case PISSM_M_IN_PROJ:
                rows = 2 * di;
                cols = d;
                return &L.inProj;

            case PISSM_M_X_PROJ:
                rows = c.dt_rank + 2 * c.d_state;
                cols = di;
                return &L.xProj;

            case PISSM_M_DT_W:
                rows = di;
                cols = c.dt_rank;
                return &L.dtW;

            case PISSM_M_OUT_PROJ:
                rows = d;
                cols = di;
                return &L.outProj;
            default: return nullptr;
            }
        }

        LlamaLayer &L = llama_[li];
        const int64_t qd = static_cast<int64_t>(c.n_heads) * c.head_dim;
        const int64_t kd = static_cast<int64_t>(c.n_kv_heads) * c.head_dim;
        const int64_t ffn = c.ffn_dim;

        switch (slot) {
        case PISSM_A_Q:
            rows = qd;
            cols = d;
            return &L.wq;

        case PISSM_A_K:
            rows = kd;
            cols = d;
            return &L.wk;

        case PISSM_A_V:
            rows = kd;
            cols = d;
            return &L.wv;

        case PISSM_A_O:
            rows = d;
            cols = qd;
            return &L.wo;

        case PISSM_F_GATE:
            rows = ffn;
            cols = d;
            return &L.gate;

        case PISSM_F_UP:
            rows = ffn;
            cols = d;
            return &L.up;

        case PISSM_F_DOWN:
            rows = d;
            cols = ffn;
            return &L.down;
        default: return nullptr;
        }
    }

    int Model::setTensor(int slot, int layer, int dtype, const void *data, int64_t rows,
                         int64_t cols) {
        if (data == nullptr || rows <= 0 || cols <= 0 || dtype < PISSM_SRC_F32 ||
            dtype > PISSM_SRC_BF16) {
            return PISSM_ERR_ARG;
        }

        const pissm_config &c = cfg_;
        const int64_t d = c.d_model;
        std::size_t li = 0;

        if (isLayerSlot(slot)) {
            if (layer < c.layer_start || layer >= c.layer_end) {
                return PISSM_ERR_RANGE;
            }

            li = static_cast<std::size_t>(layer - c.layer_start);
        }

        int st = PISSM_ERR_ARG;

        if (slot <= PISSM_T_ROPE_FREQ) {
            switch (slot) {
            case PISSM_T_EMBED:
                if (!c.is_first) {
                    return PISSM_ERR_UNSUPPORTED;
                }

                st = setMatrix(embed_, slot, data, dtype, rows, cols, c.vocab, d);
                break;

            case PISSM_T_LM_HEAD:
                if (!c.is_last) {
                    return PISSM_ERR_UNSUPPORTED;
                }

                if (lmTied_) {
                    return PISSM_ERR_ARG;
                }

                st = setMatrix(lmHead_, slot, data, dtype, rows, cols, c.vocab, d);
                break;

            case PISSM_T_NORM_F:
                if (!c.is_last) {
                    return PISSM_ERR_UNSUPPORTED;
                }

                st = setVector(normF_, data, dtype, rows, cols, d);
                break;

            case PISSM_T_ROPE_FREQ:
                if (c.arch != PISSM_ARCH_LLAMA) {
                    return PISSM_ERR_UNSUPPORTED;
                }

                st = setVector(invFreq_, data, dtype, rows, cols, c.head_dim / 2);
                break;
            default: break;
            }

            if (st == PISSM_OK) {
                markHave(slot, 0);
            }

            return st;
        }

        if (c.arch == PISSM_ARCH_MAMBA) {
            MambaLayer &L = mamba_[li];
            const int64_t di = c.d_inner;
            const int64_t n = c.d_state;

            switch (slot) {
            case PISSM_T_NORM: st = setVector(L.norm, data, dtype, rows, cols, d); break;
            case PISSM_M_IN_PROJ:
                st = setMatrix(L.inProj, slot, data, dtype, rows, cols, 2 * di, d);
                break;

            case PISSM_M_X_PROJ:
                st = setMatrix(L.xProj, slot, data, dtype, rows, cols, c.dt_rank + 2 * n, di);
                break;

            case PISSM_M_DT_W:
                st = setMatrix(L.dtW, slot, data, dtype, rows, cols, di, c.dt_rank);
                break;

            case PISSM_M_OUT_PROJ:
                st = setMatrix(L.outProj, slot, data, dtype, rows, cols, d, di);
                break;
            case PISSM_M_CONV_B: st = setVector(L.convB, data, dtype, rows, cols, di); break;
            case PISSM_M_DT_B:   st = setVector(L.dtB, data, dtype, rows, cols, di); break;
            case PISSM_M_D:      st = setVector(L.D, data, dtype, rows, cols, di); break;
            case PISSM_M_A_LOG:
                st = setVector(L.A, data, dtype, rows, cols, di * n);

                if (st == PISSM_OK) {
                    for (int64_t i = 0; i < di * n; i++) {
                        L.A[i] = -std::exp(L.A[i]);
                    }
                }

                break;
            case PISSM_M_CONV_W: {
                if (rows != di || cols != c.d_conv) {
                    return PISSM_ERR_SHAPE;
                }

                std::vector<float> tmp(static_cast<std::size_t>(di * cols));
                st = vectorToF32(tmp.data(), data, dtype, di * cols);
                L.convW.allocate(static_cast<std::size_t>(di * cols) + 8);

                for (int64_t i = 0; i < di; i++) {
                    for (int64_t k = 0; k < cols; k++) {
                        L.convW[static_cast<std::size_t>(k * di + i)] =
                            tmp[static_cast<std::size_t>(i * cols + k)];
                    }
                }

                weightBytes_ += di * cols * 4;
                break;
            }
            default: return PISSM_ERR_ARG;
            }
        } else {
            LlamaLayer &L = llama_[li];
            const int64_t qd = static_cast<int64_t>(c.n_heads) * c.head_dim;
            const int64_t kd = static_cast<int64_t>(c.n_kv_heads) * c.head_dim;
            const int64_t f = c.ffn_dim;

            switch (slot) {
            case PISSM_T_NORM:   st = setVector(L.attnNorm, data, dtype, rows, cols, d); break;
            case PISSM_F_NORM:   st = setVector(L.ffnNorm, data, dtype, rows, cols, d); break;
            case PISSM_A_Q:      st = setMatrix(L.wq, slot, data, dtype, rows, cols, qd, d); break;
            case PISSM_A_K:      st = setMatrix(L.wk, slot, data, dtype, rows, cols, kd, d); break;
            case PISSM_A_V:      st = setMatrix(L.wv, slot, data, dtype, rows, cols, kd, d); break;
            case PISSM_A_O:      st = setMatrix(L.wo, slot, data, dtype, rows, cols, d, qd); break;
            case PISSM_F_GATE:   st = setMatrix(L.gate, slot, data, dtype, rows, cols, f, d); break;
            case PISSM_F_UP:     st = setMatrix(L.up, slot, data, dtype, rows, cols, f, d); break;
            case PISSM_F_DOWN:   st = setMatrix(L.down, slot, data, dtype, rows, cols, d, f); break;
            case PISSM_A_Q_BIAS: st = setVector(L.bq, data, dtype, rows, cols, qd); break;
            case PISSM_A_K_BIAS: st = setVector(L.bk, data, dtype, rows, cols, kd); break;
            case PISSM_A_V_BIAS: st = setVector(L.bv, data, dtype, rows, cols, kd); break;
            case PISSM_A_O_BIAS: st = setVector(L.bo, data, dtype, rows, cols, d); break;
            default:             return PISSM_ERR_ARG;
            }
        }

        if (st == PISSM_OK) {
            markHave(slot, layer);
        }

        return st;
    }

    int Model::getMatrix(int slot, int layer, int &fmt, int64_t &rows, int64_t &cols,
                         const void *&data, int64_t &nbytes) const {
        int64_t er, ec;
        const QMatrix *q = const_cast<Model *>(this)->matrixSlot(slot, layer, er, ec);

        if (q == nullptr) {
            return PISSM_ERR_ARG;
        }

        if (!q->valid()) {
            return PISSM_ERR_MISSING;
        }

        fmt = q->format();
        rows = q->rows();
        cols = q->cols();
        data = q->data();
        nbytes = q->bytes();
        return PISSM_OK;
    }

    int Model::setMatrixExternal(int slot, int layer, int fmt, int64_t rows, int64_t cols,
                                 const void *data, int64_t nbytes) {
        if (data == nullptr || rows <= 0 || cols <= 0) {
            return PISSM_ERR_ARG;
        }

        int64_t er, ec;
        QMatrix *q = matrixSlot(slot, layer, er, ec);

        if (q == nullptr) {
            return PISSM_ERR_ARG;
        }

        if (rows != er || cols != ec) {
            return PISSM_ERR_SHAPE;
        }

        if (fmt != effectiveFormat(matrixFormat(slot), cols)) {
            return PISSM_ERR_UNSUPPORTED;
        }

        if (nbytes != static_cast<int64_t>(rowBytes(fmt, cols)) * rows) {
            return PISSM_ERR_SHAPE;
        }

        q->attach(fmt, data, rows, cols);
        weightBytes_ += nbytes;
        externalBytes_ += nbytes;
        markHave(slot, layer);
        return PISSM_OK;
    }

    int Model::tieLmHead() {
        if (!cfg_.is_first || !cfg_.is_last || !has(PISSM_T_EMBED, 0)) {
            return PISSM_ERR_ARG;
        }

        lmTied_ = true;
        have_[PISSM_T_LM_HEAD] = 1;
        return PISSM_OK;
    }

    int Model::check(std::string &msg) const {
        const pissm_config &c = cfg_;
        static const int mamba[] = {PISSM_T_NORM,   PISSM_M_IN_PROJ, PISSM_M_CONV_W, PISSM_M_CONV_B,
                                    PISSM_M_X_PROJ, PISSM_M_DT_W,    PISSM_M_DT_B,   PISSM_M_A_LOG,
                                    PISSM_M_D,      PISSM_M_OUT_PROJ};
        static const int llama[] = {PISSM_T_NORM, PISSM_A_Q,    PISSM_A_K,  PISSM_A_V,   PISSM_A_O,
                                    PISSM_F_NORM, PISSM_F_GATE, PISSM_F_UP, PISSM_F_DOWN};
        int slot = -1;
        int layer = -1;

        if (c.is_first && !has(PISSM_T_EMBED, 0)) {
            slot = PISSM_T_EMBED;
        } else if (c.is_last && !has(PISSM_T_NORM_F, 0)) {
            slot = PISSM_T_NORM_F;
        } else if (c.is_last && !has(PISSM_T_LM_HEAD, 0)) {
            slot = PISSM_T_LM_HEAD;
        } else if (c.arch == PISSM_ARCH_LLAMA && !has(PISSM_T_ROPE_FREQ, 0)) {
            slot = PISSM_T_ROPE_FREQ;
        }

        for (int li = 0; li < nLocal_ && slot < 0; li++) {
            const bool isMamba = c.arch == PISSM_ARCH_MAMBA;
            const int *slots = isMamba ? mamba : llama;
            const int count = isMamba ? 10 : 9;

            for (int k = 0; k < count; k++) {
                if (!has(slots[k], li)) {
                    slot = slots[k];
                    layer = c.layer_start + li;
                    break;
                }
            }

            if (slot < 0 && c.arch == PISSM_ARCH_LLAMA) {
                if (c.qkv_bias && (!has(PISSM_A_Q_BIAS, li) || !has(PISSM_A_K_BIAS, li) ||
                                   !has(PISSM_A_V_BIAS, li))) {
                    slot = PISSM_A_Q_BIAS;
                    layer = c.layer_start + li;
                } else if (c.o_bias && !has(PISSM_A_O_BIAS, li)) {
                    slot = PISSM_A_O_BIAS;
                    layer = c.layer_start + li;
                }
            }
        }

        if (slot < 0) {
            return PISSM_OK;
        }

        msg = "missing tensor slot " + std::to_string(slot) + " (layer " + std::to_string(layer) +
              ")";
        return PISSM_ERR_MISSING;
    }

    void Model::ensureScores(int maxCtx) {
        const int need = (maxCtx + 2 * VW + 7) / VW * VW;
        const int nt = ThreadPool::instance().size();

        if (!sc_.scores.empty() && sc_.scoresCap >= need && sc_.scoresThreads >= nt) {
            return;
        }

        sc_.scores.allocate(static_cast<std::size_t>(need) * static_cast<std::size_t>(nt));
        sc_.scoresCap = need;
        sc_.scoresThreads = nt;
    }

}  // namespace pissm

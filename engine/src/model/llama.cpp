/**
 * @file llama.cpp
 * @brief Decoder-only transformer layers for the Llama family (Llama, Mistral, Qwen2).
 *
 * RMSNorm, grouped-query attention with rotary embeddings and a SwiGLU MLP. Keys and values are
 * cached per session in half precision. Positions are absolute, so rolling a session back only
 * needs its position to move.
 */

#include <cmath>
#include <cstring>

#include "pissm/core/simd.hpp"
#include "pissm/core/threadpool.hpp"
#include "pissm/model/model.hpp"
#include "pissm/ops/ops.hpp"
#include "pissm/quant/matmul.hpp"
#include "pissm/quant/quantize.hpp"

namespace pissm {

    namespace {

        /** @brief State shared by the attention workers of one layer. */
        struct AttentionContext {
            const ChunkSeq *seqs;
            int nSeqs;
            int li;
            int T;
            const pissm_config *cfg;
            const float *q;
            float *out;
            float *scores;
            int scoresStride;
            uint16_t *const *kcache;
            uint16_t *const *vcache;
            const int32_t *maxCtx;
            const int32_t *startPos;
        };

        /**
         * @brief Dot product of a float query and a half-precision key.
         *
         * @param q Query vector.
         * @param k Key vector in half precision.
         * @param n Length, a multiple of 8.
         * @return The dot product.
         */
        inline float dotQueryKey(const float *q, const uint16_t *k, int n) {
            v8f acc = v8_zero();

            for (int i = 0; i < n; i += VW) {
                acc += v8_load(q + i) * v8_load_f16(k + i);
            }

            return v8_sum(acc);
        }

        /**
         * @brief Attention for a range of (token, head) tasks: scores, softmax and weighted values.
         *
         * @param c Layer context.
         * @param tid Thread index.
         * @param nt Thread count.
         */
        void attentionPass(const AttentionContext &c, int tid, int nt) {
            const pissm_config *cfg = c.cfg;
            const int hd = cfg->head_dim;
            const int nh = cfg->n_heads;
            const int nkv = cfg->n_kv_heads;
            const int group = nh / nkv;
            const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
            float *scores = c.scores + static_cast<int64_t>(tid) * c.scoresStride;

            int64_t lo, hi;
            splitRange(static_cast<int64_t>(c.T) * nh, tid, nt, lo, hi);

            for (int64_t task = lo; task < hi; task++) {
                const int t = static_cast<int>(task / nh);
                const int head = static_cast<int>(task % nh);
                int s = 0;

                while (s + 1 < c.nSeqs && t >= c.seqs[s + 1].offset) {
                    s++;
                }

                const int pos = c.startPos[s] + (t - c.seqs[s].offset);
                const int kvh = head / group;
                const int64_t headBase = static_cast<int64_t>(c.li * nkv + kvh) * c.maxCtx[s] * hd;
                const uint16_t *kc = c.kcache[s] + headBase;
                const uint16_t *vc = c.vcache[s] + headBase;
                const float *q =
                    c.q + static_cast<int64_t>(t) * nh * hd + static_cast<int64_t>(head) * hd;

                const int n = pos + 1;
                float mx = -INFINITY;

                for (int j = 0; j < n; j++) {
                    const float v = dotQueryKey(q, kc + static_cast<int64_t>(j) * hd, hd) * scale;
                    scores[j] = v;
                    mx = v > mx ? v : mx;
                }

                const int npad = (n + VW - 1) / VW * VW;

                for (int j = n; j < npad; j++) {
                    scores[j] = mx;
                }

                const v8f vmx = v8_set1(mx);
                v8f vsum = v8_zero();

                for (int j = 0; j < npad; j += VW) {
                    const v8f e = v8_exp(v8_load(scores + j) - vmx);
                    v8_store(scores + j, e);
                    vsum += e;
                }

                const float inv = 1.0f / (v8_sum(vsum) - static_cast<float>(npad - n));

                v8f acc[32];
                const int nv = hd / VW;

                for (int k = 0; k < nv; k++) {
                    acc[k] = v8_zero();
                }

                for (int j = 0; j < n; j++) {
                    const v8f p = v8_set1(scores[j] * inv);
                    const uint16_t *vr = vc + static_cast<int64_t>(j) * hd;

                    for (int k = 0; k < nv; k++) {
                        acc[k] += p * v8_load_f16(vr + k * VW);
                    }
                }

                float *o =
                    c.out + static_cast<int64_t>(t) * nh * hd + static_cast<int64_t>(head) * hd;
                for (int k = 0; k < nv; k++) {
                    v8_store(o + k * VW, acc[k]);
                }
            }
        }

        /**
         * @brief Adds a bias vector to every row.
         *
         * @param y Rows.
         * @param bias Bias, or null to do nothing.
         * @param T Number of rows.
         * @param ld Distance between rows.
         * @param n Row length.
         */
        void addBias(float *y, const float *bias, int T, int64_t ld, int n) {
            if (bias == nullptr) {
                return;
            }

            for (int t = 0; t < T; t++) {
                addInPlace(y + static_cast<int64_t>(t) * ld, bias, n);
            }
        }

        /**
         * @brief Rotates one head vector in the rotate-half layout.
         *
         * @param x The head vector, updated in place.
         * @param half Half the head width.
         * @param cosv Cosines per frequency.
         * @param sinv Sines per frequency.
         */
        void rotate(float *x, int half, const float *cosv, const float *sinv) {
            for (int j = 0; j < half; j++) {
                const float x1 = x[j];
                const float x2 = x[j + half];
                x[j] = x1 * cosv[j] - x2 * sinv[j];
                x[j + half] = x2 * cosv[j] + x1 * sinv[j];
            }
        }

    }  // namespace

    void Model::forwardLlama(const ChunkSeq *seqs, int nSeqs, int T, float *h) {
        const pissm_config &cfg = cfg_;
        const int d = cfg.d_model;
        const int hd = cfg.head_dim;
        const int half = hd / 2;
        const int nh = cfg.n_heads;
        const int nkv = cfg.n_kv_heads;
        const int ffn = cfg.ffn_dim;
        const int64_t qd = static_cast<int64_t>(nh) * hd;
        const int64_t kd = static_cast<int64_t>(nkv) * hd;

        float *xn = sc_.xn.data();
        float *q = sc_.s1.data();
        float *k = sc_.s2.data();
        float *v = sc_.s3.data();
        float *att = sc_.s4.data();
        float *gate = sc_.s5.data();
        float *up = sc_.s6.data();

        uint16_t *kcache[PISSM_MAX_SEQS];
        uint16_t *vcache[PISSM_MAX_SEQS];
        int32_t maxCtx[PISSM_MAX_SEQS];
        int32_t startPos[PISSM_MAX_SEQS];

        for (int s = 0; s < nSeqs; s++) {
            Session *sess = seqs[s].session;
            kcache[s] = sess->kCache_.data();
            vcache[s] = sess->vCache_.data();
            maxCtx[s] = sess->maxCtx_;
            startPos[s] = sess->pos_;
        }

        AttentionContext ac{};
        ac.seqs = seqs;
        ac.nSeqs = nSeqs;
        ac.T = T;
        ac.cfg = &cfg;
        ac.q = q;
        ac.out = att;
        ac.scores = sc_.scores.data();
        ac.scoresStride = sc_.scoresCap;
        ac.kcache = kcache;
        ac.vcache = vcache;
        ac.maxCtx = maxCtx;
        ac.startPos = startPos;

        // Rotary angles depend only on the position, so compute them once per row.
        std::vector<float> cosTable(static_cast<std::size_t>(T) * half);
        std::vector<float> sinTable(static_cast<std::size_t>(T) * half);

        for (int s = 0; s < nSeqs; s++) {
            for (int t = 0; t < seqs[s].length; t++) {
                const int row = seqs[s].offset + t;
                const int pos = startPos[s] + t;

                for (int j = 0; j < half; j++) {
                    const float ang = static_cast<float>(pos) * invFreq_[j];
                    cosTable[static_cast<std::size_t>(row) * half + j] = std::cos(ang);
                    sinTable[static_cast<std::size_t>(row) * half + j] = std::sin(ang);
                }
            }
        }

        ThreadPool &pool = ThreadPool::instance();

        for (int li = 0; li < nLocal_; li++) {
            const LlamaLayer &L = llama_[static_cast<std::size_t>(li)];
            ac.li = li;

            rmsnormRows(h, L.attnNorm.data(), cfg.norm_eps, T, d, xn);

            if (needsActivations(L.wq.format())) {
                quantizeActivations(xn, d, T, d, sc_.xq.data());
            }

            matmul(L.wq, xn, d, sc_.xq.data(), T, q, qd);
            matmul(L.wk, xn, d, sc_.xq.data(), T, k, kd);
            matmul(L.wv, xn, d, sc_.xq.data(), T, v, kd);
            addBias(q, L.bq.empty() ? nullptr : L.bq.data(), T, qd, static_cast<int>(qd));
            addBias(k, L.bk.empty() ? nullptr : L.bk.data(), T, kd, static_cast<int>(kd));
            addBias(v, L.bv.empty() ? nullptr : L.bv.data(), T, kd, static_cast<int>(kd));

            // Rotary embeddings, then append keys and values to each session's cache.
            for (int s = 0; s < nSeqs; s++) {
                for (int t = 0; t < seqs[s].length; t++) {
                    const int row = seqs[s].offset + t;
                    const int pos = startPos[s] + t;
                    const float *cs = &cosTable[static_cast<std::size_t>(row) * half];
                    const float *sn = &sinTable[static_cast<std::size_t>(row) * half];

                    for (int head = 0; head < nh; head++) {
                        rotate(q + static_cast<int64_t>(row) * qd + static_cast<int64_t>(head) * hd,
                               half, cs, sn);
                    }

                    for (int head = 0; head < nkv; head++) {
                        float *kv =
                            k + static_cast<int64_t>(row) * kd + static_cast<int64_t>(head) * hd;
                        rotate(kv, half, cs, sn);
                        const int64_t slot =
                            (static_cast<int64_t>(li * nkv + head) * maxCtx[s] + pos) * hd;
                        const float *vsrc =
                            v + static_cast<int64_t>(row) * kd + static_cast<int64_t>(head) * hd;
                        for (int j = 0; j < hd; j += VW) {
                            v8_store_f16(kcache[s] + slot + j, v8_load(kv + j));
                            v8_store_f16(vcache[s] + slot + j, v8_load(vsrc + j));
                        }
                    }
                }
            }

            pool.run([&](int tid, int nt) { attentionPass(ac, tid, nt); });

            if (needsActivations(L.wo.format())) {
                quantizeActivations(att, qd, T, qd, sc_.xq.data());
            }

            matmul(L.wo, att, qd, sc_.xq.data(), T, xn, d);
            addBias(xn, L.bo.empty() ? nullptr : L.bo.data(), T, d, d);
            addInPlace(h, xn, static_cast<int64_t>(T) * d);

            rmsnormRows(h, L.ffnNorm.data(), cfg.norm_eps, T, d, xn);

            if (needsActivations(L.gate.format())) {
                quantizeActivations(xn, d, T, d, sc_.xq.data());
            }

            matmul(L.gate, xn, d, sc_.xq.data(), T, gate, ffn);
            matmul(L.up, xn, d, sc_.xq.data(), T, up, ffn);
            siluMul(gate, up, gate, static_cast<int64_t>(T) * ffn);

            if (needsActivations(L.down.format())) {
                quantizeActivations(gate, ffn, T, ffn, sc_.xq.data());
            }

            matmul(L.down, gate, ffn, sc_.xq.data(), T, xn, d);
            addInPlace(h, xn, static_cast<int64_t>(T) * d);
        }
    }

}  // namespace pissm

/**
 * @file forward.cpp
 * @brief The forward driver: chunking, embedding, layer dispatch, head and sampling.
 *
 * A call carries one or more sequences. Their tokens are packed into chunks of at most the
 * configured size so scratch memory stays bounded however long a prompt is. Sequences that
 * request state capture or several sampled positions are kept whole inside one chunk. On the
 * last shard the driver applies the final norm to the sampled rows, runs the head once for all
 * of them, and draws a token for every sampled position.
 */

#include <algorithm>
#include <cstring>

#include "pissm/model/handles.hpp"
#include "pissm/ops/ops.hpp"
#include "pissm/quant/matmul.hpp"
#include "pissm/quant/quantize.hpp"
#include "pissm/sampling/sampler.hpp"

namespace pissm {

    int Model::forward(const pissm_seq *seqs, int nSeqs, const void *tokensIn, float *hiddenOut,
                       int32_t *tokensOut, float *logitsOut) {
        if (seqs == nullptr || tokensIn == nullptr || nSeqs < 1 || nSeqs > PISSM_MAX_SEQS) {
            return PISSM_ERR_ARG;
        }

        const pissm_config &cfg = cfg_;

        if ((!cfg.is_last && hiddenOut == nullptr) || (cfg.is_last && tokensOut == nullptr)) {
            return PISSM_ERR_ARG;
        }

        const int d = cfg.d_model;

        int64_t total = 0;
        int remaining[PISSM_MAX_SEQS];
        int consumed[PISSM_MAX_SEQS] = {0};
        int64_t firstRow[PISSM_MAX_SEQS];
        int nSample[PISSM_MAX_SEQS];
        int tokenOffset[PISSM_MAX_SEQS];
        int sampleTotal = 0;
        int maxCtx = 0;

        for (int s = 0; s < nSeqs; s++) {
            Session *ss = seqs[s].session == nullptr ? nullptr : &seqs[s].session->impl;

            if (ss == nullptr || ss->model_ != this || seqs[s].n_tokens < 1) {
                return PISSM_ERR_ARG;
            }

            for (int p = 0; p < s; p++) {
                if (seqs[p].session == seqs[s].session) {
                    return PISSM_ERR_ARG;
                }
            }

            if (ss->maxCtx_ > 0 &&
                static_cast<int64_t>(ss->pos_) + seqs[s].n_tokens > ss->maxCtx_) {
                return PISSM_ERR_RANGE;
            }

            const int ns = seqs[s].n_sample > 0 ? seqs[s].n_sample : (seqs[s].n_sample < 0 ? 0 : 1);
            const bool whole = seqs[s].capture != 0 || ns > 1;

            if (whole && (seqs[s].n_tokens > chunk_ ||
                          (seqs[s].capture && seqs[s].n_tokens > kMaxCaptureTokens))) {
                return PISSM_ERR_RANGE;
            }

            if (cfg.is_last && (ns > seqs[s].n_tokens || ns > kMaxCaptureTokens)) {
                return PISSM_ERR_RANGE;
            }

            nSample[s] = cfg.is_last ? ns : 0;
            tokenOffset[s] = sampleTotal;
            sampleTotal += nSample[s];
            remaining[s] = seqs[s].n_tokens;
            firstRow[s] = total;
            total += seqs[s].n_tokens;
            maxCtx = std::max<int>(maxCtx, ss->maxCtx_);
        }

        if (sampleTotal > PISSM_MAX_SAMPLES) {
            return PISSM_ERR_RANGE;
        }

        if (cfg.is_first) {
            const int32_t *ids = static_cast<const int32_t *>(tokensIn);

            for (int64_t i = 0; i < total; i++) {
                if (ids[i] < 0 || ids[i] >= cfg.vocab) {
                    return PISSM_ERR_RANGE;
                }
            }
        } else if (!allFinite(static_cast<const float *>(tokensIn), total * d)) {
            return PISSM_ERR_NONFINITE;
        }

        if (cfg.arch == PISSM_ARCH_LLAMA) {
            ensureScores(maxCtx);
        }

        for (int s = 0; s < nSeqs; s++) {
            Session *ss = seqs[s].session == nullptr ? nullptr : &seqs[s].session->impl;

            if (seqs[s].capture) {
                ss->basePos_ = ss->pos_;
                ss->capturedTokens_ = seqs[s].n_tokens;
                ss->ensureCapture(seqs[s].n_tokens);
            } else {
                ss->capturedTokens_ = 0;
            }
        }

        for (;;) {
            ChunkSeq chunkSeqs[PISSM_MAX_SEQS];
            int chunkIndex[PISSM_MAX_SEQS];
            int64_t chunkRow[PISSM_MAX_SEQS];
            int nc = 0;
            int T = 0;

            for (int s = 0; s < nSeqs && T < chunk_; s++) {
                if (remaining[s] == 0) {
                    continue;
                }

                const bool whole = seqs[s].capture != 0 || nSample[s] > 1;

                if (whole && remaining[s] > chunk_ - T) {
                    break;
                }

                const int take = std::min(remaining[s], chunk_ - T);
                chunkSeqs[nc].session = &seqs[s].session->impl;
                chunkSeqs[nc].offset = T;
                chunkSeqs[nc].length = take;
                chunkSeqs[nc].capture = seqs[s].capture != 0;
                chunkIndex[nc] = s;
                chunkRow[nc] = firstRow[s] + consumed[s];
                T += take;
                nc++;
            }

            if (nc == 0) {
                break;
            }

            float *h = sc_.h.data();

            for (int k = 0; k < nc; k++) {
                for (int t = 0; t < chunkSeqs[k].length; t++) {
                    const int64_t src = chunkRow[k] + t;
                    float *dst = h + static_cast<int64_t>(chunkSeqs[k].offset + t) * d;

                    if (cfg.is_first) {
                        embed_.rowToF32(static_cast<const int32_t *>(tokensIn)[src], dst);
                    } else {
                        std::memcpy(dst, static_cast<const float *>(tokensIn) + src * d,
                                    static_cast<std::size_t>(d) * sizeof(float));
                    }
                }
            }

            if (cfg.arch == PISSM_ARCH_MAMBA) {
                forwardMamba(chunkSeqs, nc, T, h);
            } else {
                forwardLlama(chunkSeqs, nc, T, h);
            }

            if (!allFinite(h, static_cast<int64_t>(T) * d)) {
                return PISSM_ERR_NONFINITE;
            }

            int rows = 0;
            int finishing[PISSM_MAX_SEQS];
            int nfin = 0;

            for (int k = 0; k < nc; k++) {
                const int s = chunkIndex[k];
                Session *ss = chunkSeqs[k].session;

                if (!cfg.is_last) {
                    std::memcpy(hiddenOut + chunkRow[k] * d,
                                h + static_cast<int64_t>(chunkSeqs[k].offset) * d,
                                static_cast<std::size_t>(chunkSeqs[k].length) * d * sizeof(float));
                }

                ss->pos_ += chunkSeqs[k].length;
                consumed[s] += chunkSeqs[k].length;
                remaining[s] -= chunkSeqs[k].length;

                if (cfg.is_last && remaining[s] == 0 && nSample[s] > 0) {
                    const int end = chunkSeqs[k].offset + chunkSeqs[k].length;

                    for (int j = nSample[s]; j > 0; j--) {
                        rmsnormRows(h + static_cast<int64_t>(end - j) * d, normF_.data(),
                                    cfg.norm_eps, 1, d,
                                    sc_.last.data() + static_cast<int64_t>(rows) * d);
                        rows++;
                    }

                    finishing[nfin++] = s;
                }
            }

            if (nfin > 0) {
                const QMatrix &head = lmTied_ ? embed_ : lmHead_;

                if (needsActivations(head.format())) {
                    quantizeActivations(sc_.last.data(), d, rows, d, sc_.xq.data());
                }

                matmul(head, sc_.last.data(), d, sc_.xq.data(), rows, sc_.logits.data(), cfg.vocab);
                int row = 0;

                for (int j = 0; j < nfin; j++) {
                    const int s = finishing[j];
                    Session *ss = seqs[s].session == nullptr ? nullptr : &seqs[s].session->impl;
                    const pissm_sampling *sp = seqs[s].sampling;

                    if (ss->rng_ == 0) {
                        ss->rng_ = (sp != nullptr && sp->seed != 0)
                                       ? sp->seed * 0x9E3779B97F4A7C15ULL
                                       : 0x2545F4914F6CDD1DULL;
                    }

                    for (int p = 0; p < nSample[s]; p++, row++) {
                        float *lg = sc_.logits.data() + static_cast<int64_t>(row) * cfg.vocab;

                        if (!allFinite(lg, cfg.vocab)) {
                            return PISSM_ERR_NONFINITE;
                        }

                        if (p == nSample[s] - 1 && seqs[s].want_logits_copy &&
                            logitsOut != nullptr) {
                            std::memcpy(logitsOut + static_cast<int64_t>(s) * cfg.vocab, lg,
                                        static_cast<std::size_t>(cfg.vocab) * sizeof(float));
                        }

                        tokensOut[tokenOffset[s] + p] = sampleToken(lg, cfg.vocab, sp, ss->rng_);
                    }
                }
            }
        }

        return PISSM_OK;
    }

}  // namespace pissm

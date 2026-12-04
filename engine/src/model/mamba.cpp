/**
 * @file mamba.cpp
 * @brief Selective state space (Mamba and Falcon-Mamba) layers.
 *
 * A chunk of rows from one or more sequences flows through every local layer: norm, input
 * projection, causal depthwise convolution, selective scan, gate, output projection and
 * residual. Sequence state (the convolution window and the recurrent state) lives in the
 * sessions and persists between calls. When a sequence asks for capture, the state after every
 * token is also recorded so a session can be rolled back to any prefix of the call.
 */

#include <cstring>

#include "pissm/core/simd.hpp"
#include "pissm/core/threadpool.hpp"
#include "pissm/model/model.hpp"
#include "pissm/ops/ops.hpp"
#include "pissm/quant/matmul.hpp"
#include "pissm/quant/quantize.hpp"

namespace pissm {

    namespace {

        /** @brief Everything the convolution and scan workers need for one layer. */
        struct ScanContext {
            const ChunkSeq *seqs;
            int nSeqs;
            int li;
            const pissm_config *cfg;
            const MambaLayer *layer;
            const float *proj;
            float *xc;
            const float *xdbl;
            int xdblLd;
            float *dt;
            float *y;
            std::size_t convPerLayer;
            std::size_t ssmPerLayer;
            std::size_t nLocal;
        };

        /**
         * @brief Returns the convolution state of a session for one layer.
         *
         * @param s The session's raw state array.
         * @param c Context.
         * @return Pointer to [d_conv - 1][d_inner] floats.
         */
        inline float *layerConv(float *s, const ScanContext &c) {
            return s + c.li * c.convPerLayer;
        }

    }  // namespace

    /**
     * @brief Causal depthwise convolution followed by SiLU, vectorized over channels.
     *
     * @param c Layer context.
     * @param convState Per-sequence convolution state arrays.
     * @param capConv Per-sequence capture arrays, null where capture is off.
     * @param tid Thread index.
     * @param nt Thread count.
     */
    static void convPass(const ScanContext &c, float *const *convState, float *const *capConv,
                         int tid, int nt) {
        const int di = c.cfg->d_inner;
        const int dc = c.cfg->d_conv;
        int64_t lo, hi;
        splitRange(di / VW, tid, nt, lo, hi);

        for (int64_t b = lo; b < hi; b++) {
            const int i0 = static_cast<int>(b) * VW;
            const v8f bias = v8_load(c.layer->convB.data() + i0);

            for (int s = 0; s < c.nSeqs; s++) {
                float *cs = layerConv(convState[s], c);
                const int len = c.seqs[s].length;
                const int off = c.seqs[s].offset;

                for (int t = 0; t < len; t++) {
                    v8f acc = bias;

                    for (int k = 0; k < dc; k++) {
                        const int tau = t - (dc - 1 - k);
                        const v8f xv =
                            tau >= 0
                                ? v8_load(c.proj + static_cast<int64_t>(off + tau) * 2 * di + i0)
                                : v8_load(cs + static_cast<int64_t>(dc - 1 + tau) * di + i0);
                        acc +=
                            v8_load(c.layer->convW.data() + static_cast<int64_t>(k) * di + i0) * xv;
                    }

                    v8_store(c.xc + static_cast<int64_t>(off + t) * di + i0, v8_silu(acc));

                    if (capConv[s] != nullptr) {
                        // Window after t + 1 tokens: the last dc - 1 raw inputs.
                        float *dst = capConv[s] +
                                     static_cast<std::size_t>(t) * c.nLocal * c.convPerLayer +
                                     c.li * c.convPerLayer;
                        for (int j = 0; j < dc - 1; j++) {
                            const int m = t + 1 + j;
                            const int64_t src =
                                static_cast<int64_t>(off + m - (dc - 1)) * 2 * di + i0;
                            const v8f v = m < dc - 1
                                              ? v8_load(cs + static_cast<int64_t>(m) * di + i0)
                                              : v8_load(c.proj + src);
                            v8_store(dst + static_cast<int64_t>(j) * di + i0, v);
                        }
                    }
                }

                // Slide the window: keep the last dc - 1 raw inputs.
                for (int j = 0; j < dc - 1; j++) {
                    const int m = len + j;
                    const int64_t src = static_cast<int64_t>(off + m - (dc - 1)) * 2 * di + i0;
                    const v8f v = m < dc - 1 ? v8_load(cs + static_cast<int64_t>(m) * di + i0)
                                             : v8_load(c.proj + src);
                    v8_store(cs + static_cast<int64_t>(j) * di + i0, v);
                }
            }
        }
    }

    /**
     * @brief Selective scan and gating, vectorized over the state dimension.
     *
     * @param c Layer context.
     * @param ssmState Per-sequence recurrent state arrays.
     * @param capSsm Per-sequence capture arrays, null where capture is off.
     * @param tid Thread index.
     * @param nt Thread count.
     */
    static void scanPass(const ScanContext &c, float *const *ssmState, float *const *capSsm,
                         int tid, int nt) {
        const int di = c.cfg->d_inner;
        const int n = c.cfg->d_state;
        const int ld = c.xdblLd;
        const int dtr = c.cfg->dt_rank;
        int64_t lo, hi;
        splitRange(di / VW, tid, nt, lo, hi);

        for (int64_t b = lo; b < hi; b++) {
            const int i0 = static_cast<int>(b) * VW;
            const v8f dtb = v8_load(c.layer->dtB.data() + i0);

            for (int s = 0; s < c.nSeqs; s++) {
                const int len = c.seqs[s].length;
                const int off = c.seqs[s].offset;
                float *ssm = ssmState[s] + c.li * c.ssmPerLayer;

                for (int t = 0; t < len; t++) {
                    float *dtp = c.dt + static_cast<int64_t>(off + t) * di + i0;
                    v8_store(dtp, v8_softplus(v8_load(dtp) + dtb));
                }

                for (int ci = 0; ci < VW; ci++) {
                    const int i = i0 + ci;
                    const float *A = c.layer->A.data() + static_cast<int64_t>(i) * n;
                    float *st = ssm + static_cast<int64_t>(i) * n;

                    for (int t = 0; t < len; t++) {
                        const int row = off + t;
                        const float dtv = c.dt[static_cast<int64_t>(row) * di + i];
                        const float xv = c.xc[static_cast<int64_t>(row) * di + i];
                        const float *Bv = c.xdbl + static_cast<int64_t>(row) * ld + dtr;
                        const float *Cv = c.xdbl + static_cast<int64_t>(row) * ld + dtr + n;
                        const v8f vdt = v8_set1(dtv);
                        const v8f vdx = v8_set1(dtv * xv);
                        v8f ys = v8_zero();

                        for (int j = 0; j < n; j += VW) {
                            const v8f dA = v8_exp(vdt * v8_load(A + j));
                            const v8f h = dA * v8_load(st + j) + vdx * v8_load(Bv + j);
                            v8_store(st + j, h);
                            ys += h * v8_load(Cv + j);
                        }

                        c.y[static_cast<int64_t>(row) * di + i] = v8_sum(ys);

                        if (capSsm[s] != nullptr) {
                            float *dst = capSsm[s] +
                                         static_cast<std::size_t>(t) * c.nLocal * c.ssmPerLayer +
                                         c.li * c.ssmPerLayer + static_cast<std::size_t>(i) * n;
                            std::memcpy(dst, st, static_cast<std::size_t>(n) * sizeof(float));
                        }
                    }
                }

                for (int t = 0; t < len; t++) {
                    const int64_t base = static_cast<int64_t>(off + t) * di + i0;
                    v8f yv = v8_load(c.y + base);
                    const v8f xv = v8_load(c.xc + base);
                    const v8f z =
                        v8_load(c.proj + static_cast<int64_t>(off + t) * 2 * di + di + i0);
                    yv = (yv + v8_load(c.layer->D.data() + i0) * xv) * v8_silu(z);
                    v8_store(c.y + base, yv);
                }
            }
        }
    }

    void Model::forwardMamba(const ChunkSeq *seqs, int nSeqs, int T, float *h) {
        const pissm_config &cfg = cfg_;
        const int d = cfg.d_model;
        const int di = cfg.d_inner;
        const int n = cfg.d_state;
        const int dtr = cfg.dt_rank;
        const int ld = dtr + 2 * n;

        float *xn = sc_.xn.data();
        float *proj = sc_.s1.data();
        float *xc = sc_.s2.data();
        float *xdbl = sc_.s3.data();
        float *dt = sc_.s4.data();
        float *y = sc_.s5.data();

        float *convState[PISSM_MAX_SEQS];
        float *ssmState[PISSM_MAX_SEQS];
        float *capConv[PISSM_MAX_SEQS];
        float *capSsm[PISSM_MAX_SEQS];

        for (int s = 0; s < nSeqs; s++) {
            Session *sess = seqs[s].session;
            convState[s] = sess->convState_.data();
            ssmState[s] = sess->ssmState_.data();
            capConv[s] = seqs[s].capture ? sess->capConv_.data() : nullptr;
            capSsm[s] = seqs[s].capture ? sess->capSsm_.data() : nullptr;
        }

        ScanContext c{};
        c.seqs = seqs;
        c.nSeqs = nSeqs;
        c.cfg = &cfg;
        c.proj = proj;
        c.xc = xc;
        c.xdbl = xdbl;
        c.xdblLd = ld;
        c.dt = dt;
        c.y = y;
        c.convPerLayer = static_cast<std::size_t>(cfg.d_conv - 1) * static_cast<std::size_t>(di);
        c.ssmPerLayer = static_cast<std::size_t>(di) * static_cast<std::size_t>(n);
        c.nLocal = static_cast<std::size_t>(nLocal_);

        ThreadPool &pool = ThreadPool::instance();

        for (int li = 0; li < nLocal_; li++) {
            const MambaLayer &L = mamba_[static_cast<std::size_t>(li)];
            c.li = li;
            c.layer = &L;

            rmsnormRows(h, L.norm.data(), cfg.norm_eps, T, d, xn);

            if (needsActivations(L.inProj.format())) {
                quantizeActivations(xn, d, T, d, sc_.xq.data());
            }

            matmul(L.inProj, xn, d, sc_.xq.data(), T, proj, 2 * static_cast<int64_t>(di));

            pool.run([&](int tid, int nt) { convPass(c, convState, capConv, tid, nt); });

            if (needsActivations(L.xProj.format())) {
                quantizeActivations(xc, di, T, di, sc_.xq.data());
            }

            matmul(L.xProj, xc, di, sc_.xq.data(), T, xdbl, ld);

            if (cfg.bcdt_norm) {
                rmsnormSlice(xdbl, T, ld, 0, dtr, cfg.mixer_eps);
                rmsnormSlice(xdbl, T, ld, dtr, n, cfg.mixer_eps);
                rmsnormSlice(xdbl, T, ld, dtr + n, n, cfg.mixer_eps);
            }

            if (needsActivations(L.dtW.format())) {
                quantizeActivations(xdbl, ld, T, dtr, sc_.xq.data());
            }

            matmul(L.dtW, xdbl, ld, sc_.xq.data(), T, dt, di);

            pool.run([&](int tid, int nt) { scanPass(c, ssmState, capSsm, tid, nt); });

            if (needsActivations(L.outProj.format())) {
                quantizeActivations(y, di, T, di, sc_.xq.data());
            }

            matmul(L.outProj, y, di, sc_.xq.data(), T, xn, d);
            addInPlace(h, xn, static_cast<int64_t>(T) * d);
        }
    }

}  // namespace pissm

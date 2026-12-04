/**
 * @file session.cpp
 * @brief Per-sequence state: allocation, reset and rollback.
 */

#include "pissm/model/model.hpp"

#include <cstring>

namespace pissm {

    Session::Session(Model &model, int32_t maxCtx) : model_(&model), maxCtx_(maxCtx) {
        const pissm_config &c = model.config();
        const std::size_t nl = static_cast<std::size_t>(model.localLayers());

        if (c.arch == PISSM_ARCH_MAMBA) {
            convState_.allocate(nl * convPerLayer());
            ssmState_.allocate(nl * ssmPerLayer());
        } else {
            const std::size_t n = nl * static_cast<std::size_t>(c.n_kv_heads) *
                                  static_cast<std::size_t>(maxCtx) *
                                  static_cast<std::size_t>(c.head_dim);
            kCache_.allocate(n, false);
            vCache_.allocate(n, false);
        }
    }

    std::size_t Session::convPerLayer() const {
        const pissm_config &c = model_->config();
        return static_cast<std::size_t>(c.d_conv - 1) * static_cast<std::size_t>(c.d_inner);
    }

    std::size_t Session::ssmPerLayer() const {
        const pissm_config &c = model_->config();
        return static_cast<std::size_t>(c.d_inner) * static_cast<std::size_t>(c.d_state);
    }

    void Session::reset() {
        pos_ = 0;
        rng_ = 0;
        capturedTokens_ = 0;

        if (!convState_.empty()) {
            std::memset(convState_.data(), 0, convState_.size() * sizeof(float));
            std::memset(ssmState_.data(), 0, ssmState_.size() * sizeof(float));
        }
    }

    void Session::ensureCapture(int tokens) {
        if (model_->config().arch != PISSM_ARCH_MAMBA) {
            return;
        }

        const std::size_t nl = static_cast<std::size_t>(model_->localLayers());
        const std::size_t convNeed = static_cast<std::size_t>(tokens) * nl * convPerLayer();
        const std::size_t ssmNeed = static_cast<std::size_t>(tokens) * nl * ssmPerLayer();

        if (capConv_.size() < convNeed) {
            capConv_.allocate(convNeed, false);
        }

        if (capSsm_.size() < ssmNeed) {
            capSsm_.allocate(ssmNeed, false);
        }
    }

    int Session::commit(int32_t keepTokens) {
        if (capturedTokens_ <= 0 || keepTokens < 1 || keepTokens > capturedTokens_) {
            return PISSM_ERR_ARG;
        }

        if (model_->config().arch == PISSM_ARCH_MAMBA && keepTokens < capturedTokens_) {
            const std::size_t nl = static_cast<std::size_t>(model_->localLayers());
            const std::size_t convTok = nl * convPerLayer();
            const std::size_t ssmTok = nl * ssmPerLayer();
            const std::size_t t = static_cast<std::size_t>(keepTokens - 1);
            std::memcpy(convState_.data(), capConv_.data() + t * convTok, convTok * sizeof(float));
            std::memcpy(ssmState_.data(), capSsm_.data() + t * ssmTok, ssmTok * sizeof(float));
        }

        pos_ = basePos_ + keepTokens;
        capturedTokens_ = keepTokens;
        return PISSM_OK;
    }

    int Session::copyFrom(const Session &src, int32_t tokens) {
        if (src.model_ != model_) {
            return PISSM_ERR_ARG;
        }

        const pissm_config &c = model_->config();
        const int32_t count = tokens == 0 ? src.pos_ : tokens;

        if (count < 1 || count > src.pos_ || (c.arch == PISSM_ARCH_MAMBA && count != src.pos_)) {
            return PISSM_ERR_ARG;
        }

        if (count > maxCtx_) {
            return PISSM_ERR_RANGE;
        }

        if (c.arch == PISSM_ARCH_MAMBA) {
            std::memcpy(convState_.data(), src.convState_.data(),
                        convState_.size() * sizeof(float));
            std::memcpy(ssmState_.data(), src.ssmState_.data(), ssmState_.size() * sizeof(float));
        } else {
            const std::size_t strips = static_cast<std::size_t>(model_->localLayers()) *
                                       static_cast<std::size_t>(c.n_kv_heads);
            const std::size_t hd = static_cast<std::size_t>(c.head_dim);
            const std::size_t used = static_cast<std::size_t>(count) * hd;

            for (std::size_t s = 0; s < strips; s++) {
                const std::size_t from = s * static_cast<std::size_t>(src.maxCtx_) * hd;
                const std::size_t to = s * static_cast<std::size_t>(maxCtx_) * hd;
                std::memcpy(kCache_.data() + to, src.kCache_.data() + from,
                            used * sizeof(uint16_t));
                std::memcpy(vCache_.data() + to, src.vCache_.data() + from,
                            used * sizeof(uint16_t));
            }
        }

        pos_ = count;
        rng_ = 0;
        basePos_ = 0;
        capturedTokens_ = 0;
        return PISSM_OK;
    }

}  // namespace pissm

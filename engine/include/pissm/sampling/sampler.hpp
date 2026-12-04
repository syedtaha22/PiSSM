/**
 * @file sampler.hpp
 * @brief Token selection from a row of logits.
 */

#ifndef PISSM_SAMPLING_SAMPLER_HPP
#define PISSM_SAMPLING_SAMPLER_HPP

#include <cstdint>

#include "pissm/pissm.h"

namespace pissm {

    /**
     * @brief Selects the next token.
     *
     * Applies the repetition penalty (once per distinct token), then either picks the most likely
     * token (temperature zero) or applies temperature, top-k, min-p and top-p and draws from the
     * remaining distribution with a xorshift generator. The candidate pool is capped at 1024
     * tokens.
     *
     * @param logits The logits row. Modified in place by the penalty.
     * @param vocab Row length.
     * @param sp Sampling settings, or null for greedy decoding.
     * @param rng Generator state, advanced when a draw is made.
     * @return The selected token id.
     */
    int32_t sampleToken(float *logits, int vocab, const pissm_sampling *sp, uint64_t &rng);

}  // namespace pissm

#endif  // PISSM_SAMPLING_SAMPLER_HPP

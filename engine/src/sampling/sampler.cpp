/**
 * @file sampler.cpp
 * @brief Repetition penalty, temperature, top-k, top-p, min-p and the random draw.
 */

#include "pissm/sampling/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pissm {

    namespace {

        /** @brief Largest number of candidates kept for sampling. */
        constexpr int kMaxCandidates = 1024;

        /** @brief A token and its logit. */
        struct Candidate {
            float value;
            int32_t id;
        };

        /**
         * @brief Advances a xorshift64* generator.
         *
         * @param s Generator state.
         * @return The next 64 random bits.
         */
        uint64_t nextRandom(uint64_t &s) {
            uint64_t x = s;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            s = x;
            return x * 2685821657736338717ULL;
        }

        /**
         * @brief Draws a uniform number in [0, 1).
         *
         * @param s Generator state.
         * @return The number.
         */
        double uniform(uint64_t &s) {
            return static_cast<double>(nextRandom(s) >> 11) * (1.0 / 9007199254740992.0);
        }

        /**
         * @brief Divides or multiplies the logits of every distinct token in the history.
         *
         * @param logits Logits row.
         * @param vocab Row length.
         * @param sp Settings holding the history and penalty.
         */
        void applyRepetitionPenalty(float *logits, int vocab, const pissm_sampling &sp) {
            std::vector<uint8_t> seen(static_cast<std::size_t>(vocab), 0);

            for (int i = 0; i < sp.n_history; i++) {
                const int32_t id = sp.history[i];

                if (id >= 0 && id < vocab && !seen[id]) {
                    seen[id] = 1;
                    const float v = logits[id];
                    logits[id] = v > 0.0f ? v / sp.repetition_penalty : v * sp.repetition_penalty;
                }
            }
        }

    }  // namespace

    int32_t sampleToken(float *logits, int vocab, const pissm_sampling *sp, uint64_t &rng) {
        if (sp != nullptr && sp->repetition_penalty > 0.0f && sp->repetition_penalty != 1.0f &&
            sp->history != nullptr && sp->n_history > 0) {
            applyRepetitionPenalty(logits, vocab, *sp);
        }

        if (sp == nullptr || sp->temperature <= 0.0f) {
            return static_cast<int32_t>(std::max_element(logits, logits + vocab) - logits);
        }

        int k = sp->top_k > 0 ? sp->top_k : kMaxCandidates;
        k = std::min(std::min(k, kMaxCandidates), vocab);

        std::vector<Candidate> cand(static_cast<std::size_t>(vocab));

        for (int i = 0; i < vocab; i++) {
            cand[i] = {logits[i], i};
        }

        auto greater = [](const Candidate &a, const Candidate &b) { return a.value > b.value; };
        std::nth_element(cand.begin(), cand.begin() + (k - 1), cand.end(), greater);
        std::sort(cand.begin(), cand.begin() + k, greater);

        const float invT = 1.0f / sp->temperature;
        const float mx = cand[0].value;
        std::vector<float> p(static_cast<std::size_t>(k));
        double sum = 0.0;

        for (int i = 0; i < k; i++) {
            p[i] = std::exp((cand[i].value - mx) * invT);
            sum += p[i];
        }

        for (int i = 0; i < k; i++) {
            p[i] = static_cast<float>(p[i] / sum);
        }

        int keep = k;

        if (sp->min_p > 0.0f) {
            const float floorP = p[0] * sp->min_p;
            int j = 1;

            while (j < keep && p[j] >= floorP) {
                j++;
            }

            keep = j;
        }

        if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
            double cum = 0.0;
            int j = 0;

            while (j < keep) {
                cum += p[j];
                j++;

                if (cum >= sp->top_p) {
                    break;
                }
            }

            keep = j;
        }

        double total = 0.0;

        for (int i = 0; i < keep; i++) {
            total += p[i];
        }

        const double r = uniform(rng) * total;
        double acc = 0.0;

        for (int i = 0; i < keep; i++) {
            acc += p[i];

            if (r < acc) {
                return cand[i].id;
            }
        }

        return cand[keep - 1].id;
    }

}  // namespace pissm

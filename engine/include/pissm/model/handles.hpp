/**
 * @file handles.hpp
 * @brief Definitions of the opaque handle types exposed by the C interface.
 */

#ifndef PISSM_MODEL_HANDLES_HPP
#define PISSM_MODEL_HANDLES_HPP

#include "pissm/model/model.hpp"
#include "pissm/pissm.h"

/** @brief Opaque model handle: wraps the C++ model. */
struct pissm_model {
    pissm::Model impl;  ///< The wrapped model.
    /** @brief Builds the model from a validated configuration. */
    explicit pissm_model(const pissm_config &cfg) : impl(cfg) {
    }
};

/** @brief Opaque session handle: wraps the C++ session. */
struct pissm_session {
    pissm::Session impl;  ///< The wrapped session.
    /** @brief Allocates a session for a model. */
    pissm_session(pissm::Model &m, int32_t maxCtx) : impl(m, maxCtx) {
    }
};

#endif  // PISSM_MODEL_HANDLES_HPP

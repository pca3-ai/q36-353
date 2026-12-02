#ifndef Q36_SAMPLER_INTERNAL_H
#define Q36_SAMPLER_INTERNAL_H

#include "q36_gguf.h"

#include <stdint.h>

q36_status q36_sampler_sample(const float *logits,
                              uint32_t vocabulary_size,
                              float temperature,
                              uint32_t top_k,
                              float top_p,
                              uint64_t *random_state,
                              uint32_t *workspace,
                              uint32_t *token);

#endif

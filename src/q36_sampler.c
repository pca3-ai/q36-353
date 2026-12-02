#include "q36_sampler_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdbool.h>

static bool token_better(const float *logits, uint32_t left, uint32_t right) {
    if (logits[left] > logits[right]) return true;
    if (logits[left] < logits[right]) return false;
    return left < right;
}

static bool token_worse(const float *logits, uint32_t left, uint32_t right) {
    return token_better(logits, right, left);
}

static void worst_heap_sift_down(uint32_t *tokens, uint32_t count, uint32_t root,
                                 const float *logits) {
    for (;;) {
        const uint32_t left = root * 2U + 1U;
        if (left >= count) return;
        uint32_t worst = root;
        if (token_worse(logits, tokens[left], tokens[worst])) worst = left;
        const uint32_t right = left + 1U;
        if (right < count && token_worse(logits, tokens[right], tokens[worst])) worst = right;
        if (worst == root) return;
        const uint32_t temporary = tokens[root];
        tokens[root] = tokens[worst];
        tokens[worst] = temporary;
        root = worst;
    }
}

static void select_and_order_top_k(const float *logits, uint32_t vocabulary_size,
                                   uint32_t top_k, uint32_t *workspace) {
    for (uint32_t i = 0U; i < top_k; ++i) workspace[i] = i;
    for (uint32_t i = top_k / 2U; i > 0U; --i)
        worst_heap_sift_down(workspace, top_k, i - 1U, logits);
    for (uint32_t i = top_k; i < vocabulary_size; ++i) {
        if (token_better(logits, i, workspace[0])) {
            workspace[0] = i;
            worst_heap_sift_down(workspace, top_k, 0U, logits);
        }
    }
    for (uint32_t count = top_k; count > 1U; --count) {
        const uint32_t temporary = workspace[0];
        workspace[0] = workspace[count - 1U];
        workspace[count - 1U] = temporary;
        worst_heap_sift_down(workspace, count - 1U, 0U, logits);
    }
}

static uint64_t next_random(uint64_t *state) {
    *state += UINT64_C(0x9e3779b97f4a7c15);
    uint64_t value = *state;
    value = (value ^ (value >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27U)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31U);
}

q36_status q36_sampler_sample(const float *logits,
                              uint32_t vocabulary_size,
                              float temperature,
                              uint32_t top_k,
                              float top_p,
                              uint64_t *random_state,
                              uint32_t *workspace,
                              uint32_t *token) {
    if (logits == NULL || vocabulary_size == 0U || !isfinite(temperature) || temperature < 0.0F ||
        !isfinite(top_p) || top_p <= 0.0F || top_p > 1.0F || token == NULL) return Q36_ERR_ARGUMENT;
    uint32_t greedy = 0U;
    for (uint32_t i = 0U; i < vocabulary_size; ++i) {
        if (!isfinite(logits[i])) return Q36_ERR_FORMAT;
        if (token_better(logits, i, greedy)) greedy = i;
    }
    if (temperature == 0.0F) {
        *token = greedy;
        return Q36_OK;
    }
    if (top_k == 0U || top_k > vocabulary_size || random_state == NULL || workspace == NULL)
        return Q36_ERR_ARGUMENT;
    select_and_order_top_k(logits, vocabulary_size, top_k, workspace);
    const float maximum = logits[workspace[0]];
    double total = 0.0;
    for (uint32_t i = 0U; i < top_k; ++i) {
        const float weight = (float)exp(((double)logits[workspace[i]] - (double)maximum) /
                                        (double)temperature);
        total += weight;
    }
    if (!isfinite(total) || total <= 0.0) return Q36_ERR_FORMAT;
    double cumulative = 0.0;
    uint32_t kept = 0U;
    do {
        const float weight = (float)exp(((double)logits[workspace[kept]] - (double)maximum) /
                                        (double)temperature);
        cumulative += weight;
        ++kept;
    } while (kept < top_k && cumulative / total < top_p);
    const double unit = (double)(next_random(random_state) >> 11U) * 0x1.0p-53;
    const double target = unit * cumulative;
    double selected = 0.0;
    for (uint32_t i = 0U; i < kept; ++i) {
        const float weight = (float)exp(((double)logits[workspace[i]] - (double)maximum) /
                                        (double)temperature);
        selected += weight;
        if (target < selected || i + 1U == kept) {
            *token = workspace[i];
            return Q36_OK;
        }
    }
    return Q36_ERR_FORMAT;
}

#ifndef Q36_EXPLORATION_H
#define Q36_EXPLORATION_H

/* Repository-only compatibility surface for pre-library Gate K/V evidence. */
#include "q36.h"
#include "q36_gguf.h"

typedef struct q36_model q36_model;
typedef struct q36_metrics {
    uint64_t budget_bytes,ledger_bytes,baseline_footprint,current_footprint,peak_footprint;
    uint64_t swapins_delta,swapouts_delta,pageouts_delta,throttled_pages_delta;
    uint64_t vm_free_pages;
    uint32_t vm_page_size,expert_cache_slots,position;
} q36_metrics;

q36_status q36_model_open(const char *path, uint32_t memory_gb, q36_model **model);
q36_status q36_model_prefill_tokens(q36_model *model, const uint32_t *tokens,
                                    uint32_t token_count, uint32_t *next_token);
q36_status q36_model_reset(q36_model *model);
q36_status q36_model_forward_token(q36_model *model, uint32_t token, uint32_t *next_token);
q36_status q36_model_kernel_self_test(q36_model *model);
q36_status q36_model_tokenize(q36_model *model, const char *utf8, uint32_t *tokens,
                              uint32_t capacity, uint32_t *token_count);
q36_status q36_model_token_piece(q36_model *model, uint32_t token, char *utf8,
                                 uint32_t capacity, uint32_t *byte_count);
q36_status q36_model_format_user_chat(q36_model *model, const char *prompt, uint32_t *tokens,
                                      uint32_t capacity, uint32_t *token_count);
q36_status q36_model_get_metrics(q36_model *model, q36_metrics *metrics);
void q36_model_cancel(q36_model *model);
void q36_model_close(q36_model *model);

#endif

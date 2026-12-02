#ifndef Q36_INTERNAL_H
#define Q36_INTERNAL_H

#include "q36_exploration.h"
#include "q36_release_internal.h"
#include "q36_sampler_internal.h"

#include <stdatomic.h>

enum { Q36_RELEASE_DIRECTORY_CAPACITY = 4096 };
enum { Q36_INTERNAL_VOCABULARY_SIZE = 248320 };
enum { Q36_OUTPUT_CAPTURE_CAPACITY = 65536, Q36_TOOL_CALL_CAPACITY = 16 };
enum { Q36_STREAM_PENDING_CAPACITY = 8256, Q36_STREAM_UTF8_CAPACITY = 24768 };
enum { Q36_MODEL_TOKENIZER_WORKSPACE_BYTES = 1838592 };
enum { Q36_SEQUENCE_OPERATION_WORKSPACE_BYTES =
    Q36_MAX_TEXT_INPUT_BYTES + Q36_CONTEXT_MAX_TOKENS * sizeof(uint32_t) };

typedef struct q36_tool_call_storage {
    uint32_t name_offset, name_size;
    uint32_t arguments_offset, arguments_size;
} q36_tool_call_storage;

struct q36_model;
struct q36_vision;
struct q36_tokenizer;

struct q36_model_t {
    void *metal_device;
    struct q36_sequence_t *sequence;
    struct q36_tokenizer *tokenizer;
    uint64_t memory_budget_bytes;
    q36_release_artifacts release;
    char release_directory[Q36_RELEASE_DIRECTORY_CAPACITY];
};

struct q36_sequence_t {
    struct q36_model_t *owner;
    struct q36_model *engine;
    struct q36_vision *vision;
    atomic_uint operation_control;
    q36_resource_plan_t plan;
    uint32_t last_image_visual_tokens;
    uint32_t visual_tokens_in_context;
    uint32_t input_mode;
    uint32_t last_chat_role;
    uint8_t generation_state;
    uint8_t generation_phase;
    uint8_t generation_control_newlines;
    uint32_t generation_reasoning_sampled;
    bool output_capture_overflow;
    uint32_t output_capture_size;
    uint32_t tool_arena_size;
    uint32_t tool_call_count;
    uint8_t output_capture[Q36_OUTPUT_CAPTURE_CAPACITY];
    uint8_t tool_arena[Q36_OUTPUT_CAPTURE_CAPACITY];
    uint8_t stream_pending[Q36_STREAM_PENDING_CAPACITY];
    uint8_t stream_utf8[Q36_STREAM_UTF8_CAPACITY];
    uint8_t *operation_workspace;
    q36_tool_call_storage tool_calls[Q36_TOOL_CALL_CAPACITY];
    uint32_t sampler_workspace[Q36_INTERNAL_VOCABULARY_SIZE];
};

q36_status q36_model_open_bytes_internal(const char *path,
                                         uint64_t budget_bytes,
                                         uint32_t context_capacity,
                                         q36_vision_mode_t vision_mode,
                                         struct q36_model **result);
q36_status q36_model_open_bytes_trusted_internal(const char *path,
                                                 const char *metal_source_path,
                                                 uint64_t budget_bytes,
                                                 uint32_t context_capacity,
                                                 q36_vision_mode_t vision_mode,
                                                 struct q36_model **result);
q36_status q36_model_resource_plan_internal(struct q36_model *model,
                                            q36_resource_plan_t *plan,
                                            uint32_t *physical_position,
                                            uint32_t *logical_rope_position,
                                            uint32_t *expert_slots_used);
void q36_model_clear_cancel_internal(struct q36_model *model);
q36_status q36_model_generation_state_internal(struct q36_model *model,
                                               const float **logits,
                                               uint32_t *vocabulary_size,
                                               uint32_t *eos_token);
q36_status q36_model_tokenize_bytes_internal(struct q36_model *model,
                                             const uint8_t *utf8,
                                             size_t byte_count,
                                             uint32_t *tokens,
                                             uint32_t capacity,
                                             uint32_t *token_count);
q36_status q36_model_token_piece_bytes_internal(struct q36_model *model,
                                                uint32_t token,
                                                uint8_t *bytes,
                                                uint32_t capacity,
                                                uint32_t *byte_count);
q36_status q36_tokenizer_open_internal(const char *path, struct q36_tokenizer **result);
void q36_tokenizer_close_internal(struct q36_tokenizer *tokenizer);
q36_status q36_tokenizer_encode_internal(struct q36_tokenizer *tokenizer,
                                         const uint8_t *utf8,
                                         size_t byte_count,
                                         uint32_t *tokens,
                                         uint32_t capacity,
                                         uint32_t *token_count);
q36_status q36_tokenizer_piece_internal(struct q36_tokenizer *tokenizer,
                                        uint32_t token,
                                        uint8_t *bytes,
                                        uint32_t capacity,
                                        uint32_t *byte_count);
q36_status q36_model_bind_tokenizer_internal(struct q36_model *model,
                                             struct q36_tokenizer *tokenizer);

#endif

#ifndef Q36_H
#define Q36_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Owner-approved Gate 0B production interface. Symbols are implemented only
 * in their authorized gates. The matched header, static archive, resources,
 * manifest, and application form one release; V1 makes no cross-release ABI
 * promise.
 */

#define Q36_CONTEXT_MIN_TOKENS UINT32_C(1024)
#define Q36_CONTEXT_DEFAULT_TOKENS UINT32_C(32768)
#define Q36_CONTEXT_MAX_TOKENS UINT32_C(262144)
#define Q36_IMAGE_MIN_VISUAL_TOKENS UINT32_C(64)
#define Q36_IMAGE_MAX_VISUAL_TOKENS UINT32_C(512)
#define Q36_IMAGE_MAX_EDGE_PIXELS UINT32_C(16384)
#define Q36_MAX_STOP_TOKENS UINT32_C(16)
#define Q36_MAX_STOP_STRINGS UINT32_C(8)
#define Q36_MAX_STOP_STRING_BYTES UINT32_C(64)
/* Complete tokenizer input or formatted restoration/append stream. */
#define Q36_MAX_TEXT_INPUT_BYTES UINT32_C(33554432)
#define Q36_MAX_REASONING_TRANSITION_BYTES UINT32_C(1024)
#define Q36_REASONING_BUDGET_UNLIMITED INT64_C(-1)

typedef struct q36_model_t q36_model_t;
typedef struct q36_sequence_t q36_sequence_t;

typedef enum q36_status_t {
    Q36_STATUS_OK = 0,
    Q36_STATUS_INVALID_ARGUMENT,
    Q36_STATUS_INVALID_UTF8,
    Q36_STATUS_INVALID_STATE,
    Q36_STATUS_BUSY,
    Q36_STATUS_IO,
    Q36_STATUS_ARTIFACT_MISMATCH,
    Q36_STATUS_UNSUPPORTED_DEVICE,
    Q36_STATUS_RESOURCE_LIMIT,     /* Resource-plan or device-admission failure. */
    Q36_STATUS_BUFFER_TOO_SMALL,   /* Required capacity reported; no partial output. */
    Q36_STATUS_OUT_OF_MEMORY,
    Q36_STATUS_CONTEXT_LIMIT,
    Q36_STATUS_UNSUPPORTED_INPUT,
    Q36_STATUS_CANCELLED,
    Q36_STATUS_INTERNAL
} q36_status_t;

typedef enum q36_stage_t {
    Q36_STAGE_NONE = 0,
    Q36_STAGE_MANIFEST,
    Q36_STAGE_LANGUAGE_ARTIFACT,
    Q36_STAGE_VISION_ARTIFACT,
    Q36_STAGE_METAL_RESOURCE,
    Q36_STAGE_DEVICE,
    Q36_STAGE_RESOURCE_PLAN,
    Q36_STAGE_INITIALIZATION,
    Q36_STAGE_TOKENIZER,
    Q36_STAGE_CHAT_TEMPLATE,
    Q36_STAGE_IMAGE,
    Q36_STAGE_PREFILL,
    Q36_STAGE_DECODE,
    Q36_STAGE_OUTPUT
} q36_stage_t;

typedef struct q36_bytes_t {
    const uint8_t *data;
    size_t size_bytes;
} q36_bytes_t;

typedef struct q36_mutable_bytes_t {
    uint8_t *data;
    size_t capacity_bytes;
    size_t size_bytes;
} q36_mutable_bytes_t;

typedef struct q36_token_buffer_t {
    uint32_t *tokens;
    size_t capacity_tokens;
    size_t count_tokens;
} q36_token_buffer_t;

typedef struct q36_diagnostic_t {
    q36_status_t status;
    q36_stage_t stage;
    int32_t system_code;
    uint64_t required_bytes;
    uint64_t available_bytes;
    uint32_t requested_tokens;
    uint32_t effective_tokens;
    char message[256];
} q36_diagnostic_t;

#define Q36_CAPABILITY_METAL_4 (UINT64_C(1) << 0)
#define Q36_CAPABILITY_METAL_TENSOR (UINT64_C(1) << 1)
#define Q36_CAPABILITY_ARGUMENT_BUFFERS (UINT64_C(1) << 2)
#define Q36_CAPABILITY_SHARED_STORAGE (UINT64_C(1) << 3)

typedef struct q36_support_report_t {
    uint64_t required_capabilities;
    uint64_t available_capabilities;
    uint64_t physical_memory_bytes;
    uint64_t maximum_buffer_bytes;
    uint64_t maximum_threadgroup_memory_bytes;
    uint32_t macos_major;
    uint32_t macos_minor;
    uint32_t macos_patch;
    bool supported;
    char device_name[128];
} q36_support_report_t;

typedef struct q36_model_config_t {
    /* Accessible NUL-terminated UTF-8, absolute or caller-resolved, never CWD-relative. */
    const char *release_directory;
    uint64_t memory_budget_bytes;
} q36_model_config_t;

typedef enum q36_vision_mode_t {
    Q36_VISION_DISABLED = 0,
    Q36_VISION_ENABLED
} q36_vision_mode_t;

typedef struct q36_sequence_config_t {
    uint32_t context_capacity_tokens;
    q36_vision_mode_t vision_mode;
} q36_sequence_config_t;

typedef struct q36_plan_request_t {
    const q36_model_config_t *model;
    const q36_sequence_config_t *sequence;
} q36_plan_request_t;

typedef enum q36_execution_regime_t {
    Q36_EXECUTION_CONSTRAINED = 0,
    Q36_EXECUTION_RESIDENT
} q36_execution_regime_t;

typedef struct q36_resource_plan_t {
    uint64_t budget_bytes;
    uint64_t accounted_allocation_bytes;
    uint64_t opaque_runtime_reserve_bytes;
    uint64_t committed_budget_bytes;
    uint64_t unused_budget_bytes;
    uint64_t language_fixed_bytes;
    uint64_t sequence_state_bytes;
    uint64_t q4_kv_bytes;
    uint64_t attention_scratch_bytes;
    uint64_t text_workspace_bytes;
    uint64_t projector_resident_bytes;
    uint64_t vision_workspace_bytes;
    uint64_t expert_metadata_bytes;
    uint64_t routed_expert_bytes;
    uint64_t expert_slot_bytes;
    uint64_t host_available_bytes_at_admission;
    uint32_t requested_context_tokens;
    uint32_t effective_context_tokens;
    uint32_t routed_expert_slots;
    uint32_t maximum_routed_expert_slots;
    uint32_t maximum_visual_tokens_per_image;
    q36_execution_regime_t execution_regime;
} q36_resource_plan_t;

typedef struct q36_identity_t {
    q36_bytes_t library_build_id;
    q36_bytes_t release_manifest_sha256;
    q36_bytes_t language_sha256;
    q36_bytes_t projector_sha256;
    q36_bytes_t language_revision;
    q36_bytes_t source_model_revision;
} q36_identity_t;

typedef struct q36_runtime_metrics_t {
    uint64_t accounted_allocation_bytes;
    uint64_t current_physical_footprint_bytes;
    uint64_t peak_physical_footprint_bytes;
    uint64_t swapins_delta_pages;
    uint64_t swapouts_delta_pages;
    uint64_t pageouts_delta_pages;
    uint64_t throttled_delta_pages;
    uint32_t physical_position_tokens;
    uint32_t logical_rope_position;
    uint32_t routed_expert_slots;
    uint32_t routed_expert_slots_used;
    uint32_t last_image_visual_tokens;
    uint32_t visual_tokens_in_context;
} q36_runtime_metrics_t;

typedef enum q36_pixel_format_t {
    Q36_PIXEL_FORMAT_RGB8_SRGB = 0
} q36_pixel_format_t;

typedef struct q36_image_t {
    const uint8_t *pixels;
    size_t size_bytes;
    size_t row_stride_bytes;
    uint32_t width_pixels;
    uint32_t height_pixels;
    q36_pixel_format_t pixel_format;
} q36_image_t;

typedef enum q36_role_t {
    Q36_ROLE_SYSTEM = 0,
    Q36_ROLE_USER,
    Q36_ROLE_ASSISTANT,
    Q36_ROLE_TOOL
} q36_role_t;

typedef struct q36_tool_definition_t {
    q36_bytes_t name_utf8;
    q36_bytes_t description_utf8;
    q36_bytes_t parameters_json_utf8;
} q36_tool_definition_t;

typedef struct q36_tool_call_t {
    q36_bytes_t id_utf8;
    q36_bytes_t name_utf8;
    q36_bytes_t arguments_json_utf8;
} q36_tool_call_t;

typedef struct q36_message_t {
    q36_role_t role;
    q36_bytes_t content_utf8;
    const q36_image_t *images;
    size_t image_count;
    const q36_tool_call_t *tool_calls;
    size_t tool_call_count;
    q36_bytes_t tool_call_id_utf8;
    q36_bytes_t tool_name_utf8;
} q36_message_t;

typedef struct q36_conversation_t {
    const q36_tool_definition_t *tools;
    size_t tool_count;
    const q36_message_t *messages;
    size_t message_count;
} q36_conversation_t;

typedef enum q36_thinking_mode_t {
    Q36_THINKING_MODEL_DEFAULT = 0,
    Q36_THINKING_ENABLED,
    Q36_THINKING_DISABLED
} q36_thinking_mode_t;

typedef enum q36_seed_mode_t {
    Q36_SEED_RANDOM = 0,
    Q36_SEED_FIXED
} q36_seed_mode_t;

typedef struct q36_generation_config_t {
    uint32_t maximum_output_tokens;
    float temperature;
    uint32_t top_k;
    float top_p;
    q36_seed_mode_t seed_mode;
    uint64_t seed;
    q36_thinking_mode_t thinking_mode;
    const uint32_t *stop_tokens;
    size_t stop_token_count;
    const q36_bytes_t *stop_strings_utf8;
    size_t stop_string_count;
    /* -1 is unlimited; zero enters final output without sampled reasoning. */
    int64_t reasoning_budget_tokens;
    /* Optional, borrowed, valid UTF-8; unavailable with an unlimited budget. */
    q36_bytes_t reasoning_transition_message_utf8;
} q36_generation_config_t;

typedef enum q36_stream_phase_t {
    Q36_STREAM_PHASE_REASONING = 0,
    Q36_STREAM_PHASE_FINAL,
    Q36_STREAM_PHASE_CONTROL
} q36_stream_phase_t;

typedef struct q36_stream_event_t {
    uint32_t token;
    q36_bytes_t utf8;
    q36_stream_phase_t phase;
} q36_stream_event_t;

typedef void (*q36_stream_callback_t)(const q36_stream_event_t *event,
                                      void *context);

typedef enum q36_finish_reason_t {
    Q36_FINISH_EOS = 0,
    Q36_FINISH_STOP_TOKEN,
    Q36_FINISH_STOP_STRING,
    Q36_FINISH_MAXIMUM_TOKENS,
    Q36_FINISH_CANCELLED
} q36_finish_reason_t;

typedef struct q36_generation_result_t {
    q36_finish_reason_t finish_reason;
    uint32_t input_tokens;
    uint32_t generated_tokens;
    uint32_t final_position;
    bool replaced_invalid_final_utf8;
    /* Delivered generated-token events, partitioning generated_tokens. */
    uint32_t reasoning_tokens;
    uint32_t final_answer_tokens;
    uint32_t control_tokens;
    /* Extra input tokens inserted after sampled reasoning; zero-budget prefix is input_tokens. */
    uint32_t injected_transition_tokens;
    bool final_phase_entered;
} q36_generation_result_t;

typedef struct q36_generation_request_t {
    const q36_generation_config_t *config;
    q36_stream_callback_t callback;
    void *callback_context;
} q36_generation_request_t;

typedef struct q36_sequence_creation_t {
    q36_sequence_t *sequence;
    q36_resource_plan_t plan;
} q36_sequence_creation_t;

q36_generation_config_t q36_generation_config_default(void);
const char *q36_status_name(q36_status_t status);
q36_status_t q36_support_query(q36_support_report_t *report,
                               q36_diagnostic_t *diagnostic);

q36_status_t q36_model_create(const q36_model_config_t *config,
                              q36_model_t **model,
                              q36_diagnostic_t *diagnostic);
q36_status_t q36_model_identity(const q36_model_t *model,
                                q36_identity_t *identity);
q36_status_t q36_resource_plan(const q36_plan_request_t *request,
                               q36_resource_plan_t *plan,
                               q36_diagnostic_t *diagnostic);
q36_status_t q36_tokenizer_encode(const q36_model_t *model,
                                  q36_bytes_t utf8,
                                  q36_token_buffer_t *output,
                                  q36_diagnostic_t *diagnostic);
q36_status_t q36_token_piece(const q36_model_t *model,
                             uint32_t token,
                             q36_mutable_bytes_t *output,
                             q36_diagnostic_t *diagnostic);
q36_status_t q36_model_destroy(q36_model_t *model,
                               q36_diagnostic_t *diagnostic);

q36_status_t q36_sequence_create(q36_model_t *model,
                                 const q36_sequence_config_t *config,
                                 q36_sequence_creation_t *creation,
                                 q36_diagnostic_t *diagnostic);
q36_status_t q36_sequence_restore_tokens(q36_sequence_t *sequence,
                                         const uint32_t *tokens,
                                         size_t token_count,
                                         q36_diagnostic_t *diagnostic);
q36_status_t q36_sequence_restore_chat(q36_sequence_t *sequence,
                                       const q36_conversation_t *conversation,
                                       q36_diagnostic_t *diagnostic);
q36_status_t q36_sequence_append(q36_sequence_t *sequence,
                                 const q36_message_t *message,
                                 q36_diagnostic_t *diagnostic);
q36_status_t q36_sequence_generate(q36_sequence_t *sequence,
                                   const q36_generation_request_t *request,
                                   q36_generation_result_t *result,
                                   q36_diagnostic_t *diagnostic);
q36_status_t q36_sequence_tool_call_count(const q36_sequence_t *sequence,
                                          size_t *count);
q36_status_t q36_sequence_tool_call(const q36_sequence_t *sequence,
                                    size_t index,
                                    q36_tool_call_t *tool_call);
q36_status_t q36_sequence_metrics(const q36_sequence_t *sequence,
                                  q36_runtime_metrics_t *metrics);
q36_status_t q36_sequence_reset(q36_sequence_t *sequence);
q36_status_t q36_sequence_cancel(q36_sequence_t *sequence);
q36_status_t q36_sequence_destroy(q36_sequence_t *sequence,
                                  q36_diagnostic_t *diagnostic);

#ifdef __cplusplus
}
#endif

#endif

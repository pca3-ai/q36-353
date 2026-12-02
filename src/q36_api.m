#include "q36_internal.h"
#include "q36_vision_internal.h"

#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <sched.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    Q36_SEQUENCE_READY = 0U,
    Q36_SEQUENCE_FAILED = 1U,
    Q36_SEQUENCE_RESTORE_TOKENS = 2U,
    Q36_SEQUENCE_RESTORE_CHAT = 3U,
    Q36_SEQUENCE_APPEND = 4U,
    Q36_SEQUENCE_GENERATE = 5U,
    Q36_SEQUENCE_RESETTING = 6U,
    Q36_SEQUENCE_KIND_MASK = 0xffU,
    Q36_REPLAY_CHUNK = 512U,
    Q36_VOCABULARY_SIZE = 248320U,
    Q36_INPUT_MODE_EMPTY = 0U,
    Q36_INPUT_MODE_RAW = 1U,
    Q36_INPUT_MODE_CHAT = 2U,
    Q36_GENERATION_CLOSED = 0U,
    Q36_GENERATION_OPEN = 1U,
    Q36_GENERATION_EOS_NEWLINE_PENDING = 2U,
    Q36_REASONING_CLOSE_TOKEN = 248069U,
    Q36_REASONING_CONTROL_NEWLINES = 2U
};

static const unsigned Q36_SEQUENCE_CANCEL_BIT = UINT32_C(0x80000000);
static const unsigned Q36_SEQUENCE_CANCEL_DELIVERED_BIT = UINT32_C(0x40000000);

#ifdef Q36_GATE2_TESTING
extern void q36_gate2_test_checkpoint(unsigned checkpoint);
extern q36_status q36_gate2_test_validation_status(q36_status status);
static void gate2_test_checkpoint(unsigned checkpoint) { q36_gate2_test_checkpoint(checkpoint); }
static q36_status gate2_test_validation_status(q36_status status) {
    return q36_gate2_test_validation_status(status);
}
#else
static void gate2_test_checkpoint(unsigned checkpoint) { (void)checkpoint; }
static q36_status gate2_test_validation_status(q36_status status) { return status; }
#endif

#ifdef Q36_GATE4_TESTING
extern void q36_gate4_test_checkpoint(unsigned checkpoint);
static void gate4_test_checkpoint(unsigned checkpoint) { q36_gate4_test_checkpoint(checkpoint); }
#else
static void gate4_test_checkpoint(unsigned checkpoint) { (void)checkpoint; }
#endif

#ifdef Q36_GATE3_TESTING
extern void q36_gate3_test_checkpoint(unsigned checkpoint);
extern uint32_t q36_gate3_test_token(uint32_t sampled_token, uint32_t eos_token);
static void gate3_test_checkpoint(unsigned checkpoint) { q36_gate3_test_checkpoint(checkpoint); }
static uint32_t gate3_test_token(uint32_t sampled_token, uint32_t eos_token) {
    return q36_gate3_test_token(sampled_token, eos_token);
}
#else
static void gate3_test_checkpoint(unsigned checkpoint) { (void)checkpoint; }
static uint32_t gate3_test_token(uint32_t sampled_token, uint32_t eos_token) {
    (void)eos_token;
    return sampled_token;
}
#endif

#ifdef Q36_REASONING_TESTING
extern q36_status q36_reasoning_test_checkpoint(unsigned checkpoint,
                                                 q36_sequence_t *sequence);
static q36_status reasoning_test_checkpoint(unsigned checkpoint, q36_sequence_t *sequence) {
    return q36_reasoning_test_checkpoint(checkpoint, sequence);
}
#else
static q36_status reasoning_test_checkpoint(unsigned checkpoint, q36_sequence_t *sequence) {
    (void)checkpoint;
    (void)sequence;
    return Q36_OK;
}
#endif

static void api_diagnostic_clear(q36_diagnostic_t *diagnostic) {
    if (diagnostic != NULL) memset(diagnostic, 0, sizeof(*diagnostic));
}

static q36_status_t api_failure(q36_diagnostic_t *diagnostic,
                                q36_status_t status,
                                q36_stage_t stage,
                                const char *message) {
    if (diagnostic != NULL) {
        memset(diagnostic, 0, sizeof(*diagnostic));
        diagnostic->status = status;
        diagnostic->stage = stage;
        (void)snprintf(diagnostic->message, sizeof(diagnostic->message), "%s", message);
    }
    return status;
}

static q36_status_t map_engine_status(q36_status status, q36_stage_t stage,
                                      q36_diagnostic_t *diagnostic) {
    switch (status) {
        case Q36_OK: return Q36_STATUS_OK;
        case Q36_ERR_ARGUMENT:
            return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, stage, "invalid operation input");
        case Q36_ERR_IO:
            return api_failure(diagnostic, Q36_STATUS_IO, stage, "inference I/O or device failure");
        case Q36_ERR_FORMAT:
            return api_failure(diagnostic, Q36_STATUS_ARTIFACT_MISMATCH, stage, "artifact schema or digest mismatch");
        case Q36_ERR_RANGE:
            return api_failure(diagnostic, Q36_STATUS_CONTEXT_LIMIT, stage, "operation exceeds admitted context");
        case Q36_ERR_MEMORY:
            return api_failure(diagnostic, Q36_STATUS_OUT_OF_MEMORY, stage, "planned allocation failed");
        case Q36_ERR_UNSUPPORTED:
            return api_failure(diagnostic, Q36_STATUS_UNSUPPORTED_INPUT, stage, "unsupported operation input");
        case Q36_ERR_CANCELLED:
            return api_failure(diagnostic, Q36_STATUS_CANCELLED, stage, "operation cancelled");
        case Q36_ERR_BUSY:
            return api_failure(diagnostic, Q36_STATUS_BUSY, stage, "operation already active");
    }
    return api_failure(diagnostic, Q36_STATUS_INTERNAL, stage, "internal inference failure");
}

static bool valid_utf8(q36_bytes_t bytes) {
    if (bytes.size_bytes != 0U && bytes.data == NULL) return false;
    for (size_t i = 0U; i < bytes.size_bytes;) {
        const uint8_t first = bytes.data[i++];
        if (first < 0x80U) continue;
        uint32_t codepoint = 0U;
        size_t continuation = 0U;
        if (first >= 0xc2U && first <= 0xdfU) { codepoint = first & 0x1fU; continuation = 1U; }
        else if (first >= 0xe0U && first <= 0xefU) { codepoint = first & 0x0fU; continuation = 2U; }
        else if (first >= 0xf0U && first <= 0xf4U) { codepoint = first & 0x07U; continuation = 3U; }
        else return false;
        if (continuation > bytes.size_bytes - i) return false;
        for (size_t j = 0U; j < continuation; ++j) {
            const uint8_t next = bytes.data[i++];
            if ((next & 0xc0U) != 0x80U) return false;
            codepoint = (codepoint << 6U) | (next & 0x3fU);
        }
        if ((continuation == 2U && codepoint < 0x800U) ||
            (continuation == 3U && codepoint < 0x10000U) ||
            (codepoint >= 0xd800U && codepoint <= 0xdfffU) || codepoint > 0x10ffffU) return false;
    }
    return true;
}

typedef struct q36_byte_builder {
    uint8_t *data;
    size_t size;
    size_t capacity;
} q36_byte_builder;

static bool builder_reserve(q36_byte_builder *builder, size_t addition) {
    if (addition > SIZE_MAX - builder->size) return false;
    const size_t required = builder->size + addition;
    return required <= builder->capacity && required <= Q36_MAX_TEXT_INPUT_BYTES;
}

static uint8_t *sequence_chat_workspace(q36_sequence_t *sequence) {
    return sequence->operation_workspace;
}

static uint32_t *sequence_token_workspace(q36_sequence_t *sequence) {
    return (uint32_t *)(void *)(sequence->operation_workspace + Q36_MAX_TEXT_INPUT_BYTES);
}

static bool builder_append(q36_byte_builder *builder, const void *data, size_t size) {
    if (!builder_reserve(builder, size)) return false;
    if (size != 0U) memcpy(builder->data + builder->size, data, size);
    builder->size += size;
    return true;
}

static bool builder_cstring(q36_byte_builder *builder, const char *text) {
    return builder_append(builder, text, strlen(text));
}

static q36_bytes_t trim_ascii(q36_bytes_t bytes) {
    size_t begin = 0U, end = bytes.size_bytes;
    while (begin < end && (bytes.data[begin] == ' ' || bytes.data[begin] == '\t' ||
           bytes.data[begin] == '\r' || bytes.data[begin] == '\n')) ++begin;
    while (end > begin && (bytes.data[end - 1U] == ' ' || bytes.data[end - 1U] == '\t' ||
           bytes.data[end - 1U] == '\r' || bytes.data[end - 1U] == '\n')) --end;
    const q36_bytes_t result = { bytes.data == NULL ? NULL : bytes.data + begin, end - begin };
    return result;
}

static void assistant_content_parts(q36_bytes_t content,
                                    q36_bytes_t *reasoning,
                                    q36_bytes_t *visible) {
    static const char open_think[] = "<think>";
    static const char close_think[] = "</think>";
    size_t close = SIZE_MAX;
    for (size_t i = 0U; i + sizeof(close_think) - 1U <= content.size_bytes; ++i)
        if (memcmp(content.data + i, close_think, sizeof(close_think) - 1U) == 0)
            close = i;
    if (close == SIZE_MAX) {
        *reasoning = (q36_bytes_t){NULL, 0U};
        *visible = content;
        return;
    }
    size_t reasoning_begin = 0U;
    for (size_t i = 0U; i + sizeof(open_think) - 1U <= close; ++i)
        if (memcmp(content.data + i, open_think, sizeof(open_think) - 1U) == 0)
            reasoning_begin = i + sizeof(open_think) - 1U;
    while (reasoning_begin < close && content.data[reasoning_begin] == '\n') ++reasoning_begin;
    size_t reasoning_end = close;
    while (reasoning_end > reasoning_begin && content.data[reasoning_end - 1U] == '\n')
        --reasoning_end;
    *reasoning = (q36_bytes_t){ content.data + reasoning_begin,
                               reasoning_end - reasoning_begin };
    size_t after = close + sizeof(close_think) - 1U;
    while (after < content.size_bytes && content.data[after] == '\n') ++after;
    *visible = (q36_bytes_t){ content.data + after, content.size_bytes - after };
}

static bool builder_json_string(q36_byte_builder *builder, q36_bytes_t text) {
    static const char hex[] = "0123456789abcdef";
    if (!builder_cstring(builder, "\"")) return false;
    for (size_t i = 0U; i < text.size_bytes; ++i) {
        const uint8_t byte = text.data[i];
        const char *escape = NULL;
        if (byte == '\"') escape = "\\\"";
        else if (byte == '\\') escape = "\\\\";
        else if (byte == '\b') escape = "\\b";
        else if (byte == '\f') escape = "\\f";
        else if (byte == '\n') escape = "\\n";
        else if (byte == '\r') escape = "\\r";
        else if (byte == '\t') escape = "\\t";
        if (escape != NULL) {
            if (!builder_cstring(builder, escape)) return false;
        } else if (byte < 0x20U) {
            const char encoded[6] = {'\\', 'u', '0', '0', hex[byte >> 4U], hex[byte & 15U]};
            if (!builder_append(builder, encoded, sizeof(encoded))) return false;
        } else if (!builder_append(builder, &byte, 1U)) return false;
    }
    return builder_cstring(builder, "\"");
}

static bool builder_canonical_json(q36_byte_builder *builder, q36_bytes_t json) {
    bool string = false, escaped = false;
    for (size_t i = 0U; i < json.size_bytes; ++i) {
        const uint8_t byte = json.data[i];
        if (string) {
            if (!builder_append(builder, &byte, 1U)) return false;
            if (!escaped && byte == '"') string = false;
            if (!escaped && byte == '\\') escaped = true; else escaped = false;
            continue;
        }
        if (byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n') continue;
        if (!builder_append(builder, &byte, 1U)) return false;
        if (byte == '"') string = true;
        if ((byte == ':' || byte == ',') && !builder_cstring(builder, " ")) return false;
    }
    return true;
}

static bool absolute_directory(const char *path, size_t *length) {
    if (path == NULL || path[0] != '/') return false;
    const size_t count = strnlen(path, Q36_RELEASE_DIRECTORY_CAPACITY);
    if (count == 0U || count >= Q36_RELEASE_DIRECTORY_CAPACITY) return false;
    *length = count;
    return true;
}

static bool descriptor_path(int descriptor, char output[64]) {
    const int written = snprintf(output, 64U, "/dev/fd/%d", descriptor);
    return descriptor >= 0 && written > 0 && written < 64;
}

static q36_status_t sequence_begin(q36_sequence_t *sequence, unsigned kind,
                                   q36_diagnostic_t *diagnostic) {
    if (sequence == NULL) return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT,
                                             Q36_STAGE_NONE, "sequence is required");
    unsigned expected = Q36_SEQUENCE_READY;
    if (atomic_compare_exchange_strong(&sequence->operation_control, &expected, kind)) {
        api_diagnostic_clear(diagnostic);
        return Q36_STATUS_OK;
    }
    if ((expected & Q36_SEQUENCE_KIND_MASK) == Q36_SEQUENCE_FAILED)
        return api_failure(diagnostic, Q36_STATUS_INVALID_STATE, Q36_STAGE_NONE,
                           "sequence requires reset");
    return api_failure(diagnostic, Q36_STATUS_BUSY, Q36_STAGE_NONE,
                       "a sequence operation is already active");
}

static bool sequence_cancelled(const q36_sequence_t *sequence) {
    return (atomic_load(&sequence->operation_control) & Q36_SEQUENCE_CANCEL_BIT) != 0U;
}

typedef enum q36_terminal_winner {
    Q36_TERMINAL_COMPLETION = 0,
    Q36_TERMINAL_CANCELLATION,
    Q36_TERMINAL_INCONSISTENT
} q36_terminal_winner;

static void sequence_clear_text_state(q36_sequence_t *sequence) {
    sequence->input_mode = Q36_INPUT_MODE_EMPTY;
    sequence->last_chat_role = 0U;
    sequence->generation_state = Q36_GENERATION_CLOSED;
    sequence->generation_phase = (uint8_t)Q36_STREAM_PHASE_FINAL;
    sequence->generation_control_newlines = 0U;
    sequence->generation_reasoning_sampled = 0U;
    sequence->output_capture_overflow = false;
    sequence->output_capture_size = 0U;
    sequence->tool_arena_size = 0U;
    sequence->tool_call_count = 0U;
}

static q36_terminal_winner sequence_terminal(q36_sequence_t *sequence, unsigned kind,
                                             unsigned target) {
    gate2_test_checkpoint(3U);
    unsigned expected = kind;
    if (atomic_compare_exchange_strong(&sequence->operation_control, &expected, target)) {
        gate2_test_checkpoint(4U);
        return Q36_TERMINAL_COMPLETION;
    }
    if ((expected & Q36_SEQUENCE_KIND_MASK) != kind ||
        (expected & Q36_SEQUENCE_CANCEL_BIT) == 0U) return Q36_TERMINAL_INCONSISTENT;
    while ((atomic_load(&sequence->operation_control) & Q36_SEQUENCE_CANCEL_DELIVERED_BIT) == 0U)
        (void)sched_yield();
    gate2_test_checkpoint(5U);
    expected = atomic_load(&sequence->operation_control);
    if ((expected & Q36_SEQUENCE_KIND_MASK) != kind ||
        (expected & (Q36_SEQUENCE_CANCEL_BIT | Q36_SEQUENCE_CANCEL_DELIVERED_BIT)) !=
            (Q36_SEQUENCE_CANCEL_BIT | Q36_SEQUENCE_CANCEL_DELIVERED_BIT) ||
        !atomic_compare_exchange_strong(&sequence->operation_control, &expected, target))
        return Q36_TERMINAL_INCONSISTENT;
    q36_model_clear_cancel_internal(sequence->engine);
    return Q36_TERMINAL_CANCELLATION;
}

static q36_status_t restore_terminal(q36_sequence_t *sequence, unsigned kind,
                                     bool mutation_started, q36_status status,
                                     q36_stage_t stage, q36_diagnostic_t *diagnostic) {
    const q36_terminal_winner winner = sequence_terminal(sequence, kind, Q36_SEQUENCE_READY);
    if (winner == Q36_TERMINAL_INCONSISTENT)
        return api_failure(diagnostic, Q36_STATUS_INTERNAL, stage,
                           "operation terminal state is inconsistent");
    const bool cancelled = status == Q36_ERR_CANCELLED || winner == Q36_TERMINAL_CANCELLATION;
    if (mutation_started && (status != Q36_OK || cancelled)) {
        const q36_status reset_status = q36_model_reset(sequence->engine);
        sequence->last_image_visual_tokens = 0U;
        sequence->visual_tokens_in_context = 0U;
        sequence_clear_text_state(sequence);
        if (reset_status != Q36_OK) {
            unsigned expected = Q36_SEQUENCE_READY;
            (void)atomic_compare_exchange_strong(&sequence->operation_control, &expected,
                                                 Q36_SEQUENCE_FAILED);
            return map_engine_status(reset_status, stage, diagnostic);
        }
    }
    if (status != Q36_OK && status != Q36_ERR_CANCELLED)
        return map_engine_status(status, stage, diagnostic);
    if (cancelled)
        return api_failure(diagnostic, Q36_STATUS_CANCELLED, stage, "operation cancelled");
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

static q36_status_t validation_terminal(q36_sequence_t *sequence, unsigned kind,
                                        q36_status validation_status, q36_stage_t stage,
                                        q36_diagnostic_t *diagnostic) {
    validation_status = gate2_test_validation_status(validation_status);
    const q36_terminal_winner winner = sequence_terminal(sequence, kind, Q36_SEQUENCE_READY);
    if (winner == Q36_TERMINAL_INCONSISTENT)
        return api_failure(diagnostic, Q36_STATUS_INTERNAL, stage,
                           "validation terminal state is inconsistent");
    if (validation_status == Q36_ERR_IO || validation_status == Q36_ERR_FORMAT ||
        validation_status == Q36_ERR_MEMORY)
        return map_engine_status(validation_status, stage, diagnostic);
    if (winner == Q36_TERMINAL_CANCELLATION)
        return api_failure(diagnostic, Q36_STATUS_CANCELLED, stage, "operation cancelled");
    return map_engine_status(validation_status, stage, diagnostic);
}

q36_generation_config_t q36_generation_config_default(void) {
    q36_generation_config_t config = {0};
    config.temperature = 1.0F;
    config.top_k = 20U;
    config.top_p = 0.95F;
    config.seed_mode = Q36_SEED_RANDOM;
    config.thinking_mode = Q36_THINKING_MODEL_DEFAULT;
    config.reasoning_budget_tokens = Q36_REASONING_BUDGET_UNLIMITED;
    return config;
}

q36_status_t q36_model_create(const q36_model_config_t *config,
                              q36_model_t **output,
                              q36_diagnostic_t *diagnostic) {
    if (output != NULL) *output = NULL;
    size_t directory_length = 0U;
    if (config == NULL || output == NULL || config->memory_budget_bytes < sizeof(q36_model_t) ||
        !absolute_directory(config->release_directory, &directory_length))
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_INITIALIZATION,
                           "an absolute release directory and nonzero byte budget are required");
    q36_support_report_t support = {0};
    q36_status_t status = q36_support_query(&support, diagnostic);
    if (status != Q36_STATUS_OK) return status;
    if (!support.supported)
        return api_failure(diagnostic, Q36_STATUS_UNSUPPORTED_DEVICE, Q36_STAGE_DEVICE,
                           "the selected Metal device is unsupported");
    q36_model_t *model = calloc(1U, sizeof(*model));
    if (model == NULL)
        return api_failure(diagnostic, Q36_STATUS_OUT_OF_MEMORY, Q36_STAGE_INITIALIZATION,
                           "model metadata allocation failed");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        free(model);
        return api_failure(diagnostic, Q36_STATUS_UNSUPPORTED_DEVICE, Q36_STAGE_DEVICE,
                           "Metal device is unavailable");
    }
    memcpy(model->release_directory, config->release_directory, directory_length + 1U);
    model->memory_budget_bytes = config->memory_budget_bytes;
    model->metal_device = device;
    status = q36_release_verify(model->release_directory, &model->release, diagnostic);
    if (status != Q36_STATUS_OK) {
        [device release];
        free(model);
        return status;
    }
    char language[64];
    if (!descriptor_path(model->release.artifact_fds[0], language)) {
        q36_release_close(&model->release);
        [device release];
        free(model);
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_INITIALIZATION,
                           "release artifact path exceeds the supported bound");
    }
    const q36_status tokenizer_status = q36_tokenizer_open_internal(language, &model->tokenizer);
    if (tokenizer_status != Q36_OK) {
        q36_release_close(&model->release);
        [device release];
        free(model);
        return map_engine_status(tokenizer_status, Q36_STAGE_INITIALIZATION, diagnostic);
    }
    *output = model;
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

q36_status_t q36_model_identity(const q36_model_t *model, q36_identity_t *identity) {
    if (model == NULL || identity == NULL) return Q36_STATUS_INVALID_ARGUMENT;
    identity->library_build_id = (q36_bytes_t){
        (const uint8_t *)q36_release_build_id, strlen(q36_release_build_id) };
    identity->release_manifest_sha256 = (q36_bytes_t){ q36_release_manifest_sha256, 32U };
    identity->language_sha256 = (q36_bytes_t){ q36_release_language_sha256, 32U };
    identity->projector_sha256 = (q36_bytes_t){ q36_release_projector_sha256, 32U };
    identity->language_revision = (q36_bytes_t){
        (const uint8_t *)q36_release_language_revision,
        strlen(q36_release_language_revision) };
    identity->source_model_revision = (q36_bytes_t){
        (const uint8_t *)q36_release_source_revision,
        strlen(q36_release_source_revision) };
    return Q36_STATUS_OK;
}

q36_status_t q36_model_destroy(q36_model_t *model, q36_diagnostic_t *diagnostic) {
    if (model == NULL)
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_NONE,
                           "model is required");
    if (model->sequence != NULL)
        return api_failure(diagnostic, Q36_STATUS_INVALID_STATE, Q36_STAGE_NONE,
                           "destroy the live sequence first");
    q36_tokenizer_close_internal(model->tokenizer);
    q36_release_close(&model->release);
    [(id<MTLDevice>)model->metal_device release];
    free(model);
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

q36_status_t q36_tokenizer_encode(const q36_model_t *model,
                                  q36_bytes_t utf8,
                                  q36_token_buffer_t *output,
                                  q36_diagnostic_t *diagnostic) {
    if (model == NULL || output == NULL ||
        (output->capacity_tokens != 0U && output->tokens == NULL))
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_TOKENIZER,
                           "model and a valid token output descriptor are required");
    if (utf8.size_bytes > Q36_MAX_TEXT_INPUT_BYTES || output->capacity_tokens > UINT32_MAX)
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_TOKENIZER,
                           "tokenizer input or capacity exceeds the supported bound");
    if (!valid_utf8(utf8))
        return api_failure(diagnostic, Q36_STATUS_INVALID_UTF8, Q36_STAGE_TOKENIZER,
                           "tokenizer input is not valid UTF-8");
    uint32_t required = 0U;
    q36_status status = q36_tokenizer_encode_internal(model->tokenizer, utf8.data,
                                                      utf8.size_bytes, NULL, 0U, &required);
    if (status != Q36_OK && status != Q36_ERR_RANGE)
        return map_engine_status(status, Q36_STAGE_TOKENIZER, diagnostic);
    if ((size_t)required > output->capacity_tokens) {
        output->count_tokens = required;
        return api_failure(diagnostic, Q36_STATUS_BUFFER_TOO_SMALL, Q36_STAGE_TOKENIZER,
                           "token output buffer is too small");
    }
    status = q36_tokenizer_encode_internal(model->tokenizer, utf8.data, utf8.size_bytes,
                                           output->tokens, required, &required);
    if (status != Q36_OK) return map_engine_status(status, Q36_STAGE_TOKENIZER, diagnostic);
    output->count_tokens = required;
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

q36_status_t q36_token_piece(const q36_model_t *model,
                             uint32_t token,
                             q36_mutable_bytes_t *output,
                             q36_diagnostic_t *diagnostic) {
    if (model == NULL || output == NULL ||
        (output->capacity_bytes != 0U && output->data == NULL) ||
        output->capacity_bytes > UINT32_MAX)
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_TOKENIZER,
                           "model and a valid byte output descriptor are required");
    uint32_t required = 0U;
    q36_status status = q36_tokenizer_piece_internal(model->tokenizer, token, NULL, 0U, &required);
    if (status != Q36_OK && status != Q36_ERR_RANGE)
        return map_engine_status(status, Q36_STAGE_TOKENIZER, diagnostic);
    if ((size_t)required > output->capacity_bytes) {
        output->size_bytes = required;
        return api_failure(diagnostic, Q36_STATUS_BUFFER_TOO_SMALL, Q36_STAGE_TOKENIZER,
                           "token-piece output buffer is too small");
    }
    status = q36_tokenizer_piece_internal(model->tokenizer, token, output->data, required, &required);
    if (status != Q36_OK) return map_engine_status(status, Q36_STAGE_TOKENIZER, diagnostic);
    output->size_bytes = required;
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

q36_status_t q36_sequence_create(q36_model_t *model,
                                 const q36_sequence_config_t *config,
                                 q36_sequence_creation_t *creation,
                                 q36_diagnostic_t *diagnostic) {
    if (model == NULL || config == NULL || creation == NULL)
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_INITIALIZATION,
                           "model, sequence config, and creation output are required");
    if (model->sequence != NULL)
        return api_failure(diagnostic, Q36_STATUS_BUSY, Q36_STAGE_INITIALIZATION,
                           "the model already owns a sequence");
    const q36_model_config_t model_config = { model->release_directory, model->memory_budget_bytes };
    const q36_plan_request_t request = { &model_config, config };
    q36_resource_plan_t plan = {0};
    q36_status_t public_status = q36_resource_plan(&request, &plan, diagnostic);
    if (public_status != Q36_STATUS_OK) return public_status;
    char language[64];
    char projector[64];
    char metal[64];
    if (!descriptor_path(model->release.artifact_fds[0], language) ||
        !descriptor_path(model->release.artifact_fds[1], projector) ||
        !descriptor_path(model->release.artifact_fds[2], metal))
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_INITIALIZATION,
                           "release artifact path exceeds the supported bound");
    q36_sequence_t *sequence = calloc(1U, sizeof(*sequence));
    if (sequence == NULL)
        return api_failure(diagnostic, Q36_STATUS_OUT_OF_MEMORY, Q36_STAGE_INITIALIZATION,
                           "sequence metadata allocation failed");
    sequence->operation_workspace = malloc(Q36_SEQUENCE_OPERATION_WORKSPACE_BYTES);
    if (sequence->operation_workspace == NULL) {
        free(sequence);
        return api_failure(diagnostic, Q36_STATUS_OUT_OF_MEMORY, Q36_STAGE_INITIALIZATION,
                           "planned sequence operation workspace allocation failed");
    }
    q36_status internal = q36_model_open_bytes_trusted_internal(language, metal,
                                                        model->memory_budget_bytes,
                                                        config->context_capacity_tokens,
                                                        config->vision_mode, &sequence->engine);
    if (internal == Q36_OK)
        internal = q36_model_bind_tokenizer_internal(sequence->engine, model->tokenizer);
    if (internal == Q36_OK && config->vision_mode == Q36_VISION_ENABLED)
        internal = q36_vision_open_trusted(projector, metal, &sequence->vision);
    if (internal != Q36_OK) {
        q36_vision_close(sequence->vision);
        q36_model_close(sequence->engine);
        free(sequence->operation_workspace);
        free(sequence);
        return map_engine_status(internal, Q36_STAGE_INITIALIZATION, diagnostic);
    }
    q36_resource_plan_t admitted = {0};
    uint32_t physical = 0U, logical = 0U, used = 0U;
    internal = q36_model_resource_plan_internal(sequence->engine, &admitted,
                                                &physical, &logical, &used);
    q36_resource_plan_t requested_plan = plan;
    q36_resource_plan_t admitted_plan = admitted;
    requested_plan.host_available_bytes_at_admission = 0U;
    admitted_plan.host_available_bytes_at_admission = 0U;
    if (internal != Q36_OK || memcmp(&requested_plan, &admitted_plan, sizeof(plan)) != 0) {
        q36_vision_close(sequence->vision);
        q36_model_close(sequence->engine);
        free(sequence->operation_workspace);
        free(sequence);
        return api_failure(diagnostic, Q36_STATUS_INTERNAL, Q36_STAGE_INITIALIZATION,
                           "admitted resources differ from the checked plan");
    }
    sequence->owner = model;
    sequence->plan = admitted;
    atomic_init(&sequence->operation_control, Q36_SEQUENCE_READY);
    model->sequence = sequence;
    creation->sequence = sequence;
    creation->plan = admitted;
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

q36_status_t q36_sequence_restore_tokens(q36_sequence_t *sequence,
                                         const uint32_t *tokens,
                                         size_t token_count,
                                         q36_diagnostic_t *diagnostic) {
    q36_status_t public_status = sequence_begin(sequence, Q36_SEQUENCE_RESTORE_TOKENS, diagnostic);
    if (public_status != Q36_STATUS_OK) return public_status;
    gate2_test_checkpoint(1U);
    if ((token_count != 0U && tokens == NULL) || token_count > sequence->plan.effective_context_tokens) {
        return validation_terminal(sequence, Q36_SEQUENCE_RESTORE_TOKENS,
                                   token_count > sequence->plan.effective_context_tokens ?
                                   Q36_ERR_RANGE : Q36_ERR_ARGUMENT,
                                   Q36_STAGE_PREFILL, diagnostic);
    }
    for (size_t i = 0U; i < token_count; ++i) if (tokens[i] >= Q36_VOCABULARY_SIZE) {
        return validation_terminal(sequence, Q36_SEQUENCE_RESTORE_TOKENS,
                                   Q36_ERR_ARGUMENT, Q36_STAGE_PREFILL, diagnostic);
    }
    if (sequence_cancelled(sequence))
        return restore_terminal(sequence, Q36_SEQUENCE_RESTORE_TOKENS, false,
                                Q36_ERR_CANCELLED, Q36_STAGE_PREFILL, diagnostic);
    q36_status status = q36_model_reset(sequence->engine);
    bool mutation_started = status == Q36_OK;
    sequence->last_image_visual_tokens = 0U;
    sequence->visual_tokens_in_context = 0U;
    uint32_t next = 0U;
    for (size_t offset = 0U; status == Q36_OK && offset < token_count;) {
        if (sequence_cancelled(sequence)) { status = Q36_ERR_CANCELLED; break; }
        const size_t remaining = token_count - offset;
        const uint32_t chunk = remaining > Q36_REPLAY_CHUNK ? Q36_REPLAY_CHUNK : (uint32_t)remaining;
        status = q36_model_prefill_tokens(sequence->engine, tokens + offset, chunk, &next);
        offset += chunk;
    }
    if (status == Q36_OK) {
        sequence->input_mode = Q36_INPUT_MODE_RAW;
        sequence->generation_state = Q36_GENERATION_CLOSED;
        sequence->generation_phase = (uint8_t)Q36_STREAM_PHASE_FINAL;
        sequence->generation_control_newlines = 0U;
        sequence->generation_reasoning_sampled = 0U;
        sequence->output_capture_size = 0U;
        sequence->tool_arena_size = 0U;
        sequence->tool_call_count = 0U;
    }
    return restore_terminal(sequence, Q36_SEQUENCE_RESTORE_TOKENS, mutation_started,
                            status, Q36_STAGE_PREFILL, diagnostic);
}

static q36_status tokenize_fragment(q36_sequence_t *sequence, const uint8_t *bytes, size_t byte_count,
                                    uint32_t **tokens, uint32_t *token_count) {
    *tokens = sequence_token_workspace(sequence);
    *token_count = 0U;
    if (byte_count > Q36_MAX_TEXT_INPUT_BYTES || (byte_count != 0U && bytes == NULL))
        return Q36_ERR_ARGUMENT;
    if (byte_count == 0U) return Q36_OK;
    q36_status status = q36_tokenizer_encode_internal(sequence->owner->tokenizer, bytes, byte_count,
                                                      NULL, 0U, token_count);
    if (status == Q36_ERR_RANGE) status = Q36_OK;
    if (status == Q36_OK && *token_count > Q36_CONTEXT_MAX_TOKENS) status = Q36_ERR_RANGE;
    if (status == Q36_OK && *token_count != 0U)
        status = q36_tokenizer_encode_internal(sequence->owner->tokenizer, bytes, byte_count,
                                               *tokens, Q36_CONTEXT_MAX_TOKENS, token_count);
    return status;
}

static q36_status count_bytes(q36_sequence_t *sequence, q36_bytes_t bytes, uint64_t *total) {
    uint32_t count = 0U;
    q36_status status = q36_tokenizer_encode_internal(sequence->owner->tokenizer, bytes.data,
                                                      bytes.size_bytes, NULL, 0U, &count);
    if (status == Q36_ERR_RANGE) status = Q36_OK;
    if (status == Q36_OK) *total += count;
    return status;
}

static bool json_whitespace(uint8_t byte) {
    return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n';
}

static int json_hex(uint8_t byte) {
    if (byte >= '0' && byte <= '9') return byte - '0';
    if (byte >= 'a' && byte <= 'f') return byte - 'a' + 10;
    if (byte >= 'A' && byte <= 'F') return byte - 'A' + 10;
    return -1;
}

static bool json_u16(q36_bytes_t json, size_t offset, uint32_t *value) {
    if (offset + 4U > json.size_bytes) return false;
    uint32_t result = 0U;
    for (size_t i = 0U; i < 4U; ++i) {
        const int digit = json_hex(json.data[offset + i]);
        if (digit < 0) return false;
        result = (result << 4U) | (uint32_t)digit;
    }
    *value = result;
    return true;
}

static size_t json_string_end(q36_bytes_t json, size_t offset) {
    if (offset >= json.size_bytes || json.data[offset++] != '"') return SIZE_MAX;
    while (offset < json.size_bytes) {
        const uint8_t byte = json.data[offset++];
        if (byte == '"') return offset;
        if (byte < 0x20U) return SIZE_MAX;
        if (byte != '\\') continue;
        if (offset >= json.size_bytes) return SIZE_MAX;
        const uint8_t escape = json.data[offset++];
        if (strchr("\"\\/bfnrt", escape) != NULL) continue;
        if (escape != 'u') return SIZE_MAX;
        uint32_t codepoint = 0U;
        if (!json_u16(json, offset, &codepoint)) return SIZE_MAX;
        offset += 4U;
        if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
            uint32_t low = 0U;
            if (offset + 6U > json.size_bytes || json.data[offset] != '\\' ||
                json.data[offset + 1U] != 'u' || !json_u16(json, offset + 2U, &low) ||
                low < 0xdc00U || low > 0xdfffU) return SIZE_MAX;
            offset += 6U;
        } else if (codepoint >= 0xdc00U && codepoint <= 0xdfffU) return SIZE_MAX;
    }
    return SIZE_MAX;
}

static size_t json_primitive_end(q36_bytes_t json, size_t offset) {
    if (offset >= json.size_bytes) return SIZE_MAX;
    if (json.data[offset] == '"') return json_string_end(json, offset);
    static const char *literals[] = {"true", "false", "null"};
    for (size_t i = 0U; i < 3U; ++i) {
        const size_t length = strlen(literals[i]);
        if (offset + length <= json.size_bytes &&
            memcmp(json.data + offset, literals[i], length) == 0) return offset + length;
    }
    size_t position = offset;
    if (json.data[position] == '-') ++position;
    if (position >= json.size_bytes) return SIZE_MAX;
    if (json.data[position] == '0') ++position;
    else {
        if (json.data[position] < '1' || json.data[position] > '9') return SIZE_MAX;
        do { ++position; } while (position < json.size_bytes &&
            json.data[position] >= '0' && json.data[position] <= '9');
    }
    if (position < json.size_bytes && json.data[position] == '.') {
        ++position;
        if (position >= json.size_bytes || json.data[position] < '0' || json.data[position] > '9')
            return SIZE_MAX;
        do { ++position; } while (position < json.size_bytes &&
            json.data[position] >= '0' && json.data[position] <= '9');
    }
    if (position < json.size_bytes && (json.data[position] == 'e' || json.data[position] == 'E')) {
        ++position;
        if (position < json.size_bytes && (json.data[position] == '+' || json.data[position] == '-'))
            ++position;
        if (position >= json.size_bytes || json.data[position] < '0' || json.data[position] > '9')
            return SIZE_MAX;
        do { ++position; } while (position < json.size_bytes &&
            json.data[position] >= '0' && json.data[position] <= '9');
    }
    return position;
}

enum {
    JSON_ROOT_VALUE = 1U, JSON_ROOT_DONE,
    JSON_OBJECT_KEY_OR_END, JSON_OBJECT_KEY, JSON_OBJECT_COLON, JSON_OBJECT_VALUE,
    JSON_OBJECT_COMMA_OR_END,
    JSON_ARRAY_VALUE_OR_END, JSON_ARRAY_VALUE, JSON_ARRAY_COMMA_OR_END
};

static void json_value_complete(uint8_t *stack, size_t depth) {
    uint8_t *state = &stack[depth - 1U];
    if (*state == JSON_ROOT_VALUE) *state = JSON_ROOT_DONE;
    else if (*state == JSON_OBJECT_VALUE) *state = JSON_OBJECT_COMMA_OR_END;
    else *state = JSON_ARRAY_COMMA_OR_END;
}

static q36_status validate_json_object(q36_byte_builder *workspace, q36_bytes_t json) {
    if (!valid_utf8(json) || json.size_bytes == 0U) return Q36_ERR_ARGUMENT;
    if (json.size_bytes + 1U > workspace->capacity - workspace->size) return Q36_ERR_RANGE;
    uint8_t *stack = workspace->data + workspace->capacity - json.size_bytes - 1U;
    size_t depth = 1U, position = 0U;
    stack[0] = JSON_ROOT_VALUE;
    bool root_object = false;
    while (depth != 0U) {
        while (position < json.size_bytes && json_whitespace(json.data[position])) ++position;
        uint8_t *state = &stack[depth - 1U];
        if (*state == JSON_ROOT_DONE) {
            if (position != json.size_bytes) return Q36_ERR_ARGUMENT;
            --depth;
            continue;
        }
        if (*state == JSON_OBJECT_KEY_OR_END || *state == JSON_OBJECT_KEY) {
            if (*state == JSON_OBJECT_KEY_OR_END && position < json.size_bytes &&
                json.data[position] == '}') {
                ++position; --depth; json_value_complete(stack, depth); continue;
            }
            const size_t end = json_string_end(json, position);
            if (end == SIZE_MAX) return Q36_ERR_ARGUMENT;
            position = end; *state = JSON_OBJECT_COLON; continue;
        }
        if (*state == JSON_OBJECT_COLON) {
            if (position >= json.size_bytes || json.data[position++] != ':') return Q36_ERR_ARGUMENT;
            *state = JSON_OBJECT_VALUE; continue;
        }
        if (*state == JSON_OBJECT_COMMA_OR_END) {
            if (position < json.size_bytes && json.data[position] == ',') {
                ++position; *state = JSON_OBJECT_KEY; continue;
            }
            if (position < json.size_bytes && json.data[position] == '}') {
                ++position; --depth; json_value_complete(stack, depth); continue;
            }
            return Q36_ERR_ARGUMENT;
        }
        if (*state == JSON_ARRAY_COMMA_OR_END) {
            if (position < json.size_bytes && json.data[position] == ',') {
                ++position; *state = JSON_ARRAY_VALUE; continue;
            }
            if (position < json.size_bytes && json.data[position] == ']') {
                ++position; --depth; json_value_complete(stack, depth); continue;
            }
            return Q36_ERR_ARGUMENT;
        }
        if (*state == JSON_ARRAY_VALUE_OR_END && position < json.size_bytes &&
            json.data[position] == ']') {
            ++position; --depth; json_value_complete(stack, depth); continue;
        }
        if (position >= json.size_bytes) return Q36_ERR_ARGUMENT;
        if (json.data[position] == '{' || json.data[position] == '[') {
            if (depth == 1U) root_object = json.data[position] == '{';
            if (depth + 1U > json.size_bytes + 1U) return Q36_ERR_ARGUMENT;
            stack[depth++] = json.data[position++] == '{' ? JSON_OBJECT_KEY_OR_END :
                JSON_ARRAY_VALUE_OR_END;
            continue;
        }
        const size_t end = json_primitive_end(json, position);
        if (end == SIZE_MAX) return Q36_ERR_ARGUMENT;
        position = end;
        json_value_complete(stack, depth);
    }
    return root_object && position == json.size_bytes ? Q36_OK : Q36_ERR_ARGUMENT;
}

static bool builder_utf8_codepoint(q36_byte_builder *builder, uint32_t codepoint) {
    uint8_t bytes[4]; size_t count = 0U;
    if (codepoint < 0x80U) bytes[count++] = (uint8_t)codepoint;
    else if (codepoint < 0x800U) {
        bytes[count++] = (uint8_t)(0xc0U | (codepoint >> 6U));
        bytes[count++] = (uint8_t)(0x80U | (codepoint & 0x3fU));
    } else if (codepoint < 0x10000U) {
        bytes[count++] = (uint8_t)(0xe0U | (codepoint >> 12U));
        bytes[count++] = (uint8_t)(0x80U | ((codepoint >> 6U) & 0x3fU));
        bytes[count++] = (uint8_t)(0x80U | (codepoint & 0x3fU));
    } else {
        bytes[count++] = (uint8_t)(0xf0U | (codepoint >> 18U));
        bytes[count++] = (uint8_t)(0x80U | ((codepoint >> 12U) & 0x3fU));
        bytes[count++] = (uint8_t)(0x80U | ((codepoint >> 6U) & 0x3fU));
        bytes[count++] = (uint8_t)(0x80U | (codepoint & 0x3fU));
    }
    return builder_append(builder, bytes, count);
}

static bool builder_decoded_json_string(q36_byte_builder *builder, q36_bytes_t encoded) {
    if (encoded.size_bytes < 2U || encoded.data[0] != '"' ||
        encoded.data[encoded.size_bytes - 1U] != '"') return false;
    for (size_t i = 1U; i + 1U < encoded.size_bytes;) {
        const uint8_t byte = encoded.data[i++];
        if (byte != '\\') {
            if (!builder_append(builder, &byte, 1U)) return false;
            continue;
        }
        const uint8_t escape = encoded.data[i++];
        uint8_t decoded = 0U;
        if (escape == '"' || escape == '\\' || escape == '/') decoded = escape;
        else if (escape == 'b') decoded = '\b'; else if (escape == 'f') decoded = '\f';
        else if (escape == 'n') decoded = '\n'; else if (escape == 'r') decoded = '\r';
        else if (escape == 't') decoded = '\t';
        else if (escape == 'u') {
            uint32_t codepoint = 0U;
            if (!json_u16(encoded, i, &codepoint)) return false;
            i += 4U;
            if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
                uint32_t low = 0U;
                if (i + 6U > encoded.size_bytes || encoded.data[i] != '\\' ||
                    encoded.data[i + 1U] != 'u' || !json_u16(encoded, i + 2U, &low)) return false;
                i += 6U;
                codepoint = UINT32_C(0x10000) + ((codepoint - UINT32_C(0xd800)) << 10U) +
                    (low - UINT32_C(0xdc00));
            }
            if (!builder_utf8_codepoint(builder, codepoint)) return false;
            continue;
        } else return false;
        if (!builder_append(builder, &decoded, 1U)) return false;
    }
    return true;
}

static q36_status format_tool_arguments(q36_byte_builder *builder, q36_bytes_t arguments) {
    const q36_status validation = validate_json_object(builder, arguments);
    if (validation != Q36_OK) return validation;

    size_t offset = 0U;
    while (offset < arguments.size_bytes && json_whitespace(arguments.data[offset])) ++offset;
    if (offset == arguments.size_bytes || arguments.data[offset++] != '{') return Q36_ERR_ARGUMENT;
    for (;;) {
        while (offset < arguments.size_bytes && json_whitespace(arguments.data[offset])) ++offset;
        if (offset < arguments.size_bytes && arguments.data[offset] == '}') return Q36_OK;
        if (offset == arguments.size_bytes || arguments.data[offset] != '"') return Q36_ERR_ARGUMENT;
        const size_t key_start = offset++;
        bool escaped = false;
        while (offset < arguments.size_bytes) {
            const uint8_t byte = arguments.data[offset++];
            if (!escaped && byte == '"') break;
            if (!escaped && byte == '\\') escaped = true; else escaped = false;
        }
        if (offset > arguments.size_bytes || arguments.data[offset - 1U] != '"') return Q36_ERR_ARGUMENT;
        const size_t key_end = offset;
        while (offset < arguments.size_bytes && json_whitespace(arguments.data[offset])) ++offset;
        if (offset == arguments.size_bytes || arguments.data[offset++] != ':') return Q36_ERR_ARGUMENT;
        while (offset < arguments.size_bytes && json_whitespace(arguments.data[offset])) ++offset;
        const size_t value_start = offset;
        unsigned depth = 0U;
        bool string = false;
        escaped = false;
        while (offset < arguments.size_bytes) {
            const uint8_t byte = arguments.data[offset];
            if (string) {
                ++offset;
                if (!escaped && byte == '"') string = false;
                if (!escaped && byte == '\\') escaped = true; else escaped = false;
                continue;
            }
            if (byte == '"') { string = true; ++offset; continue; }
            if (byte == '{' || byte == '[') { ++depth; ++offset; continue; }
            if (byte == '}' || byte == ']') {
                if (depth == 0U) break;
                --depth; ++offset; continue;
            }
            if (byte == ',' && depth == 0U) break;
            ++offset;
        }
        size_t value_end = offset;
        while (value_end > value_start && json_whitespace(arguments.data[value_end - 1U]))
            --value_end;
        if (!builder_cstring(builder, "<parameter=") ||
            !builder_decoded_json_string(builder,
                (q36_bytes_t){ arguments.data + key_start, key_end - key_start }) ||
            !builder_cstring(builder, ">\n")) return Q36_ERR_RANGE;

        if (value_end > value_start && arguments.data[value_start] == '"') {
            if (!builder_decoded_json_string(builder,
                (q36_bytes_t){ arguments.data + value_start, value_end - value_start }))
                return Q36_ERR_RANGE;
        } else if (!builder_append(builder, arguments.data + value_start, value_end - value_start)) {
            return Q36_ERR_RANGE;
        }
        if (!builder_cstring(builder, "\n</parameter>\n")) return Q36_ERR_RANGE;
        if (offset < arguments.size_bytes && arguments.data[offset] == ',') { ++offset; continue; }
        if (offset < arguments.size_bytes && arguments.data[offset] == '}') return Q36_OK;
        return Q36_ERR_ARGUMENT;
    }
}

static q36_status validate_tool_definition(const q36_tool_definition_t *tool,
                                           q36_byte_builder *workspace) {
    if (!valid_utf8(tool->name_utf8) || !valid_utf8(tool->description_utf8) ||
        !valid_utf8(tool->parameters_json_utf8) || tool->name_utf8.size_bytes == 0U ||
        tool->parameters_json_utf8.size_bytes == 0U) return Q36_ERR_ARGUMENT;
    return validate_json_object(workspace, tool->parameters_json_utf8);
}

static q36_status format_tool_definition(q36_byte_builder *builder,
                                         const q36_tool_definition_t *tool) {
    if (!builder_cstring(builder, "\n{\"type\": \"function\", \"function\": {\"name\": " ) ||
        !builder_json_string(builder, tool->name_utf8) ||
        !builder_cstring(builder, ", \"description\": " ) ||
        !builder_json_string(builder, tool->description_utf8) ||
        !builder_cstring(builder, ", \"parameters\": " ) ||
        !builder_canonical_json(builder, tool->parameters_json_utf8) ||
        !builder_cstring(builder, "}}")) return Q36_ERR_RANGE;
    return Q36_OK;
}

static q36_status validate_chat_message(const q36_message_t *message) {
    if (!valid_utf8(message->content_utf8) || !valid_utf8(message->tool_call_id_utf8) ||
        !valid_utf8(message->tool_name_utf8) ||
        (message->image_count != 0U && message->images == NULL) ||
        (message->tool_call_count != 0U && message->tool_calls == NULL)) return Q36_ERR_ARGUMENT;
    if (message->image_count > 1U) return Q36_ERR_UNSUPPORTED;
    switch (message->role) {
        case Q36_ROLE_SYSTEM:
            if (message->image_count != 0U || message->tool_call_count != 0U ||
                message->tool_call_id_utf8.size_bytes != 0U || message->tool_name_utf8.size_bytes != 0U ||
                message->content_utf8.size_bytes == 0U) return Q36_ERR_ARGUMENT;
            return Q36_OK;
        case Q36_ROLE_USER:
            if (message->tool_call_count != 0U || message->tool_call_id_utf8.size_bytes != 0U ||
                message->tool_name_utf8.size_bytes != 0U ||
                (message->content_utf8.size_bytes == 0U && message->image_count == 0U)) return Q36_ERR_ARGUMENT;
            return Q36_OK;
        case Q36_ROLE_ASSISTANT:
            if (message->image_count != 0U || message->tool_call_id_utf8.size_bytes != 0U ||
                message->tool_name_utf8.size_bytes != 0U ||
                (message->content_utf8.size_bytes == 0U && message->tool_call_count == 0U)) return Q36_ERR_ARGUMENT;
            for (size_t i = 0U; i < message->tool_call_count; ++i) {
                const q36_tool_call_t *call = &message->tool_calls[i];
                if (!valid_utf8(call->id_utf8) || !valid_utf8(call->name_utf8) ||
                    !valid_utf8(call->arguments_json_utf8) || call->name_utf8.size_bytes == 0U ||
                    call->arguments_json_utf8.size_bytes == 0U) return Q36_ERR_ARGUMENT;
            }
            return Q36_OK;
        case Q36_ROLE_TOOL:
            if (message->image_count != 0U || message->tool_call_count != 0U ||
                message->content_utf8.size_bytes == 0U || message->tool_call_id_utf8.size_bytes == 0U ||
                message->tool_name_utf8.size_bytes == 0U) return Q36_ERR_ARGUMENT;
            return Q36_OK;
    }
    return Q36_ERR_ARGUMENT;
}

static q36_status format_conversation(const q36_conversation_t *conversation,
                                      q36_byte_builder *builder) {
    if (conversation == NULL || conversation->message_count == 0U ||
        conversation->messages == NULL ||
        (conversation->tool_count != 0U && conversation->tools == NULL)) return Q36_ERR_ARGUMENT;
    for (size_t i = 0U; i < conversation->tool_count; ++i) {
        const q36_status status = validate_tool_definition(&conversation->tools[i], builder);
        if (status != Q36_OK) return status;
    }
    for (size_t i = 0U; i < conversation->message_count; ++i) {
        const q36_status status = validate_chat_message(&conversation->messages[i]);
        if (status != Q36_OK) return status;
        if (conversation->messages[i].role == Q36_ROLE_SYSTEM && i != 0U) return Q36_ERR_ARGUMENT;
    }

    size_t first_message = 0U;
    if (conversation->tool_count != 0U) {
        static const char tool_intro[] =
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
        static const char tool_rules[] =
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
            "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
            "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
            "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> "
            "block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, "
            "but NOT after\n- If there is no function call available, answer the question like normal with your current "
            "knowledge and do not tell the user about function calls\n</IMPORTANT>";
        if (!builder_append(builder, tool_intro, sizeof(tool_intro) - 1U)) return Q36_ERR_RANGE;
        for (size_t i = 0U; i < conversation->tool_count; ++i) {
            const q36_status status = format_tool_definition(builder, &conversation->tools[i]);
            if (status != Q36_OK) return status;
        }
        if (!builder_append(builder, tool_rules, sizeof(tool_rules) - 1U)) return Q36_ERR_RANGE;
        if (conversation->messages[0].role == Q36_ROLE_SYSTEM) {
            const q36_bytes_t content = trim_ascii(conversation->messages[0].content_utf8);
            if (content.size_bytes != 0U &&
                (!builder_cstring(builder, "\n\n") ||
                 !builder_append(builder, content.data, content.size_bytes))) return Q36_ERR_RANGE;
            first_message = 1U;
        }
        if (!builder_cstring(builder, "<|im_end|>\n")) return Q36_ERR_RANGE;
    } else if (conversation->messages[0].role == Q36_ROLE_SYSTEM) {
        const q36_bytes_t content = trim_ascii(conversation->messages[0].content_utf8);
        if (!builder_cstring(builder, "<|im_start|>system\n") ||
            !builder_append(builder, content.data, content.size_bytes) ||
            !builder_cstring(builder, "<|im_end|>\n")) return Q36_ERR_RANGE;
        first_message = 1U;
    }

    size_t last_user = SIZE_MAX;
    for (size_t i = first_message; i < conversation->message_count; ++i)
        if (conversation->messages[i].role == Q36_ROLE_USER) last_user = i;

    for (size_t i = first_message; i < conversation->message_count; ++i) {
        const q36_message_t *message = &conversation->messages[i];
        q36_bytes_t content = trim_ascii(message->content_utf8);
        q36_bytes_t reasoning = {0};
        if (message->role == Q36_ROLE_ASSISTANT)
            assistant_content_parts(content, &reasoning, &content);
        if (message->role == Q36_ROLE_USER) {
            if (!builder_cstring(builder, "<|im_start|>user\n")) return Q36_ERR_RANGE;
            if (message->image_count == 1U &&
                !builder_cstring(builder, "<|vision_start|><|image_pad|><|vision_end|>"))
                return Q36_ERR_RANGE;
            if (!builder_append(builder, content.data, content.size_bytes) ||
                !builder_cstring(builder, "<|im_end|>\n")) return Q36_ERR_RANGE;
        } else if (message->role == Q36_ROLE_ASSISTANT) {
            const bool current_answer = last_user != SIZE_MAX && i > last_user;
            if (!builder_cstring(builder, "<|im_start|>assistant\n") ||
                (current_answer && (!builder_cstring(builder, "<think>\n") ||
                 !builder_append(builder, reasoning.data, reasoning.size_bytes) ||
                 !builder_cstring(builder, "\n</think>\n\n"))) ||
                !builder_append(builder, content.data, content.size_bytes)) return Q36_ERR_RANGE;
            for (size_t call_index = 0U; call_index < message->tool_call_count; ++call_index) {
                const q36_tool_call_t *call = &message->tool_calls[call_index];
                if ((call_index == 0U && content.size_bytes != 0U && !builder_cstring(builder, "\n\n")) ||
                    !builder_cstring(builder, call_index == 0U ? "<tool_call>\n<function=" :
                                      "\n<tool_call>\n<function=") ||
                    !builder_append(builder, call->name_utf8.data, call->name_utf8.size_bytes) ||
                    !builder_cstring(builder, ">\n")) return Q36_ERR_RANGE;
                const q36_status status = format_tool_arguments(builder, call->arguments_json_utf8);
                if (status != Q36_OK) return status;
                if (!builder_cstring(builder, "</function>\n</tool_call>")) return Q36_ERR_RANGE;
            }
            if (!builder_cstring(builder, "<|im_end|>\n")) return Q36_ERR_RANGE;
        } else if (message->role == Q36_ROLE_TOOL) {
            const bool first_tool = i == first_message || conversation->messages[i - 1U].role != Q36_ROLE_TOOL;
            const bool last_tool = i + 1U == conversation->message_count ||
                conversation->messages[i + 1U].role != Q36_ROLE_TOOL;
            if ((first_tool && !builder_cstring(builder, "<|im_start|>user")) ||
                !builder_cstring(builder, "\n<tool_response>\n") ||
                !builder_append(builder, content.data, content.size_bytes) ||
                !builder_cstring(builder, "\n</tool_response>" ) ||
                (last_tool && !builder_cstring(builder, "<|im_end|>\n"))) return Q36_ERR_RANGE;
        }
    }
    return Q36_OK;
}

static q36_status replay_fragment(q36_sequence_t *sequence, const uint8_t *bytes, size_t byte_count,
                                  bool *mutation_started) {
    uint32_t *tokens = NULL, count = 0U;
    q36_status status = tokenize_fragment(sequence, bytes, byte_count, &tokens, &count);
    uint32_t next = 0U;
    for (uint32_t offset = 0U; status == Q36_OK && offset < count;) {
        if (sequence_cancelled(sequence)) { status = Q36_ERR_CANCELLED; break; }
        const uint32_t chunk = count - offset > Q36_REPLAY_CHUNK ? Q36_REPLAY_CHUNK : count - offset;
        if (mutation_started != NULL) *mutation_started = true;
        status = q36_model_prefill_tokens(sequence->engine, tokens + offset, chunk, &next);
        offset += chunk;
    }
    return status;
}

typedef struct q36_chat_marker {
    const char *text;
    size_t size;
    uint32_t token;
    bool image;
} q36_chat_marker;

static const q36_chat_marker q36_chat_markers[] = {
    { "<|im_start|>", 12U, 248045U, false },
    { "<|im_end|>", 10U, 248046U, false },
    { "<think>", 7U, 248068U, false },
    { "</think>", 8U, 248069U, false },
    { "<|vision_start|>", 16U, 248053U, false },
    { "<|image_pad|>", 13U, 0U, true },
    { "<|vision_end|>", 14U, 248054U, false }
};

static const q36_image_t *conversation_image(const q36_conversation_t *conversation,
                                             size_t requested) {
    size_t found = 0U;
    for (size_t i = 0U; i < conversation->message_count; ++i) {
        if (conversation->messages[i].image_count == 1U) {
            if (found == requested) return &conversation->messages[i].images[0];
            ++found;
        }
    }
    return NULL;
}

static q36_status process_formatted_chat(q36_sequence_t *sequence,
                                         const q36_conversation_t *conversation,
                                         q36_bytes_t formatted,
                                         bool execute,
                                         uint32_t *visual_total,
                                         uint32_t *token_total,
                                         bool *mutation_started) {
    uint64_t total = 0U;
    size_t position = 0U, image_index = 0U;
    *visual_total = 0U;
    while (position < formatted.size_bytes) {
        if (execute && sequence_cancelled(sequence)) return Q36_ERR_CANCELLED;
        size_t marker_position = formatted.size_bytes;
        const q36_chat_marker *marker = NULL;
        for (size_t candidate = 0U; candidate < sizeof(q36_chat_markers) / sizeof(q36_chat_markers[0]);
             ++candidate) {
            const q36_chat_marker *item = &q36_chat_markers[candidate];
            for (size_t at = position; at + item->size <= marker_position; ++at) {
                if (memcmp(formatted.data + at, item->text, item->size) == 0) {
                    marker_position = at;
                    marker = item;
                    break;
                }
            }
        }
        q36_status status = Q36_OK;
        if (marker_position > position) {
            if (execute) status = replay_fragment(sequence, formatted.data + position,
                                                  marker_position - position, mutation_started);
            else status = count_bytes(sequence,
                                      (q36_bytes_t){ formatted.data + position,
                                                     marker_position - position }, &total);
        }
        if (status != Q36_OK) return status;
        if (marker == NULL) break;
        if (!marker->image) {
            if (execute) {
                uint32_t next = 0U;
                if (mutation_started != NULL) *mutation_started = true;
                status = q36_model_prefill_tokens(sequence->engine, &marker->token, 1U, &next);
            } else {
                ++total;
            }
        } else {
            if (execute && sequence_cancelled(sequence)) return Q36_ERR_CANCELLED;
            const q36_image_t *image = conversation_image(conversation, image_index++);
            if (image == NULL || sequence->vision == NULL ||
                image->pixel_format != Q36_PIXEL_FORMAT_RGB8_SRGB) return Q36_ERR_UNSUPPORTED;
            const q36_decoded_rgb8 decoded = { image->pixels, image->width_pixels,
                                               image->height_pixels, image->row_stride_bytes };
            uint32_t tokens = 0U, width = 0U, height = 0U;
            status = q36_vision_query_request(&decoded, &tokens, &width, &height);
            if (status == Q36_OK && image->size_bytes < (size_t)(image->height_pixels - 1U) *
                image->row_stride_bytes + (size_t)image->width_pixels * 3U) status = Q36_ERR_ARGUMENT;
            if (status == Q36_OK && execute) {
                q36_vision_result result = {0};
                if (mutation_started != NULL) *mutation_started = true;
                status = q36_vision_encode_request(sequence->vision, &decoded, 1U, &result);
                if (status == Q36_OK) status = q36_gate_v_prefill_embeddings(sequence->engine,
                    result.embeddings, result.token_count, result.grid_width, result.grid_height);
                if (status == Q36_OK) sequence->last_image_visual_tokens = result.token_count;
            }
            if (status == Q36_OK) {
                total += tokens;
                *visual_total += tokens;
            }
        }
        if (status != Q36_OK) return status;
        if (total > sequence->plan.effective_context_tokens) return Q36_ERR_RANGE;
        position = marker_position + marker->size;
    }
    if (!execute && token_total != NULL) *token_total = (uint32_t)total;
    return total > sequence->plan.effective_context_tokens ? Q36_ERR_RANGE : Q36_OK;
}

static q36_status format_append_message(const q36_sequence_t *sequence,
                                        const q36_message_t *message,
                                        q36_byte_builder *builder) {
    q36_status status = validate_chat_message(message);
    if (status != Q36_OK) return status;
    if (message->role == Q36_ROLE_SYSTEM) return Q36_ERR_UNSUPPORTED;
    if (sequence->generation_state == Q36_GENERATION_OPEN) {
        if (sequence->generation_phase == (uint8_t)Q36_STREAM_PHASE_REASONING &&
            !builder_cstring(builder, "\n</think>\n\n")) return Q36_ERR_RANGE;
        for (uint8_t i = 0U; i < sequence->generation_control_newlines; ++i)
            if (!builder_cstring(builder, "\n")) return Q36_ERR_RANGE;
        if (!builder_cstring(builder, "<|im_end|>\n")) return Q36_ERR_RANGE;
    }
    /* EOS is consumed into the live sequence but not streamed.  Complete only
       the newline that follows that token before formatting the next turn. */
    if (sequence->generation_state == Q36_GENERATION_EOS_NEWLINE_PENDING &&
        !builder_cstring(builder, "\n")) return Q36_ERR_RANGE;
    if (sequence->last_chat_role == (uint32_t)Q36_ROLE_TOOL && message->role != Q36_ROLE_TOOL &&
        !builder_cstring(builder, "<|im_end|>\n")) return Q36_ERR_RANGE;
    q36_bytes_t content = trim_ascii(message->content_utf8);
    q36_bytes_t reasoning = {0};
    if (message->role == Q36_ROLE_ASSISTANT)
        assistant_content_parts(content, &reasoning, &content);
    if (message->role == Q36_ROLE_USER) {
        if (!builder_cstring(builder, "<|im_start|>user\n") ||
            (message->image_count == 1U &&
             !builder_cstring(builder, "<|vision_start|><|image_pad|><|vision_end|>")) ||
            !builder_append(builder, content.data, content.size_bytes) ||
            !builder_cstring(builder, "<|im_end|>\n")) return Q36_ERR_RANGE;
    } else if (message->role == Q36_ROLE_ASSISTANT) {
        if (!builder_cstring(builder, "<|im_start|>assistant\n") ||
            !builder_cstring(builder, "<think>\n") ||
            !builder_append(builder, reasoning.data, reasoning.size_bytes) ||
            !builder_cstring(builder, "\n</think>\n\n") ||
            !builder_append(builder, content.data, content.size_bytes)) return Q36_ERR_RANGE;
        for (size_t i = 0U; i < message->tool_call_count; ++i) {
            const q36_tool_call_t *call = &message->tool_calls[i];
            if ((i == 0U && content.size_bytes != 0U && !builder_cstring(builder, "\n\n")) ||
                !builder_cstring(builder, i == 0U ? "<tool_call>\n<function=" :
                                  "\n<tool_call>\n<function=") ||
                !builder_append(builder, call->name_utf8.data, call->name_utf8.size_bytes) ||
                !builder_cstring(builder, ">\n")) return Q36_ERR_RANGE;
            status = format_tool_arguments(builder, call->arguments_json_utf8);
            if (status != Q36_OK) return status;
            if (!builder_cstring(builder, "</function>\n</tool_call>")) return Q36_ERR_RANGE;
        }
        if (!builder_cstring(builder, "<|im_end|>\n")) return Q36_ERR_RANGE;
    } else if (message->role == Q36_ROLE_TOOL) {
        if (sequence->last_chat_role != (uint32_t)Q36_ROLE_TOOL &&
            !builder_cstring(builder, "<|im_start|>user")) return Q36_ERR_RANGE;
        if (!builder_cstring(builder, "\n<tool_response>\n") ||
            !builder_append(builder, content.data, content.size_bytes) ||
            !builder_cstring(builder, "\n</tool_response>")) return Q36_ERR_RANGE;
    }
    return Q36_OK;
}

q36_status_t q36_sequence_append(q36_sequence_t *sequence,
                                 const q36_message_t *message,
                                 q36_diagnostic_t *diagnostic) {
    q36_status_t public_status = sequence_begin(sequence, Q36_SEQUENCE_APPEND, diagnostic);
    if (public_status != Q36_STATUS_OK) return public_status;
    q36_byte_builder formatted = { sequence_chat_workspace(sequence), 0U,
                                   Q36_MAX_TEXT_INPUT_BYTES };
    q36_status status = sequence->input_mode == Q36_INPUT_MODE_CHAT && message != NULL ?
        format_append_message(sequence, message, &formatted) : Q36_ERR_ARGUMENT;
    const q36_conversation_t one_message = { NULL, 0U, message, message == NULL ? 0U : 1U };
    uint32_t visual_total = 0U, fragment_tokens = 0U;
    if (status == Q36_OK)
        status = process_formatted_chat(sequence, &one_message,
                                        (q36_bytes_t){ formatted.data, formatted.size }, false,
                                        &visual_total, &fragment_tokens, NULL);
    q36_resource_plan_t plan = {0};
    uint32_t physical = 0U, logical = 0U, expert = 0U;
    if (status == Q36_OK)
        status = q36_model_resource_plan_internal(sequence->engine, &plan, &physical, &logical, &expert);
    if (status == Q36_OK && (physical > plan.effective_context_tokens ||
        fragment_tokens > plan.effective_context_tokens - physical)) status = Q36_ERR_RANGE;
    if (status != Q36_OK) {
        return validation_terminal(sequence, Q36_SEQUENCE_APPEND, status,
                                   Q36_STAGE_CHAT_TEMPLATE, diagnostic);
    }
    bool mutation_started = false;
    status = process_formatted_chat(sequence, &one_message,
                                    (q36_bytes_t){ formatted.data, formatted.size }, true,
                                    &visual_total, NULL, &mutation_started);
    const bool concrete_failure = status != Q36_OK && status != Q36_ERR_CANCELLED;
    const q36_terminal_winner winner = sequence_terminal(sequence, Q36_SEQUENCE_APPEND,
        status == Q36_OK || !mutation_started ? Q36_SEQUENCE_READY : Q36_SEQUENCE_FAILED);
    if (winner == Q36_TERMINAL_INCONSISTENT)
        return api_failure(diagnostic, Q36_STATUS_INTERNAL, Q36_STAGE_CHAT_TEMPLATE,
                           "append terminal state is inconsistent");
    if (concrete_failure) return map_engine_status(status, Q36_STAGE_CHAT_TEMPLATE, diagnostic);
    if (status == Q36_ERR_CANCELLED || winner == Q36_TERMINAL_CANCELLATION)
        return api_failure(diagnostic, Q36_STATUS_CANCELLED, Q36_STAGE_CHAT_TEMPLATE,
                           mutation_started ? "append cancelled after mutation" : "append cancelled");
    sequence->generation_state = Q36_GENERATION_CLOSED;
    sequence->generation_phase = (uint8_t)Q36_STREAM_PHASE_FINAL;
    sequence->generation_control_newlines = 0U;
    sequence->generation_reasoning_sampled = 0U;
    sequence->last_chat_role = (uint32_t)message->role;
    sequence->visual_tokens_in_context += visual_total;
    sequence->output_capture_size = 0U;
    sequence->tool_call_count = 0U;
    sequence->tool_arena_size = 0U;
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

q36_status_t q36_sequence_restore_chat(q36_sequence_t *sequence,
                                       const q36_conversation_t *conversation,
                                       q36_diagnostic_t *diagnostic) {
    q36_status_t public_status = sequence_begin(sequence, Q36_SEQUENCE_RESTORE_CHAT, diagnostic);
    if (public_status != Q36_STATUS_OK) return public_status;
    q36_byte_builder formatted = { sequence_chat_workspace(sequence), 0U,
                                   Q36_MAX_TEXT_INPUT_BYTES };
    uint32_t visual_total = 0U;
    q36_status status = format_conversation(conversation, &formatted);
    if (status == Q36_OK)
        status = process_formatted_chat(sequence, conversation,
                                        (q36_bytes_t){ formatted.data, formatted.size }, false,
                                        &visual_total, NULL, NULL);
    if (status != Q36_OK) {
        return validation_terminal(sequence, Q36_SEQUENCE_RESTORE_CHAT, status,
                                   Q36_STAGE_CHAT_TEMPLATE, diagnostic);
    }
    if (sequence_cancelled(sequence))
        return restore_terminal(sequence, Q36_SEQUENCE_RESTORE_CHAT, false,
                                Q36_ERR_CANCELLED, Q36_STAGE_CHAT_TEMPLATE, diagnostic);
    status = q36_model_reset(sequence->engine);
    const bool mutation_started = status == Q36_OK;
    sequence->last_image_visual_tokens = 0U;
    sequence->visual_tokens_in_context = 0U;
    if (status == Q36_OK)
        status = process_formatted_chat(sequence, conversation,
                                        (q36_bytes_t){ formatted.data, formatted.size }, true,
                                        &visual_total, NULL, NULL);
    if (status == Q36_OK) {
        sequence->visual_tokens_in_context = visual_total;
        sequence->input_mode = Q36_INPUT_MODE_CHAT;
        sequence->last_chat_role = (uint32_t)conversation->messages[conversation->message_count - 1U].role;
        sequence->generation_state = Q36_GENERATION_CLOSED;
        sequence->generation_phase = (uint8_t)Q36_STREAM_PHASE_FINAL;
        sequence->generation_control_newlines = 0U;
        sequence->generation_reasoning_sampled = 0U;
        sequence->output_capture_size = 0U;
        sequence->tool_arena_size = 0U;
        sequence->tool_call_count = 0U;
    }
    return restore_terminal(sequence, Q36_SEQUENCE_RESTORE_CHAT, mutation_started,
                            status, Q36_STAGE_CHAT_TEMPLATE, diagnostic);
}

static int64_t effective_reasoning_budget(const q36_generation_config_t *config) {
    return config->thinking_mode == Q36_THINKING_DISABLED ? 0 :
        config->reasoning_budget_tokens;
}

static q36_status validate_generation_request(const q36_generation_request_t *request,
                                              q36_generation_result_t *result) {
    if (request == NULL || request->config == NULL || request->callback == NULL || result == NULL)
        return Q36_ERR_ARGUMENT;
    const q36_generation_config_t *config = request->config;
    if (config->maximum_output_tokens == 0U || !isfinite(config->temperature) ||
        config->temperature < 0.0F || !isfinite(config->top_p) || config->top_p <= 0.0F ||
        config->top_p > 1.0F ||
        (config->seed_mode != Q36_SEED_RANDOM && config->seed_mode != Q36_SEED_FIXED) ||
        config->stop_token_count > Q36_MAX_STOP_TOKENS ||
        (config->stop_token_count != 0U && config->stop_tokens == NULL) ||
        config->stop_string_count > Q36_MAX_STOP_STRINGS ||
        (config->stop_string_count != 0U && config->stop_strings_utf8 == NULL) ||
        (config->thinking_mode != Q36_THINKING_MODEL_DEFAULT &&
         config->thinking_mode != Q36_THINKING_ENABLED &&
         config->thinking_mode != Q36_THINKING_DISABLED) ||
        config->reasoning_budget_tokens < Q36_REASONING_BUDGET_UNLIMITED ||
        (config->reasoning_budget_tokens > 0 &&
         (uint64_t)config->reasoning_budget_tokens >= config->maximum_output_tokens) ||
        (config->thinking_mode == Q36_THINKING_DISABLED &&
         config->reasoning_budget_tokens > 0) ||
        !valid_utf8(config->reasoning_transition_message_utf8) ||
        config->reasoning_transition_message_utf8.size_bytes >
            Q36_MAX_REASONING_TRANSITION_BYTES ||
        (effective_reasoning_budget(config) < 0 &&
         config->reasoning_transition_message_utf8.size_bytes != 0U)) return Q36_ERR_ARGUMENT;
    if (config->temperature > 0.0F &&
        (config->top_k == 0U || config->top_k > Q36_INTERNAL_VOCABULARY_SIZE)) return Q36_ERR_ARGUMENT;
    for (size_t i = 0U; i < config->stop_token_count; ++i)
        if (config->stop_tokens[i] >= Q36_INTERNAL_VOCABULARY_SIZE ||
            (effective_reasoning_budget(config) > 0 &&
             config->stop_tokens[i] == Q36_REASONING_CLOSE_TOKEN)) return Q36_ERR_ARGUMENT;
    for (size_t i = 0U; i < config->stop_string_count; ++i)
        if (!valid_utf8(config->stop_strings_utf8[i]) ||
            config->stop_strings_utf8[i].size_bytes == 0U ||
            config->stop_strings_utf8[i].size_bytes > Q36_MAX_STOP_STRING_BYTES)
            return Q36_ERR_ARGUMENT;
    return Q36_OK;
}

static bool generation_stop_token(const q36_generation_config_t *config, uint32_t token) {
    for (size_t i = 0U; i < config->stop_token_count; ++i)
        if (config->stop_tokens[i] == token) return true;
    return false;
}

typedef struct q36_reasoning_transition {
    uint8_t before_close[Q36_MAX_REASONING_TRANSITION_BYTES + 2U];
    size_t before_close_size;
    uint32_t token_count;
} q36_reasoning_transition;

static q36_status reasoning_transition_prepare(q36_sequence_t *sequence,
                                               const q36_generation_config_t *config,
                                               bool begins_open_block,
                                               q36_reasoning_transition *transition) {
    memset(transition, 0, sizeof(*transition));
    if (!begins_open_block || config->reasoning_transition_message_utf8.size_bytes == 0U)
        transition->before_close[transition->before_close_size++] = (uint8_t)'\n';
    if (config->reasoning_transition_message_utf8.size_bytes != 0U) {
        memcpy(transition->before_close + transition->before_close_size,
               config->reasoning_transition_message_utf8.data,
               config->reasoning_transition_message_utf8.size_bytes);
        transition->before_close_size += config->reasoning_transition_message_utf8.size_bytes;
        transition->before_close[transition->before_close_size++] = (uint8_t)'\n';
    }
    uint64_t total = 1U;
    q36_status status = count_bytes(sequence,
        (q36_bytes_t){transition->before_close, transition->before_close_size}, &total);
    static const uint8_t after_close[] = "\n\n";
    if (status == Q36_OK)
        status = count_bytes(sequence,
            (q36_bytes_t){after_close, sizeof(after_close) - 1U}, &total);
    if (status == Q36_OK && total > UINT32_MAX) status = Q36_ERR_RANGE;
    if (status == Q36_OK) transition->token_count = (uint32_t)total;
    return status;
}

static q36_status prefill_plain_no_cancel(q36_sequence_t *sequence,
                                          const uint8_t *bytes,
                                          size_t byte_count,
                                          bool *mutation_started) {
    uint32_t *tokens = NULL, count = 0U;
    q36_status status = tokenize_fragment(sequence, bytes, byte_count, &tokens, &count);
    uint32_t next = 0U;
    for (uint32_t offset = 0U; status == Q36_OK && offset < count;) {
        const uint32_t remaining = count - offset;
        const uint32_t chunk = remaining > Q36_REPLAY_CHUNK ? Q36_REPLAY_CHUNK : remaining;
        if (mutation_started != NULL) *mutation_started = true;
        status = q36_model_prefill_tokens(sequence->engine, tokens + offset, chunk, &next);
        offset += chunk;
    }
    return status;
}

static q36_status reasoning_transition_execute(q36_sequence_t *sequence,
                                               const q36_reasoning_transition *transition,
                                               bool *mutation_started) {
    q36_status status = prefill_plain_no_cancel(sequence, transition->before_close,
                                                transition->before_close_size,
                                                mutation_started);
    if (status == Q36_OK) status = reasoning_test_checkpoint(2U, sequence);
    if (status == Q36_OK) {
        const uint32_t close = Q36_REASONING_CLOSE_TOKEN;
        uint32_t next = 0U;
        if (mutation_started != NULL) *mutation_started = true;
        status = q36_model_prefill_tokens(sequence->engine, &close, 1U, &next);
    }
    static const uint8_t after_close[] = "\n\n";
    if (status == Q36_OK)
        status = prefill_plain_no_cancel(sequence, after_close, sizeof(after_close) - 1U,
                                         mutation_started);
    return status;
}

static void generation_result_set(q36_generation_result_t *result,
                                  q36_finish_reason_t finish_reason,
                                  uint32_t input_tokens,
                                  uint32_t generated_tokens,
                                  uint32_t final_position) {
    result->finish_reason = finish_reason;
    result->input_tokens = input_tokens;
    result->generated_tokens = generated_tokens;
    result->final_position = final_position;
    result->replaced_invalid_final_utf8 = false;
    result->reasoning_tokens = 0U;
    result->final_answer_tokens = 0U;
    result->control_tokens = 0U;
    result->injected_transition_tokens = 0U;
    result->final_phase_entered = false;
}

enum { Q36_TOKEN_PIECE_CAPACITY = 8192U };

typedef struct q36_stream_state {
    uint8_t *pending;
    uint8_t *utf8;
    size_t pending_size;
    uint32_t pending_token;
    q36_stream_phase_t pending_phase;
    bool has_pending_token;
    bool replaced_invalid;
    uint32_t reasoning_tokens;
    uint32_t final_tokens;
    uint32_t control_tokens;
} q36_stream_state;

static void capture_output(q36_sequence_t *sequence, const uint8_t *bytes, size_t size) {
    if (sequence->output_capture_overflow || size == 0U) return;
    if (size > Q36_OUTPUT_CAPTURE_CAPACITY - sequence->output_capture_size) {
        sequence->output_capture_overflow = true;
        sequence->output_capture_size = 0U;
        return;
    }
    memcpy(sequence->output_capture + sequence->output_capture_size, bytes, size);
    sequence->output_capture_size += (uint32_t)size;
}

static q36_status emit_stream_event(q36_sequence_t *sequence,
                                    const q36_generation_request_t *request,
                                    uint32_t token,
                                    const uint8_t *bytes,
                                    size_t size,
                                    q36_stream_phase_t phase) {
    gate4_test_checkpoint(1U);
    if (sequence_cancelled(sequence)) return Q36_ERR_CANCELLED;
    const q36_stream_event_t event = { token, { bytes, size }, phase };
    request->callback(&event, request->callback_context);
    if (phase == Q36_STREAM_PHASE_FINAL) capture_output(sequence, bytes, size);
    return Q36_OK;
}

static void stream_count(q36_stream_state *stream, q36_stream_phase_t phase) {
    if (phase == Q36_STREAM_PHASE_REASONING) ++stream->reasoning_tokens;
    else if (phase == Q36_STREAM_PHASE_FINAL) ++stream->final_tokens;
    else ++stream->control_tokens;
}

typedef struct q36_utf8_result {
    size_t consumed;
    size_t written;
} q36_utf8_result;

static q36_utf8_result sanitize_utf8(const uint8_t *input, size_t size, bool final,
                                     uint8_t output[Q36_STREAM_UTF8_CAPACITY], bool *replaced) {
    size_t read = 0U, write = 0U;
    while (read < size) {
        const uint8_t first = input[read];
        size_t width = 0U;
        uint32_t codepoint = 0U;
        if (first < 0x80U) { output[write++] = first; ++read; continue; }
        if (first >= 0xc2U && first <= 0xdfU) { width = 2U; codepoint = first & 0x1fU; }
        else if (first >= 0xe0U && first <= 0xefU) { width = 3U; codepoint = first & 0x0fU; }
        else if (first >= 0xf0U && first <= 0xf4U) { width = 4U; codepoint = first & 0x07U; }
        else { width = 1U; }
        if (width > 1U && width > size - read) {
            if (!final) break;
            static const uint8_t replacement[] = {0xefU, 0xbfU, 0xbdU};
            memcpy(output + write, replacement, sizeof(replacement));
            write += sizeof(replacement);
            read = size;
            *replaced = true;
            break;
        }
        bool valid = width > 1U;
        for (size_t i = 1U; valid && i < width; ++i) {
            const uint8_t next = input[read + i];
            if ((next & 0xc0U) != 0x80U) valid = false;
            else codepoint = (codepoint << 6U) | (next & 0x3fU);
        }
        if (valid && ((width == 2U && codepoint < 0x80U) ||
            (width == 3U && codepoint < 0x800U) ||
            (width == 4U && codepoint < 0x10000U) ||
            (codepoint >= 0xd800U && codepoint <= 0xdfffU) || codepoint > 0x10ffffU)) valid = false;
        if (valid) {
            memcpy(output + write, input + read, width);
            write += width;
            read += width;
        } else {
            static const uint8_t replacement[] = {0xefU, 0xbfU, 0xbdU};
            memcpy(output + write, replacement, sizeof(replacement));
            write += sizeof(replacement);
            ++read;
            *replaced = true;
        }
    }
    const q36_utf8_result result = { read, write };
    return result;
}

static size_t stop_prefix_hold(const q36_generation_config_t *config,
                               const uint8_t *bytes, size_t size) {
    size_t hold = 0U;
    for (size_t i = 0U; i < config->stop_string_count; ++i) {
        const q36_bytes_t stop = config->stop_strings_utf8[i];
        const size_t maximum = size < stop.size_bytes - 1U ? size : stop.size_bytes - 1U;
        for (size_t length = maximum; length > hold; --length) {
            if (memcmp(bytes + size - length, stop.data, length) == 0) { hold = length; break; }
        }
    }
    return hold;
}

static size_t completed_stop(const q36_generation_config_t *config,
                             const uint8_t *bytes, size_t size) {
    size_t match = 0U;
    for (size_t i = 0U; i < config->stop_string_count; ++i) {
        const q36_bytes_t stop = config->stop_strings_utf8[i];
        if (stop.size_bytes <= size && stop.size_bytes > match &&
            memcmp(bytes + size - stop.size_bytes, stop.data, stop.size_bytes) == 0)
            match = stop.size_bytes;
    }
    return match;
}

static q36_status stream_token(q36_sequence_t *sequence,
                               const q36_generation_request_t *request,
                               q36_stream_state *stream,
                               uint32_t token,
                               const uint8_t *piece,
                               size_t piece_size,
                               q36_stream_phase_t phase,
                               uint32_t *delivered,
                               bool *stopped) {
    *stopped = false;
    if (stream->has_pending_token) {
        const size_t hold = stop_prefix_hold(request->config, stream->pending,
                                             stream->pending_size);
        const size_t candidate = stream->pending_size - hold;
        const q36_utf8_result converted = sanitize_utf8(stream->pending, candidate, false, stream->utf8,
                                                         &stream->replaced_invalid);
        const q36_status emission = emit_stream_event(sequence, request, stream->pending_token,
                                                       stream->utf8, converted.written,
                                                       stream->pending_phase);
        if (emission != Q36_OK) return emission;
        ++*delivered;
        stream_count(stream, stream->pending_phase);
        memmove(stream->pending, stream->pending + converted.consumed,
                stream->pending_size - converted.consumed);
        stream->pending_size -= converted.consumed;
    }
    stream->pending_token = token;
    stream->pending_phase = phase;
    stream->has_pending_token = true;
    for (size_t i = 0U; i < piece_size; ++i) {
        if (stream->pending_size == Q36_STREAM_PENDING_CAPACITY) return Q36_ERR_MEMORY;
        stream->pending[stream->pending_size++] = piece[i];
        const size_t match = completed_stop(request->config, stream->pending, stream->pending_size);
        if (match != 0U) {
            const size_t safe_size = stream->pending_size - match;
            const q36_utf8_result converted = sanitize_utf8(stream->pending, safe_size, true, stream->utf8,
                                                             &stream->replaced_invalid);
            if (converted.consumed != safe_size) return Q36_ERR_FORMAT;
            const q36_status emission = emit_stream_event(sequence, request, token, stream->utf8,
                                                           converted.written, phase);
            if (emission != Q36_OK) return emission;
            ++*delivered;
            stream_count(stream, phase);
            stream->pending_size = 0U;
            stream->has_pending_token = false;
            *stopped = true;
            return Q36_OK;
        }
    }
    return Q36_OK;
}

static q36_status stream_finish(q36_sequence_t *sequence,
                                const q36_generation_request_t *request,
                                q36_stream_state *stream,
                                uint32_t *delivered) {
    if (!stream->has_pending_token) return Q36_OK;
    const q36_utf8_result converted = sanitize_utf8(stream->pending, stream->pending_size, true,
                                                     stream->utf8, &stream->replaced_invalid);
    const q36_status emission = emit_stream_event(sequence, request, stream->pending_token,
                                                   stream->utf8, converted.written,
                                                   stream->pending_phase);
    if (emission != Q36_OK) return emission;
    ++*delivered;
    stream_count(stream, stream->pending_phase);
    stream->pending_size = 0U;
    stream->has_pending_token = false;
    return Q36_OK;
}

static q36_status stream_control_event(q36_sequence_t *sequence,
                                       const q36_generation_request_t *request,
                                       q36_stream_state *stream,
                                       uint32_t token,
                                       uint32_t *delivered) {
    const q36_status status = emit_stream_event(sequence, request, token, NULL, 0U,
                                                Q36_STREAM_PHASE_CONTROL);
    if (status == Q36_OK) {
        ++*delivered;
        ++stream->control_tokens;
    }
    return status;
}

static q36_status stream_after_reasoning_close(q36_sequence_t *sequence,
                                               const q36_generation_request_t *request,
                                               q36_stream_state *stream,
                                               uint32_t token,
                                               const uint8_t *piece,
                                               size_t piece_size,
                                               uint32_t *delivered,
                                               bool *stopped) {
    size_t stripped = 0U;
    while (stripped < piece_size && sequence->generation_control_newlines != 0U &&
           piece[stripped] == (uint8_t)'\n') {
        ++stripped;
        --sequence->generation_control_newlines;
    }
    if (stripped == piece_size &&
        (piece_size != 0U || sequence->generation_control_newlines != 0U)) {
        *stopped = false;
        return stream_control_event(sequence, request, stream, token, delivered);
    }
    sequence->generation_control_newlines = 0U;
    return stream_token(sequence, request, stream, token, piece + stripped,
                        piece_size - stripped, Q36_STREAM_PHASE_FINAL, delivered, stopped);
}

#ifdef Q36_REASONING_TESTING
q36_status q36_reasoning_test_stream_boundary(q36_stream_callback_t callback,
                                               void *callback_context,
                                               uint32_t *reasoning,
                                               uint32_t *final,
                                               uint32_t *control,
                                               bool *replaced) {
    if (callback == NULL || reasoning == NULL || final == NULL || control == NULL ||
        replaced == NULL) return Q36_ERR_ARGUMENT;
    q36_sequence_t *sequence = calloc(1U, sizeof(*sequence));
    if (sequence == NULL) return Q36_ERR_MEMORY;
    static const uint8_t stop_bytes[] = "XYZ";
    const q36_bytes_t stop = { stop_bytes, sizeof(stop_bytes) - 1U };
    q36_generation_config_t config = q36_generation_config_default();
    config.stop_strings_utf8 = &stop;
    config.stop_string_count = 1U;
    const q36_generation_request_t request = { &config, callback, callback_context };
    q36_stream_state stream = { .pending = sequence->stream_pending,
                                .utf8 = sequence->stream_utf8 };
    static const uint8_t first[] = { 0xf0U, 0x9fU };
    static const uint8_t second[] = { 0x98U, 0x80U, 'X', 'Y' };
    static const uint8_t mixed[] = "\n\nZAnswer";
    uint32_t delivered = 0U;
    bool stopped = false;
    q36_status status = stream_token(sequence, &request, &stream, 100U, first,
                                     sizeof(first), Q36_STREAM_PHASE_REASONING,
                                     &delivered, &stopped);
    if (status == Q36_OK)
        status = stream_token(sequence, &request, &stream, 101U, second, sizeof(second),
                              Q36_STREAM_PHASE_REASONING, &delivered, &stopped);
    if (status == Q36_OK) status = stream_finish(sequence, &request, &stream, &delivered);
    if (status == Q36_OK)
        status = stream_control_event(sequence, &request, &stream,
                                      Q36_REASONING_CLOSE_TOKEN, &delivered);
    sequence->generation_control_newlines = Q36_REASONING_CONTROL_NEWLINES;
    if (status == Q36_OK)
        status = stream_after_reasoning_close(sequence, &request, &stream, 102U, mixed,
                                              sizeof(mixed) - 1U, &delivered, &stopped);
    if (status == Q36_OK) status = stream_finish(sequence, &request, &stream, &delivered);
    *reasoning = stream.reasoning_tokens;
    *final = stream.final_tokens;
    *control = stream.control_tokens;
    *replaced = stream.replaced_invalid;
    free(sequence);
    return status;
}
#endif

static size_t find_bytes(const uint8_t *bytes, size_t size, size_t start,
                         const char *needle) {
    const size_t needle_size = strlen(needle);
    if (needle_size == 0U) return start;
    for (size_t i = start; i + needle_size <= size; ++i)
        if (memcmp(bytes + i, needle, needle_size) == 0) return i;
    return SIZE_MAX;
}

static void recognize_tool_calls(q36_sequence_t *sequence) {
    static const char call_start[] = "<tool_call>\n<function=";
    static const char parameter_start[] = "<parameter=";
    static const char parameter_end[] = "\n</parameter>\n";
    static const char call_end[] = "</function>\n</tool_call>";
    sequence->tool_call_count = 0U;
    sequence->tool_arena_size = 0U;
    if (sequence->output_capture_overflow || sequence->output_capture_size == 0U) return;
    const uint8_t *bytes = sequence->output_capture;
    const size_t size = sequence->output_capture_size;
    size_t position = find_bytes(bytes, size, 0U, call_start);
    if (position == SIZE_MAX) return;
    while (position < size) {
        if (sequence->tool_call_count == Q36_TOOL_CALL_CAPACITY ||
            position + sizeof(call_start) - 1U > size) goto unrecognized;
        position += sizeof(call_start) - 1U;
        const size_t name_end = find_bytes(bytes, size, position, ">\n");
        if (name_end == SIZE_MAX || name_end == position ||
            !valid_utf8((q36_bytes_t){ bytes + position, name_end - position })) goto unrecognized;
        const size_t name_start = position;
        position = name_end + 2U;
        const size_t name_size = name_end - name_start;
        if (name_size > Q36_OUTPUT_CAPTURE_CAPACITY - sequence->tool_arena_size)
            goto unrecognized;
        const size_t call_base = sequence->tool_arena_size;
        memcpy(sequence->tool_arena + call_base, bytes + name_start, name_size);
        q36_byte_builder arguments = {
            sequence->tool_arena + call_base + name_size, 0U,
            Q36_OUTPUT_CAPTURE_CAPACITY - call_base - name_size
        };
        if (!builder_cstring(&arguments, "{")) goto unrecognized;
        bool first = true;
        while (position + sizeof(parameter_start) - 1U <= size &&
               memcmp(bytes + position, parameter_start, sizeof(parameter_start) - 1U) == 0) {
            position += sizeof(parameter_start) - 1U;
            const size_t parameter_name_end = find_bytes(bytes, size, position, ">\n");
            if (parameter_name_end == SIZE_MAX || parameter_name_end == position) {
                goto unrecognized;
            }
            const q36_bytes_t parameter_name = { bytes + position, parameter_name_end - position };
            if (!valid_utf8(parameter_name)) goto unrecognized;
            position = parameter_name_end + 2U;
            const size_t value_end = find_bytes(bytes, size, position, parameter_end);
            if (value_end == SIZE_MAX) goto unrecognized;
            const q36_bytes_t value = { bytes + position, value_end - position };
            if (!valid_utf8(value) || (!first && !builder_cstring(&arguments, ",")) ||
                !builder_json_string(&arguments, parameter_name) ||
                !builder_cstring(&arguments, ":") || !builder_json_string(&arguments, value)) {
                goto unrecognized;
            }
            first = false;
            position = value_end + sizeof(parameter_end) - 1U;
        }
        if (position + sizeof(call_end) - 1U > size ||
            memcmp(bytes + position, call_end, sizeof(call_end) - 1U) != 0 ||
            !builder_cstring(&arguments, "}")) goto unrecognized;
        position += sizeof(call_end) - 1U;
        q36_tool_call_storage *stored = &sequence->tool_calls[sequence->tool_call_count++];
        stored->name_offset = (uint32_t)call_base;
        stored->name_size = (uint32_t)name_size;
        stored->arguments_offset = (uint32_t)(call_base + name_size);
        stored->arguments_size = (uint32_t)arguments.size;
        sequence->tool_arena_size = (uint32_t)(call_base + name_size + arguments.size);
        while (position < size && (bytes[position] == ' ' || bytes[position] == '\t' ||
               bytes[position] == '\r' || bytes[position] == '\n')) ++position;
        if (position == size) return;
        if (position + sizeof(call_start) - 1U > size ||
            memcmp(bytes + position, call_start, sizeof(call_start) - 1U) != 0) goto unrecognized;
    }
    return;
unrecognized:
    sequence->tool_call_count = 0U;
    sequence->tool_arena_size = 0U;
}

#ifdef Q36_REASONING_TESTING
q36_status q36_reasoning_test_tool_phases(q36_stream_callback_t callback,
                                          void *callback_context,
                                          q36_mutable_bytes_t *name,
                                          size_t *count) {
    if (callback == NULL || name == NULL || count == NULL ||
        (name->capacity_bytes != 0U && name->data == NULL)) return Q36_ERR_ARGUMENT;
    q36_sequence_t *sequence = calloc(1U, sizeof(*sequence));
    if (sequence == NULL) return Q36_ERR_MEMORY;
    q36_generation_config_t config = q36_generation_config_default();
    const q36_generation_request_t request = { &config, callback, callback_context };
    static const uint8_t reasoning[] =
        "<tool_call>\n<function=hidden>\n</function>\n</tool_call>\n";
    static const uint8_t final[] =
        "<tool_call>\n<function=visible>\n</function>\n</tool_call>";
    q36_status status = emit_stream_event(sequence, &request, 1U, reasoning,
                                          sizeof(reasoning) - 1U,
                                          Q36_STREAM_PHASE_REASONING);
    if (status == Q36_OK)
        status = emit_stream_event(sequence, &request, 2U, final, sizeof(final) - 1U,
                                   Q36_STREAM_PHASE_FINAL);
    if (status == Q36_OK) {
        recognize_tool_calls(sequence);
        *count = sequence->tool_call_count;
        if (*count == 1U) {
            const q36_tool_call_storage *stored = &sequence->tool_calls[0];
            name->size_bytes = stored->name_size;
            if (name->capacity_bytes < stored->name_size) status = Q36_ERR_RANGE;
            else memcpy(name->data, sequence->tool_arena + stored->name_offset,
                        stored->name_size);
        }
    }
    free(sequence);
    return status;
}
#endif

#ifdef Q36_GATE4_TESTING
q36_status q36_gate4_test_marker(q36_bytes_t text, uint32_t *token) {
    if (token == NULL || (text.size_bytes != 0U && text.data == NULL)) return Q36_ERR_ARGUMENT;
    for (size_t i = 0U; i < sizeof(q36_chat_markers) / sizeof(q36_chat_markers[0]); ++i) {
        const q36_chat_marker *marker = &q36_chat_markers[i];
        if (!marker->image && text.size_bytes == marker->size &&
            memcmp(text.data, marker->text, marker->size) == 0) {
            *token = marker->token;
            return Q36_OK;
        }
    }
    return Q36_ERR_ARGUMENT;
}

q36_status q36_gate4_test_format(const q36_conversation_t *conversation,
                                 q36_thinking_mode_t thinking,
                                 bool add_generation_prompt,
                                 uint8_t *output,
                                 size_t capacity,
                                 size_t *size) {
    if (size == NULL || (capacity != 0U && output == NULL)) return Q36_ERR_ARGUMENT;
    q36_byte_builder builder = { output, 0U, capacity };
    q36_status status = format_conversation(conversation, &builder);
    if (status == Q36_OK && add_generation_prompt &&
        !builder_cstring(&builder, "<|im_start|>assistant\n"))
        status = Q36_ERR_RANGE;
    if (status == Q36_OK && add_generation_prompt && thinking == Q36_THINKING_DISABLED) {
        if (!builder_cstring(&builder, "<think>\n\n</think>\n\n")) status = Q36_ERR_RANGE;
    } else if (status == Q36_OK && add_generation_prompt &&
               !builder_cstring(&builder, "<think>\n")) {
        status = Q36_ERR_RANGE;
    }
    *size = builder.size;
    if (status == Q36_OK && builder.size > capacity) status = Q36_ERR_RANGE;
    return status;
}

q36_status q36_gate4_test_stream(const q36_generation_config_t *config,
                                 const q36_bytes_t *pieces,
                                 const uint32_t *tokens,
                                 size_t count,
                                 q36_stream_callback_t callback,
                                 void *callback_context,
                                 q36_finish_reason_t *finish,
                                 uint32_t *generated,
                                 bool *replaced) {
    if (config == NULL || (count != 0U && (pieces == NULL || tokens == NULL)) || callback == NULL ||
        finish == NULL || generated == NULL || replaced == NULL) return Q36_ERR_ARGUMENT;
    q36_sequence_t *sequence = calloc(1U, sizeof(*sequence));
    if (sequence == NULL) return Q36_ERR_MEMORY;
    const q36_generation_request_t request = { config, callback, callback_context };
    q36_stream_state stream = { .pending = sequence->stream_pending,
                                .utf8 = sequence->stream_utf8 };
    q36_status status = Q36_OK;
    *finish = Q36_FINISH_MAXIMUM_TOKENS;
    *generated = 0U;
    for (size_t i = 0U; status == Q36_OK && i < count; ++i) {
        bool stopped = false;
        status = stream_token(sequence, &request, &stream, tokens[i], pieces[i].data,
                              pieces[i].size_bytes, Q36_STREAM_PHASE_FINAL, generated, &stopped);
        if (stopped) { *finish = Q36_FINISH_STOP_STRING; break; }
    }
    if (status == Q36_OK && *finish != Q36_FINISH_STOP_STRING)
        status = stream_finish(sequence, &request, &stream, generated);
    *replaced = stream.replaced_invalid;
    free(sequence);
    return status;
}

q36_status q36_gate4_test_recognize(q36_bytes_t text,
                                    q36_mutable_bytes_t *name,
                                    q36_mutable_bytes_t *arguments,
                                    size_t *count) {
    if (name == NULL || arguments == NULL || count == NULL ||
        (name->capacity_bytes != 0U && name->data == NULL) ||
        (arguments->capacity_bytes != 0U && arguments->data == NULL) ||
        text.size_bytes > Q36_OUTPUT_CAPTURE_CAPACITY) return Q36_ERR_ARGUMENT;
    q36_sequence_t *sequence = calloc(1U, sizeof(*sequence));
    if (sequence == NULL) return Q36_ERR_MEMORY;
    memcpy(sequence->output_capture, text.data, text.size_bytes);
    sequence->output_capture_size = (uint32_t)text.size_bytes;
    recognize_tool_calls(sequence);
    *count = sequence->tool_call_count;
    q36_status status = Q36_OK;
    if (sequence->tool_call_count != 0U) {
        const q36_tool_call_storage *stored = &sequence->tool_calls[0];
        name->size_bytes = stored->name_size;
        arguments->size_bytes = stored->arguments_size;
        if (name->capacity_bytes < stored->name_size ||
            arguments->capacity_bytes < stored->arguments_size) status = Q36_ERR_RANGE;
        else {
            memcpy(name->data, sequence->tool_arena + stored->name_offset, stored->name_size);
            memcpy(arguments->data, sequence->tool_arena + stored->arguments_offset,
                   stored->arguments_size);
        }
    }
    free(sequence);
    return status;
}

q36_status q36_gate4_test_set_output(q36_sequence_t *sequence, q36_bytes_t text) {
    if (sequence == NULL || text.size_bytes > Q36_OUTPUT_CAPTURE_CAPACITY ||
        (text.size_bytes != 0U && text.data == NULL)) return Q36_ERR_ARGUMENT;
    sequence->output_capture_overflow = false;
    sequence->output_capture_size = (uint32_t)text.size_bytes;
    if (text.size_bytes != 0U) memcpy(sequence->output_capture, text.data, text.size_bytes);
    recognize_tool_calls(sequence);
    return Q36_OK;
}
#endif

q36_status_t q36_sequence_generate(q36_sequence_t *sequence,
                                   const q36_generation_request_t *request,
                                   q36_generation_result_t *result,
                                   q36_diagnostic_t *diagnostic) {
    q36_status_t public_status = sequence_begin(sequence, Q36_SEQUENCE_GENERATE, diagnostic);
    if (public_status != Q36_STATUS_OK) return public_status;
    q36_status status = validate_generation_request(request, result);
    const float *logits = NULL;
    uint32_t vocabulary_size = 0U, eos_token = 0U;
    q36_resource_plan_t plan = {0};
    uint32_t input_tokens = 0U, logical = 0U, expert_used = 0U;
    if (status == Q36_OK)
        status = q36_model_resource_plan_internal(sequence->engine, &plan, &input_tokens,
                                                  &logical, &expert_used);
    uint8_t prefix_storage[128];
    q36_byte_builder prefix = { prefix_storage, 0U, sizeof(prefix_storage) };
    const int64_t reasoning_budget = status == Q36_OK ?
        effective_reasoning_budget(request->config) : Q36_REASONING_BUDGET_UNLIMITED;
    const bool new_chat_assistant = status == Q36_OK &&
        sequence->input_mode == Q36_INPUT_MODE_CHAT &&
        sequence->generation_state != Q36_GENERATION_OPEN;
    const bool live_reasoning = status == Q36_OK &&
        sequence->input_mode == Q36_INPUT_MODE_CHAT &&
        sequence->generation_state == Q36_GENERATION_OPEN &&
        sequence->generation_phase == (uint8_t)Q36_STREAM_PHASE_REASONING;
    const bool transition_possible = reasoning_budget >= 0 &&
        (new_chat_assistant || live_reasoning);
    q36_reasoning_transition transition = {0};
    if (status == Q36_OK && sequence->input_mode == Q36_INPUT_MODE_EMPTY) status = Q36_ERR_ARGUMENT;
    if (status == Q36_OK && sequence->input_mode == Q36_INPUT_MODE_RAW &&
        (reasoning_budget >= 0 ||
         request->config->reasoning_transition_message_utf8.size_bytes != 0U))
        status = Q36_ERR_UNSUPPORTED;
    if (status == Q36_OK && sequence->input_mode == Q36_INPUT_MODE_CHAT &&
        sequence->generation_state == Q36_GENERATION_OPEN &&
        sequence->generation_phase == (uint8_t)Q36_STREAM_PHASE_FINAL &&
        request->config->reasoning_transition_message_utf8.size_bytes != 0U)
        status = Q36_ERR_ARGUMENT;
    if (status == Q36_OK && transition_possible)
        status = reasoning_transition_prepare(sequence, request->config,
                                               new_chat_assistant && reasoning_budget == 0,
                                               &transition);
    if (status == Q36_OK && new_chat_assistant) {
        if (sequence->generation_state == Q36_GENERATION_EOS_NEWLINE_PENDING &&
            !builder_cstring(&prefix, "\n"))
            status = Q36_ERR_MEMORY;
        if (sequence->last_chat_role == (uint32_t)Q36_ROLE_TOOL &&
            !builder_cstring(&prefix, "<|im_end|>\n")) status = Q36_ERR_MEMORY;
        if (status == Q36_OK && !builder_cstring(&prefix, "<|im_start|>assistant\n"))
            status = Q36_ERR_MEMORY;
        if (status == Q36_OK && !builder_cstring(&prefix, "<think>\n")) {
            status = Q36_ERR_MEMORY;
        }
    }
    uint32_t prefix_tokens = 0U, no_visual = 0U;
    const q36_conversation_t no_images = {0};
    if (status == Q36_OK && prefix.size != 0U)
        status = process_formatted_chat(sequence, &no_images,
                                        (q36_bytes_t){ prefix.data, prefix.size }, false,
                                        &no_visual, &prefix_tokens, NULL);
    const uint32_t reserved_transition_tokens = transition_possible ? transition.token_count : 0U;
    if (status == Q36_OK && (input_tokens > plan.effective_context_tokens ||
        prefix_tokens > plan.effective_context_tokens - input_tokens ||
        reserved_transition_tokens > plan.effective_context_tokens - input_tokens - prefix_tokens ||
        request->config->maximum_output_tokens >
            plan.effective_context_tokens - input_tokens - prefix_tokens -
                reserved_transition_tokens))
        status = Q36_ERR_RANGE;
    if (status != Q36_OK) {
        const q36_terminal_winner winner = sequence_terminal(sequence, Q36_SEQUENCE_GENERATE,
                                                             Q36_SEQUENCE_READY);
        const bool concrete_failure = status == Q36_ERR_IO || status == Q36_ERR_FORMAT ||
            status == Q36_ERR_MEMORY;
        if (winner == Q36_TERMINAL_CANCELLATION && !concrete_failure && result != NULL) {
            generation_result_set(result, Q36_FINISH_CANCELLED, input_tokens, 0U, input_tokens);
            api_diagnostic_clear(diagnostic);
            return Q36_STATUS_OK;
        }
        if (winner == Q36_TERMINAL_INCONSISTENT)
            return api_failure(diagnostic, Q36_STATUS_INTERNAL, Q36_STAGE_DECODE,
                               "generation validation terminal state is inconsistent");
        return map_engine_status(status, Q36_STAGE_DECODE, diagnostic);
    }

    bool mutation_started = false;
    uint32_t injected_transition_tokens = 0U;
    if (prefix.size != 0U) {
        status = process_formatted_chat(sequence, &no_images,
                                        (q36_bytes_t){ prefix.data, prefix.size }, true,
                                        &no_visual, NULL, &mutation_started);
        if (status == Q36_OK) {
            input_tokens += prefix_tokens;
            sequence->generation_state = Q36_GENERATION_OPEN;
            sequence->generation_phase = (uint8_t)Q36_STREAM_PHASE_REASONING;
            sequence->generation_control_newlines = 0U;
            sequence->generation_reasoning_sampled = 0U;
            sequence->last_chat_role = (uint32_t)Q36_ROLE_ASSISTANT;
        }
    }
    const bool transition_before_sampling = transition_possible &&
        (reasoning_budget == 0 ||
         (reasoning_budget > 0 && live_reasoning &&
          sequence->generation_reasoning_sampled >= (uint32_t)reasoning_budget));
    if (status == Q36_OK && transition_before_sampling) {
        const bool prefix_transition = new_chat_assistant && reasoning_budget == 0;
        if (!prefix_transition && sequence_cancelled(sequence)) status = Q36_ERR_CANCELLED;
        if (status == Q36_OK)
            status = reasoning_transition_execute(sequence, &transition, &mutation_started);
        if (status == Q36_OK) {
            sequence->generation_phase = (uint8_t)Q36_STREAM_PHASE_FINAL;
            sequence->generation_control_newlines = 0U;
            if (prefix_transition) input_tokens += transition.token_count;
            else injected_transition_tokens = transition.token_count;
        }
    }
    if (status == Q36_OK)
        status = q36_model_generation_state_internal(sequence->engine, &logits,
                                                     &vocabulary_size, &eos_token);
    sequence->output_capture_overflow = false;
    sequence->output_capture_size = 0U;
    sequence->tool_arena_size = 0U;
    sequence->tool_call_count = 0U;
    uint64_t random_state = request->config->seed;
    if (request->config->seed_mode == Q36_SEED_RANDOM) arc4random_buf(&random_state, sizeof(random_state));
    uint32_t generated = 0U, produced = 0U;
    uint32_t final_position = input_tokens + injected_transition_tokens;
    q36_finish_reason_t finish = Q36_FINISH_MAXIMUM_TOKENS;
    bool finished = false, sampler_failure = false;
    q36_stream_state stream = { .pending = sequence->stream_pending,
                                .utf8 = sequence->stream_utf8 };
    bool final_phase_entered = sequence->input_mode == Q36_INPUT_MODE_RAW ||
        sequence->generation_phase == (uint8_t)Q36_STREAM_PHASE_FINAL;
    while (!finished && status == Q36_OK) {
        if (sequence_cancelled(sequence)) { status = Q36_ERR_CANCELLED; break; }
        uint32_t token = 0U;
        status = q36_sampler_sample(logits, vocabulary_size, request->config->temperature,
                                    request->config->top_k, request->config->top_p,
                                    &random_state, sequence->sampler_workspace, &token);
        if (status != Q36_OK) { sampler_failure = true; break; }
        token = gate3_test_token(token, eos_token);
        uint32_t unused_greedy = 0U;
        status = q36_model_forward_token(sequence->engine, token, &unused_greedy);
        if (status != Q36_OK) break;
        mutation_started = true;
        ++final_position;
        if (token == eos_token) {
            finish = Q36_FINISH_EOS;
            finished = true;
        } else if (generation_stop_token(request->config, token)) {
            finish = Q36_FINISH_STOP_TOKEN;
            finished = true;
        } else {
            uint8_t piece[Q36_TOKEN_PIECE_CAPACITY];
            uint32_t piece_size = 0U;
            status = q36_model_token_piece_bytes_internal(sequence->engine, token, NULL, 0U,
                                                           &piece_size);
            if (status == Q36_ERR_RANGE && piece_size <= Q36_TOKEN_PIECE_CAPACITY)
                status = q36_model_token_piece_bytes_internal(sequence->engine, token, piece,
                                                               piece_size, &piece_size);
            else if (status == Q36_OK && piece_size == 0U) status = Q36_OK;
            else if (status == Q36_ERR_RANGE) status = Q36_ERR_MEMORY;
            const uint32_t before_delivery = generated;
            bool stopped = false;
            ++produced;
            const q36_stream_phase_t phase = sequence->input_mode == Q36_INPUT_MODE_RAW ?
                Q36_STREAM_PHASE_FINAL : (q36_stream_phase_t)sequence->generation_phase;
            if (status == Q36_OK && phase == Q36_STREAM_PHASE_REASONING &&
                token == Q36_REASONING_CLOSE_TOKEN) {
                status = stream_finish(sequence, request, &stream, &generated);
                sequence->generation_phase = (uint8_t)Q36_STREAM_PHASE_FINAL;
                sequence->generation_control_newlines = Q36_REASONING_CONTROL_NEWLINES;
                final_phase_entered = true;
                if (status == Q36_OK)
                    status = stream_control_event(sequence, request, &stream, token, &generated);
            } else if (status == Q36_OK && sequence->generation_control_newlines != 0U) {
                status = stream_after_reasoning_close(sequence, request, &stream, token,
                                                      piece, piece_size, &generated, &stopped);
            } else if (status == Q36_OK) {
                if (phase == Q36_STREAM_PHASE_REASONING)
                    ++sequence->generation_reasoning_sampled;
                status = stream_token(sequence, request, &stream, token, piece, piece_size, phase,
                                      &generated, &stopped);
            }
            if (status == Q36_OK && !stopped &&
                sequence->generation_phase == (uint8_t)Q36_STREAM_PHASE_REASONING &&
                reasoning_budget > 0 &&
                sequence->generation_reasoning_sampled >= (uint32_t)reasoning_budget) {
                status = stream_finish(sequence, request, &stream, &generated);
                if (status == Q36_OK) status = reasoning_test_checkpoint(1U, sequence);
                if (status == Q36_OK && sequence_cancelled(sequence)) status = Q36_ERR_CANCELLED;
                if (status == Q36_OK)
                    status = reasoning_transition_execute(sequence, &transition, &mutation_started);
                if (status == Q36_OK) {
                    sequence->generation_phase = (uint8_t)Q36_STREAM_PHASE_FINAL;
                    sequence->generation_control_newlines = 0U;
                    injected_transition_tokens = transition.token_count;
                    final_position += transition.token_count;
                    final_phase_entered = true;
                }
            }
            if (generated != before_delivery) gate3_test_checkpoint(1U);
            if (stopped) {
                finish = Q36_FINISH_STOP_STRING;
                finished = true;
            } else if (produced == request->config->maximum_output_tokens) {
                finish = Q36_FINISH_MAXIMUM_TOKENS;
                finished = true;
            }
        }
        if (!finished && status == Q36_OK)
            status = q36_model_generation_state_internal(sequence->engine, &logits,
                                                         &vocabulary_size, &eos_token);
    }

    if (status == Q36_OK)
        status = stream_finish(sequence, request, &stream, &generated);
    if (status == Q36_OK) {
        if (finish == Q36_FINISH_EOS) {
            sequence->generation_state = Q36_GENERATION_EOS_NEWLINE_PENDING;
        }
        recognize_tool_calls(sequence);
    }
    else if (status == Q36_ERR_CANCELLED) {
        stream.pending_size = 0U;
        stream.has_pending_token = false;
        sequence->tool_call_count = 0U;
        sequence->tool_arena_size = 0U;
    }

    const bool concrete_failure = status != Q36_OK && status != Q36_ERR_CANCELLED;
    const unsigned terminal_target = concrete_failure && mutation_started ?
        Q36_SEQUENCE_FAILED : Q36_SEQUENCE_READY;
    const q36_terminal_winner winner = sequence_terminal(sequence, Q36_SEQUENCE_GENERATE,
                                                         terminal_target);
    if (winner == Q36_TERMINAL_INCONSISTENT)
        return api_failure(diagnostic, Q36_STATUS_INTERNAL, Q36_STAGE_DECODE,
                           "generation terminal state is inconsistent");
    if (concrete_failure) {
        if (sampler_failure)
            return api_failure(diagnostic, Q36_STATUS_INTERNAL, Q36_STAGE_DECODE,
                               "non-finite or invalid model logits");
        return map_engine_status(status, Q36_STAGE_DECODE, diagnostic);
    }
    if (status == Q36_ERR_CANCELLED || winner == Q36_TERMINAL_CANCELLATION) {
        generation_result_set(result, Q36_FINISH_CANCELLED, input_tokens, generated, final_position);
        result->replaced_invalid_final_utf8 = stream.replaced_invalid;
        result->reasoning_tokens = stream.reasoning_tokens;
        result->final_answer_tokens = stream.final_tokens;
        result->control_tokens = stream.control_tokens;
        result->injected_transition_tokens = injected_transition_tokens;
        result->final_phase_entered = final_phase_entered;
        api_diagnostic_clear(diagnostic);
        return Q36_STATUS_OK;
    }
    generation_result_set(result, finish, input_tokens, generated, final_position);
    result->replaced_invalid_final_utf8 = stream.replaced_invalid;
    result->reasoning_tokens = stream.reasoning_tokens;
    result->final_answer_tokens = stream.final_tokens;
    result->control_tokens = stream.control_tokens;
    result->injected_transition_tokens = injected_transition_tokens;
    result->final_phase_entered = final_phase_entered;
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

q36_status_t q36_sequence_tool_call_count(const q36_sequence_t *sequence,
                                          size_t *count) {
    if (sequence == NULL || count == NULL) return Q36_STATUS_INVALID_ARGUMENT;
    const unsigned kind = atomic_load(&sequence->operation_control) & Q36_SEQUENCE_KIND_MASK;
    if (kind == Q36_SEQUENCE_FAILED) return Q36_STATUS_INVALID_STATE;
    if (kind != Q36_SEQUENCE_READY) return Q36_STATUS_BUSY;
    *count = sequence->tool_call_count;
    return Q36_STATUS_OK;
}

q36_status_t q36_sequence_tool_call(const q36_sequence_t *sequence,
                                    size_t index,
                                    q36_tool_call_t *tool_call) {
    if (sequence == NULL || tool_call == NULL) return Q36_STATUS_INVALID_ARGUMENT;
    const unsigned kind = atomic_load(&sequence->operation_control) & Q36_SEQUENCE_KIND_MASK;
    if (kind == Q36_SEQUENCE_FAILED) return Q36_STATUS_INVALID_STATE;
    if (kind != Q36_SEQUENCE_READY) return Q36_STATUS_BUSY;
    if (index >= sequence->tool_call_count) return Q36_STATUS_INVALID_ARGUMENT;
    const q36_tool_call_storage *stored = &sequence->tool_calls[index];
    const q36_tool_call_t result = {
        { NULL, 0U },
        { sequence->tool_arena + stored->name_offset, stored->name_size },
        { sequence->tool_arena + stored->arguments_offset, stored->arguments_size }
    };
    *tool_call = result;
    return Q36_STATUS_OK;
}

q36_status_t q36_sequence_metrics(const q36_sequence_t *sequence,
                                  q36_runtime_metrics_t *metrics) {
    if (sequence == NULL || metrics == NULL) return Q36_STATUS_INVALID_ARGUMENT;
    const unsigned control = atomic_load(&sequence->operation_control);
    if ((control & Q36_SEQUENCE_KIND_MASK) == Q36_SEQUENCE_FAILED) return Q36_STATUS_INVALID_STATE;
    if ((control & Q36_SEQUENCE_KIND_MASK) != Q36_SEQUENCE_READY) return Q36_STATUS_BUSY;
    q36_metrics legacy = {0};
    q36_resource_plan_t plan = {0};
    uint32_t physical = 0U, logical = 0U, used = 0U;
    if (q36_model_get_metrics(sequence->engine, &legacy) != Q36_OK ||
        q36_model_resource_plan_internal(sequence->engine, &plan, &physical, &logical, &used) != Q36_OK)
        return Q36_STATUS_INTERNAL;
    memset(metrics, 0, sizeof(*metrics));
    metrics->accounted_allocation_bytes = plan.accounted_allocation_bytes;
    metrics->current_physical_footprint_bytes = legacy.current_footprint;
    metrics->peak_physical_footprint_bytes = legacy.peak_footprint;
    metrics->swapins_delta_pages = legacy.swapins_delta;
    metrics->swapouts_delta_pages = legacy.swapouts_delta;
    metrics->pageouts_delta_pages = legacy.pageouts_delta;
    metrics->throttled_delta_pages = legacy.throttled_pages_delta;
    metrics->physical_position_tokens = physical;
    metrics->logical_rope_position = logical;
    metrics->routed_expert_slots = plan.routed_expert_slots;
    metrics->routed_expert_slots_used = used;
    metrics->last_image_visual_tokens = sequence->last_image_visual_tokens;
    metrics->visual_tokens_in_context = sequence->visual_tokens_in_context;
    return Q36_STATUS_OK;
}

q36_status_t q36_sequence_reset(q36_sequence_t *sequence) {
    if (sequence == NULL) return Q36_STATUS_INVALID_ARGUMENT;
    unsigned control = atomic_load(&sequence->operation_control);
    for (;;) {
        const unsigned kind = control & Q36_SEQUENCE_KIND_MASK;
        if (kind != Q36_SEQUENCE_READY && kind != Q36_SEQUENCE_FAILED) return Q36_STATUS_BUSY;
        if (atomic_compare_exchange_weak(&sequence->operation_control, &control,
                                         Q36_SEQUENCE_RESETTING)) break;
    }
    const q36_status status = q36_model_reset(sequence->engine);
    if (status == Q36_OK) {
        sequence->last_image_visual_tokens = 0U;
        sequence->visual_tokens_in_context = 0U;
        sequence_clear_text_state(sequence);
        atomic_store(&sequence->operation_control, Q36_SEQUENCE_READY);
        return Q36_STATUS_OK;
    }
    atomic_store(&sequence->operation_control, Q36_SEQUENCE_FAILED);
    return map_engine_status(status, Q36_STAGE_PREFILL, NULL);
}

q36_status_t q36_sequence_cancel(q36_sequence_t *sequence) {
    if (sequence == NULL) return Q36_STATUS_INVALID_ARGUMENT;
    unsigned control = atomic_load(&sequence->operation_control);
    for (;;) {
        const unsigned kind = control & Q36_SEQUENCE_KIND_MASK;
        if (kind != Q36_SEQUENCE_RESTORE_TOKENS && kind != Q36_SEQUENCE_RESTORE_CHAT &&
            kind != Q36_SEQUENCE_APPEND && kind != Q36_SEQUENCE_GENERATE)
            return Q36_STATUS_INVALID_STATE;
        if ((control & Q36_SEQUENCE_CANCEL_BIT) != 0U) {
            return Q36_STATUS_OK;
        }
        if (atomic_compare_exchange_weak(&sequence->operation_control, &control,
                                         control | Q36_SEQUENCE_CANCEL_BIT)) {
            if (kind != Q36_SEQUENCE_GENERATE) q36_model_cancel(sequence->engine);
            (void)atomic_fetch_or(&sequence->operation_control, Q36_SEQUENCE_CANCEL_DELIVERED_BIT);
            return Q36_STATUS_OK;
        }
    }
}

q36_status_t q36_sequence_destroy(q36_sequence_t *sequence,
                                  q36_diagnostic_t *diagnostic) {
    if (sequence == NULL)
        return api_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_NONE,
                           "sequence is required");
    const unsigned kind = atomic_load(&sequence->operation_control) & Q36_SEQUENCE_KIND_MASK;
    if (kind != Q36_SEQUENCE_READY && kind != Q36_SEQUENCE_FAILED)
        return api_failure(diagnostic, Q36_STATUS_BUSY, Q36_STAGE_NONE,
                           "sequence operation is active");
    q36_model_t *owner = sequence->owner;
    q36_vision_close(sequence->vision);
    q36_model_close(sequence->engine);
    if (owner != NULL && owner->sequence == sequence) owner->sequence = NULL;
    free(sequence->operation_workspace);
    free(sequence);
    api_diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

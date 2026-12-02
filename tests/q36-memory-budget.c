#include "q36.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static q36_status_t plan_for(uint64_t budget, uint32_t context,
                             q36_vision_mode_t vision, q36_resource_plan_t *plan,
                             q36_diagnostic_t *diagnostic) {
    const q36_model_config_t model = { .release_directory = "/validated/release",
                                       .memory_budget_bytes = budget };
    const q36_sequence_config_t sequence = { .context_capacity_tokens = context,
                                             .vision_mode = vision };
    const q36_plan_request_t request = { .model = &model, .sequence = &sequence };
    return q36_resource_plan(&request, plan, diagnostic);
}

static int require(int condition, const char *message) {
    if (condition) return 0;
    (void)fprintf(stderr, "resource planner: %s\n", message);
    return 1;
}

int main(void) {
    q36_resource_plan_t text = {0};
    q36_diagnostic_t diagnostic = {0};
    q36_status_t status = plan_for(UINT64_C(30000000000), 0U,
                                   Q36_VISION_DISABLED, &text, &diagnostic);
    if (status == Q36_STATUS_UNSUPPORTED_DEVICE) {
        q36_support_report_t support = {0};
        (void)q36_support_query(&support, NULL);
        (void)printf("resource_plan status=skipped reason=unsupported_device macos=%u.%u "
                     "required=%" PRIu64 " available=%" PRIu64 " device=%s\n",
                     support.macos_major, support.macos_minor, support.required_capabilities,
                     support.available_capabilities, support.device_name);
        return 0;
    }
    if (require(status == Q36_STATUS_OK, "30 GB text plan failed") ||
        require(text.requested_context_tokens == 0U, "default request was not preserved") ||
        require(text.effective_context_tokens == Q36_CONTEXT_DEFAULT_TOKENS,
                "default context was not applied") ||
        require(text.q4_kv_bytes == UINT64_C(5760) * text.effective_context_tokens,
                "Q4 K/V equation is incorrect") ||
        require(text.attention_scratch_bytes == UINT64_C(64) * text.effective_context_tokens,
                "attention equation is incorrect") ||
        require(text.opaque_runtime_reserve_bytes == UINT64_C(536870912),
                "opaque reserve is incorrect") ||
        require(text.committed_budget_bytes == text.accounted_allocation_bytes +
                    text.opaque_runtime_reserve_bytes,
                "committed equation is incorrect") ||
        require(text.unused_budget_bytes == text.budget_bytes - text.committed_budget_bytes,
                "unused equation is incorrect") ||
        require(text.execution_regime == Q36_EXECUTION_RESIDENT &&
                    text.routed_expert_slots == 10240U,
                "resident feasibility did not select all experts")) return 1;

    q36_resource_plan_t aligned = {0};
    status = plan_for(UINT64_C(14000000000), 1025U, Q36_VISION_DISABLED,
                      &aligned, &diagnostic);
    if (require(status == Q36_STATUS_OK, "aligned constrained plan failed") ||
        require(aligned.effective_context_tokens == 1280U,
                "context was not aligned upward") ||
        require(aligned.execution_regime == Q36_EXECUTION_CONSTRAINED,
                "14 GB plan was not constrained") ||
        require(aligned.routed_expert_slots >= 256U && aligned.routed_expert_slots < 10240U,
                "constrained expert capacity is out of bounds")) return 1;

    q36_resource_plan_t vision = {0};
    status = plan_for(UINT64_C(14000000000), 1025U, Q36_VISION_ENABLED,
                      &vision, &diagnostic);
    if (require(status == Q36_STATUS_OK, "vision plan failed") ||
        require(vision.sequence_state_bytes == aligned.sequence_state_bytes + UINT64_C(71232),
                "vision host accounting is incorrect") ||
        require(vision.projector_resident_bytes == UINT64_C(614174528),
                "projector accounting is incorrect") ||
        require(vision.vision_workspace_bytes == UINT64_C(111804416),
                "vision workspace accounting is incorrect") ||
        require(vision.maximum_visual_tokens_per_image == 512U,
                "vision token bound is incorrect")) return 1;

    q36_resource_plan_t unused = {0};
    status = plan_for(UINT64_C(14000000000), 1023U, Q36_VISION_DISABLED,
                      &unused, &diagnostic);
    if (require(status == Q36_STATUS_INVALID_ARGUMENT, "sub-minimum context was accepted")) return 1;
    status = plan_for(UINT64_C(14000000000), Q36_CONTEXT_MAX_TOKENS + 1U,
                      Q36_VISION_DISABLED, &unused, &diagnostic);
    if (require(status == Q36_STATUS_INVALID_ARGUMENT, "over-maximum context was accepted")) return 1;
    status = plan_for(UINT64_C(30000000000), Q36_CONTEXT_MAX_TOKENS,
                      Q36_VISION_DISABLED, &unused, &diagnostic);
    if (require(status == Q36_STATUS_OK &&
                    unused.effective_context_tokens == Q36_CONTEXT_MAX_TOKENS &&
                    unused.q4_kv_bytes == UINT64_C(5760) * Q36_CONTEXT_MAX_TOKENS,
                "maximum context plan or Q4 addressing size is incorrect")) return 1;

    status = plan_for(1U, 4096U, Q36_VISION_DISABLED, &unused, &diagnostic);
    const uint64_t minimum_budget = diagnostic.required_bytes;
    if (require(status == Q36_STATUS_RESOURCE_LIMIT && minimum_budget > 1U,
                "infeasible plan did not report required bytes")) return 1;
    status = plan_for(minimum_budget, 4096U, Q36_VISION_DISABLED, &unused, &diagnostic);
    if (require(status == Q36_STATUS_OK && unused.routed_expert_slots == 256U,
                "exact minimum did not admit 256 expert slots")) return 1;

    const uint64_t resident_threshold = text.committed_budget_bytes;
    status = plan_for(resident_threshold, Q36_CONTEXT_DEFAULT_TOKENS,
                      Q36_VISION_DISABLED, &unused, &diagnostic);
    if (require(status == Q36_STATUS_OK && unused.execution_regime == Q36_EXECUTION_RESIDENT,
                "resident threshold was not inclusive")) return 1;
    status = plan_for(resident_threshold - 1U, Q36_CONTEXT_DEFAULT_TOKENS,
                      Q36_VISION_DISABLED, &unused, &diagnostic);
    if (require(status == Q36_STATUS_OK && unused.execution_regime == Q36_EXECUTION_CONSTRAINED &&
                    unused.routed_expert_slots >= 256U && unused.routed_expert_slots < 10240U,
                "resident threshold minus one did not select constrained execution")) return 1;

    if (require(strcmp(q36_status_name(Q36_STATUS_BUFFER_TOO_SMALL), "buffer too small") == 0,
                "buffer-too-small public status is not named")) return 1;
    if (require(strcmp(q36_status_name(Q36_STATUS_CANCELLED), "cancelled") == 0,
                "cancelled public status is not named")) return 1;
    (void)printf("resource_plan status=ok min_budget=%" PRIu64
                 " resident_threshold=%" PRIu64 " constrained_slots=%u\n",
                 minimum_budget, resident_threshold, aligned.routed_expert_slots);
    return 0;
}

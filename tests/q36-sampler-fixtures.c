#include "q36_sampler_internal.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

static int require(int condition, const char *message) {
    if (condition) return 0;
    (void)fprintf(stderr, "sampler: %s\n", message);
    return 1;
}

int main(void) {
    const float ranked[4] = {4.0F, 3.0F, 2.0F, 1.0F};
    uint32_t workspace[4];
    uint64_t state = 7U;
    uint32_t token = UINT32_MAX;
    q36_status status = q36_sampler_sample(ranked, 4U, 0.0F, 0U, 0.95F,
                                           NULL, NULL, &token);
    if (require(status == Q36_OK && token == 0U, "temperature-zero greedy vector failed")) return 1;
    const float tied[4] = {2.0F, 2.0F, 1.0F, 0.0F};
    status = q36_sampler_sample(tied, 4U, 0.0F, 4U, 1.0F, &state, workspace, &token);
    if (require(status == Q36_OK && token == 0U, "stable greedy tie ordering failed")) return 1;
    status = q36_sampler_sample(tied, 4U, 1.0F, 1U, 1.0F, &state, workspace, &token);
    if (require(status == Q36_OK && token == 0U, "stable sampled tie ordering failed")) return 1;
    const float ordered[4] = {3.0F, 5.0F, 5.0F, 4.0F};
    status = q36_sampler_sample(ordered, 4U, 1.0F, 3U, 1.0F, &state, workspace, &token);
    if (require(status == Q36_OK && workspace[0] == 1U && workspace[1] == 2U &&
                workspace[2] == 3U, "top-k heap did not preserve exact candidate ordering")) return 1;
    status = q36_sampler_sample(ranked, 4U, 1.0F, 1U, 1.0F, &state, workspace, &token);
    if (require(status == Q36_OK && token == 0U, "top-k vector failed")) return 1;
    status = q36_sampler_sample(ranked, 4U, 1.0F, 4U, 0.01F, &state, workspace, &token);
    if (require(status == Q36_OK && token == 0U, "top-p inclusion vector failed")) return 1;
    const float equal[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    uint64_t first_state = UINT64_C(123456789), second_state = UINT64_C(123456789);
    uint32_t first = UINT32_MAX, second = UINT32_MAX;
    status = q36_sampler_sample(equal, 4U, 0.75F, 4U, 1.0F,
                                &first_state, workspace, &first);
    uint32_t second_workspace[4];
    if (status == Q36_OK)
        status = q36_sampler_sample(equal, 4U, 0.75F, 4U, 1.0F,
                                    &second_state, second_workspace, &second);
    if (require(status == Q36_OK && first == second && first_state == second_state,
                "fixed-seed vector was not reproducible")) return 1;
    const float invalid[2] = {0.0F, NAN};
    status = q36_sampler_sample(invalid, 2U, 1.0F, 2U, 1.0F, &state, workspace, &token);
    if (require(status == Q36_ERR_FORMAT, "non-finite logits were accepted")) return 1;
    const float tiny_temperature[2] = {FLT_MAX, -FLT_MAX};
    status = q36_sampler_sample(tiny_temperature, 2U, FLT_TRUE_MIN, 2U, 1.0F,
                                &state, workspace, &token);
    if (require(status == Q36_OK && token == 0U,
                "very small positive finite temperature was not stable")) return 1;
    (void)printf("sampler status=ok fixed_token=%u fixed_state=%llu\n",
                 first, (unsigned long long)first_state);
    return 0;
}

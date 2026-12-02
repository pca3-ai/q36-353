#include "q36.h"
#include <stdio.h>

/* Run under Metal shader validation: a 512-token GDN dispatch must fit every
   bound resource. This deliberately exceeds the old 256-token buffer limit. */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    uint32_t tokens[512];
    for (uint32_t i = 0U; i < 512U; ++i) tokens[i] = (198U + 7919U * i) % 248320U;
    const q36_model_config_t model_config = {argv[1], UINT64_C(6000000000)};
    const q36_sequence_config_t sequence_config = {4096U, Q36_VISION_DISABLED};
    q36_model_t *model = NULL;
    q36_sequence_creation_t creation = {0};
    q36_diagnostic_t diagnostic = {0};
    q36_status_t status = q36_model_create(&model_config, &model, &diagnostic);
    if (status == Q36_STATUS_OK)
        status = q36_sequence_create(model, &sequence_config, &creation, &diagnostic);
    if (status == Q36_STATUS_OK)
        status = q36_sequence_restore_tokens(creation.sequence, tokens, 512U, &diagnostic);
    q36_runtime_metrics_t metrics = {0};
    if (status == Q36_STATUS_OK) status = q36_sequence_metrics(creation.sequence, &metrics);
    if (creation.sequence != NULL) {
        const q36_status_t cleanup = q36_sequence_destroy(creation.sequence, NULL);
        if (status == Q36_STATUS_OK) status = cleanup;
    }
    if (model != NULL) {
        const q36_status_t cleanup = q36_model_destroy(model, NULL);
        if (status == Q36_STATUS_OK) status = cleanup;
    }
    if (status != Q36_STATUS_OK || metrics.physical_position_tokens != 512U) {
        (void)fprintf(stderr, "workspace fixture: %s stage=%u position=%u\n",
                      q36_status_name(status), diagnostic.stage, metrics.physical_position_tokens);
        return 1;
    }
    (void)printf("workspace fixture: 512-token public restoration completed\n");
    return 0;
}

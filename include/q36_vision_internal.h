#ifndef Q36_VISION_INTERNAL_H
#define Q36_VISION_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "q36_exploration.h"

// Internal Gate V/Gate 1 boundary. Public sequence integration belongs to a later authorized gate.
typedef struct q36_vision q36_vision;

typedef struct q36_decoded_rgb8 {
    const uint8_t * pixels;
    uint32_t width;
    uint32_t height;
    size_t row_bytes;
} q36_decoded_rgb8;

typedef struct q36_vision_result {
    const float * embeddings;
    uint32_t token_count;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t resized_width;
    uint32_t resized_height;
} q36_vision_result;

typedef struct q36_vision_metrics {
    uint64_t projector_file_bytes;
    uint64_t host_bytes;
    uint64_t resident_weight_bytes;
    uint64_t workspace_bytes;
    uint64_t current_footprint_bytes;
    uint64_t peak_footprint_bytes;
    uint32_t raw_patch_count;
    uint32_t visual_token_count;
    double preprocessing_seconds;
    double encoder_seconds;
} q36_vision_metrics;

q36_status q36_vision_open(const char * projector_path, q36_vision ** result);
q36_status q36_vision_open_trusted(const char *projector_path,
                                   const char *metal_source_path,
                                   q36_vision **result);
q36_status q36_vision_encode_request(q36_vision * vision,
                                     const q36_decoded_rgb8 * images,
                                     uint32_t image_count,
                                     q36_vision_result * result);
q36_status q36_vision_query_request(const q36_decoded_rgb8 * image,
                                    uint32_t * token_count,
                                    uint32_t * grid_width,
                                    uint32_t * grid_height);
q36_status q36_vision_get_metrics(q36_vision * vision, q36_vision_metrics * metrics);
void q36_vision_close(q36_vision * vision);

q36_status q36_gate_v_prefill_embeddings(q36_model * model,
                                         const float * embeddings,
                                         uint32_t token_count,
                                         uint32_t grid_width,
                                         uint32_t grid_height);

#endif

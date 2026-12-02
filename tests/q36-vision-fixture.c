#include "q36_vision_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t hash_bytes(const void * data, size_t size) {
    const uint8_t * bytes = data;
    uint64_t hash = UINT64_C(1469598103934665603);
    for (size_t i = 0U; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        (void) fprintf(stderr, "usage: %s PROJECTOR.gguf\n", argv[0]);
        return 2;
    }
    enum { WIDTH = 96, HEIGHT = 64 };
    uint8_t pixels[WIDTH * HEIGHT * 3U];
    for (uint32_t y = 0U; y < HEIGHT; ++y) {
        for (uint32_t x = 0U; x < WIDTH; ++x) {
            const size_t base = ((size_t) y * WIDTH + x) * 3U;
            pixels[base] = (uint8_t) ((x * 5U + y) & 255U);
            pixels[base + 1U] = (uint8_t) ((x + y * 7U) & 255U);
            pixels[base + 2U] = (uint8_t) ((x * 3U + y * 11U) & 255U);
        }
    }
    q36_vision * vision = NULL;
    q36_status status = q36_vision_open(argv[1], &vision);
    if (status != Q36_OK) {
        (void) fprintf(stderr, "vision_open_status=%d\n", status);
        return 1;
    }
    const q36_decoded_rgb8 image = { pixels, WIDTH, HEIGHT, WIDTH * 3U };
    q36_vision_result first;
    status = q36_vision_encode_request(vision, &image, 1U, &first);
    if (status != Q36_OK || first.embeddings == NULL || first.token_count == 0U ||
        first.token_count != first.grid_width * first.grid_height) {
        (void) fprintf(stderr, "first_encode_status=%d tokens=%u grid=%ux%u\n",
                       status, first.token_count, first.grid_width, first.grid_height);
        q36_vision_close(vision);
        return 1;
    }
    const size_t embedding_bytes = (size_t) first.token_count * 2048U * sizeof(float);
    float * copy = malloc(embedding_bytes);
    if (copy == NULL) {
        q36_vision_close(vision);
        return 1;
    }
    memcpy(copy, first.embeddings, embedding_bytes);
    for (size_t i = 0U; i < embedding_bytes / sizeof(float); ++i) {
        if (!isfinite(copy[i])) {
            (void) fprintf(stderr, "nonfinite_embedding=%zu\n", i);
            free(copy); q36_vision_close(vision); return 1;
        }
    }
    q36_vision_metrics before_invalid;
    (void) q36_vision_get_metrics(vision, &before_invalid);
    q36_vision_result sentinel = { (const float *) (uintptr_t) 1U, 7U, 8U, 9U, 10U, 11U };
    status = q36_vision_encode_request(vision, &image, 2U, &sentinel);
    q36_vision_metrics after_invalid;
    (void) q36_vision_get_metrics(vision, &after_invalid);
    if (status != Q36_ERR_ARGUMENT || sentinel.embeddings != (const float *) (uintptr_t) 1U ||
        sentinel.token_count != 7U || before_invalid.workspace_bytes != after_invalid.workspace_bytes ||
        before_invalid.visual_token_count != after_invalid.visual_token_count) {
        (void) fprintf(stderr, "multiple_image_mutation_status=%d\n", status);
        free(copy); q36_vision_close(vision); return 1;
    }
    q36_decoded_rgb8 invalid = image;
    invalid.row_bytes = WIDTH * 3U - 1U;
    status = q36_vision_encode_request(vision, &invalid, 1U, &sentinel);
    (void) q36_vision_get_metrics(vision, &after_invalid);
    if (status != Q36_ERR_ARGUMENT || before_invalid.workspace_bytes != after_invalid.workspace_bytes ||
        before_invalid.visual_token_count != after_invalid.visual_token_count) {
        (void) fprintf(stderr, "invalid_layout_mutation_status=%d\n", status);
        free(copy); q36_vision_close(vision); return 1;
    }
    invalid = image;
    invalid.row_bytes = SIZE_MAX;
    status = q36_vision_encode_request(vision, &invalid, 1U, &sentinel);
    (void) q36_vision_get_metrics(vision, &after_invalid);
    if (status != Q36_ERR_ARGUMENT || before_invalid.workspace_bytes != after_invalid.workspace_bytes ||
        before_invalid.visual_token_count != after_invalid.visual_token_count) {
        (void) fprintf(stderr, "overflow_stride_mutation_status=%d\n", status);
        free(copy); q36_vision_close(vision); return 1;
    }
    q36_vision_result second;
    status = q36_vision_encode_request(vision, &image, 1U, &second);
    if (status != Q36_OK || second.token_count != first.token_count ||
        memcmp(copy, second.embeddings, embedding_bytes) != 0) {
        (void) fprintf(stderr, "determinism_status=%d\n", status);
        free(copy); q36_vision_close(vision); return 1;
    }
    q36_vision_metrics metrics;
    (void) q36_vision_get_metrics(vision, &metrics);
    (void) printf("vision_fixture=ok tokens=%u grid=%ux%u resized=%ux%u hash=%016llx "
                  "weights=%llu workspace=%llu preprocess_s=%.6f encode_s=%.6f footprint=%llu peak=%llu\n",
                  second.token_count, second.grid_width, second.grid_height,
                  second.resized_width, second.resized_height,
                  (unsigned long long) hash_bytes(second.embeddings, embedding_bytes),
                  (unsigned long long) metrics.resident_weight_bytes,
                  (unsigned long long) metrics.workspace_bytes,
                  metrics.preprocessing_seconds, metrics.encoder_seconds,
                  (unsigned long long) metrics.current_footprint_bytes,
                  (unsigned long long) metrics.peak_footprint_bytes);
    free(copy);
    q36_vision_close(vision);
    return 0;
}

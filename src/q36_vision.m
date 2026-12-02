#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

#ifdef Q36_PRODUCTION
static int q36_discard_output(FILE *stream, const char *format, ...) {
    (void)stream; (void)format; return 0;
}
#define fprintf q36_discard_output
#endif
#import <mach/mach.h>

#include "q36_vision_internal.h"
#include "q36_sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    Q36_VISION_EMBED = 1152,
    Q36_VISION_FFN = 4304,
    Q36_VISION_QKV = 3456,
    Q36_VISION_PROJECT = 2048,
    Q36_VISION_LAYERS = 27,
    Q36_VISION_PATCH = 16,
    Q36_VISION_MERGE = 2,
    Q36_VISION_MIN_TOKENS = 64,
    Q36_VISION_MAX_TOKENS = 512,
    Q36_VISION_MAX_PATCHES = Q36_VISION_MAX_TOKENS * Q36_VISION_MERGE * Q36_VISION_MERGE,
    Q36_VISION_MAX_EDGE = 16384
};

enum q36_vision_pipeline {
    VP_MATMUL_Q8,
    VP_MATMUL_F16,
    VP_PATCH,
    VP_NORM,
    VP_BIAS,
    VP_ROPE,
    VP_ATTN,
    VP_ADD,
    VP_GELU,
    VP_MERGE,
    VP_COUNT
};

enum q36_vision_workspace {
    VW_PIXELS,
    VW_HIDDEN,
    VW_NORM,
    VW_ATTN,
    VW_QKV,
    VW_FFN,
    VW_MERGED,
    VW_OUTPUT,
    VW_COUNT
};

typedef struct q36_matmul_params {
    uint32_t input_count;
    uint32_t output_count;
    uint32_t token_count;
    uint32_t row_bytes;
} q36_matmul_params;

typedef struct q36_vision_patch_params {
    uint32_t width;
    uint32_t height;
    uint32_t patches_x;
    uint32_t patches_y;
} q36_vision_patch_params;

typedef struct q36_vision_layer {
    const q36_tensor_info * ln1_w;
    const q36_tensor_info * ln1_b;
    const q36_tensor_info * qkv_w;
    const q36_tensor_info * qkv_b;
    const q36_tensor_info * out_w;
    const q36_tensor_info * out_b;
    const q36_tensor_info * ln2_w;
    const q36_tensor_info * ln2_b;
    const q36_tensor_info * up_w;
    const q36_tensor_info * up_b;
    const q36_tensor_info * down_w;
    const q36_tensor_info * down_b;
} q36_vision_layer;

struct q36_vision {
    q36_gguf_index index;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[VP_COUNT];
    id<MTLBuffer> * weights;
    id<MTLBuffer> workspace[VW_COUNT];
    q36_vision_layer layers[Q36_VISION_LAYERS];
    const q36_tensor_info * patch_w0;
    const q36_tensor_info * patch_w1;
    const q36_tensor_info * patch_b;
    const q36_tensor_info * position;
    const q36_tensor_info * post_w;
    const q36_tensor_info * post_b;
    const q36_tensor_info * mm0_w;
    const q36_tensor_info * mm0_b;
    const q36_tensor_info * mm2_w;
    const q36_tensor_info * mm2_b;
    uint64_t resident_bytes;
    uint64_t workspace_bytes;
    uint64_t peak_footprint;
    uint32_t raw_patches;
    uint32_t visual_tokens;
    double preprocess_seconds;
    double encode_seconds;
};

static const uint8_t q36_projector_sha256[32] = {
    0x90U,0x4cU,0xbfU,0x8cU,0x8eU,0x87U,0x62U,0x20U,0x06U,0x6aU,0xb3U,0xbfU,0x67U,0x6cU,0x7eU,0xfaU,
    0x40U,0xf3U,0xdaU,0x37U,0x22U,0x76U,0xfdU,0xafU,0x8bU,0x01U,0xd2U,0xfbU,0x2aU,0x37U,0xa5U,0x1dU
};

static uint64_t q36_vision_footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &count) != KERN_SUCCESS) return UINT64_MAX;
    return info.phys_footprint;
}

static q36_status q36_read_at(int fd, uint64_t offset, void * destination, size_t bytes) {
    size_t complete = 0U;
    while (complete < bytes) {
        const ssize_t count = pread(fd, (uint8_t *) destination + complete, bytes - complete,
                                    (off_t) (offset + (uint64_t) complete));
        if (count < 0) {
            if (errno == EINTR) continue;
            return Q36_ERR_IO;
        }
        if (count == 0) return Q36_ERR_IO;
        complete += (size_t) count;
    }
    return Q36_OK;
}

static bool q36_tensor_shape(const q36_tensor_info * tensor, uint32_t type,
                             uint32_t dims, const uint64_t * shape) {
    if (tensor == NULL || tensor->type != type || tensor->dimension_count != dims) return false;
    for (uint32_t i = 0U; i < dims; ++i) if (tensor->dimensions[i] != shape[i]) return false;
    return true;
}

static const q36_tensor_info * q36_vtensor(q36_vision * vision, const char * name) {
    return q36_gguf_find(&vision->index, name);
}

static bool q36_validate_layer(q36_vision * vision, uint32_t layer) {
    char name[64];
    q36_vision_layer * v = &vision->layers[layer];
#define Q36_VISION_FIND(field, suffix) do { \
    (void) snprintf(name, sizeof(name), "v.blk.%u.%s", layer, suffix); \
    v->field = q36_vtensor(vision, name); \
} while (0)
    Q36_VISION_FIND(ln1_w, "ln1.weight");
    Q36_VISION_FIND(ln1_b, "ln1.bias");
    Q36_VISION_FIND(qkv_w, "attn_qkv.weight");
    Q36_VISION_FIND(qkv_b, "attn_qkv.bias");
    Q36_VISION_FIND(out_w, "attn_out.weight");
    Q36_VISION_FIND(out_b, "attn_out.bias");
    Q36_VISION_FIND(ln2_w, "ln2.weight");
    Q36_VISION_FIND(ln2_b, "ln2.bias");
    Q36_VISION_FIND(up_w, "ffn_up.weight");
    Q36_VISION_FIND(up_b, "ffn_up.bias");
    Q36_VISION_FIND(down_w, "ffn_down.weight");
    Q36_VISION_FIND(down_b, "ffn_down.bias");
#undef Q36_VISION_FIND
    const uint64_t vec[] = { Q36_VISION_EMBED };
    const uint64_t ffn[] = { Q36_VISION_FFN };
    const uint64_t qkv[] = { Q36_VISION_QKV };
    const uint64_t qkv_w[] = { Q36_VISION_EMBED, Q36_VISION_QKV };
    const uint64_t square[] = { Q36_VISION_EMBED, Q36_VISION_EMBED };
    const uint64_t up[] = { Q36_VISION_EMBED, Q36_VISION_FFN };
    const uint64_t down[] = { Q36_VISION_FFN, Q36_VISION_EMBED };
    return q36_tensor_shape(v->ln1_w, 0U, 1U, vec) && q36_tensor_shape(v->ln1_b, 0U, 1U, vec) &&
           q36_tensor_shape(v->qkv_w, 8U, 2U, qkv_w) && q36_tensor_shape(v->qkv_b, 0U, 1U, qkv) &&
           q36_tensor_shape(v->out_w, 8U, 2U, square) && q36_tensor_shape(v->out_b, 0U, 1U, vec) &&
           q36_tensor_shape(v->ln2_w, 0U, 1U, vec) && q36_tensor_shape(v->ln2_b, 0U, 1U, vec) &&
           q36_tensor_shape(v->up_w, 8U, 2U, up) && q36_tensor_shape(v->up_b, 0U, 1U, ffn) &&
           q36_tensor_shape(v->down_w, 1U, 2U, down) && q36_tensor_shape(v->down_b, 0U, 1U, vec);
}

static bool q36_validate_schema(q36_vision * vision) {
    vision->patch_w0 = q36_vtensor(vision, "v.patch_embd.weight");
    vision->patch_w1 = q36_vtensor(vision, "v.patch_embd.weight.1");
    vision->patch_b = q36_vtensor(vision, "v.patch_embd.bias");
    vision->position = q36_vtensor(vision, "v.position_embd.weight");
    vision->post_w = q36_vtensor(vision, "v.post_ln.weight");
    vision->post_b = q36_vtensor(vision, "v.post_ln.bias");
    vision->mm0_w = q36_vtensor(vision, "mm.0.weight");
    vision->mm0_b = q36_vtensor(vision, "mm.0.bias");
    vision->mm2_w = q36_vtensor(vision, "mm.2.weight");
    vision->mm2_b = q36_vtensor(vision, "mm.2.bias");
    const uint64_t patch[] = { 16U, 16U, 3U, Q36_VISION_EMBED };
    const uint64_t vec[] = { Q36_VISION_EMBED };
    const uint64_t pos[] = { Q36_VISION_EMBED, 2304U };
    const uint64_t mm0[] = { 4608U, 4608U };
    const uint64_t mm0b[] = { 4608U };
    const uint64_t mm2[] = { 4608U, Q36_VISION_PROJECT };
    const uint64_t mm2b[] = { Q36_VISION_PROJECT };
    if (!q36_tensor_shape(vision->patch_w0, 0U, 4U, patch) || !q36_tensor_shape(vision->patch_w1, 0U, 4U, patch) ||
        !q36_tensor_shape(vision->patch_b, 0U, 1U, vec) || !q36_tensor_shape(vision->position, 0U, 2U, pos) ||
        !q36_tensor_shape(vision->post_w, 0U, 1U, vec) || !q36_tensor_shape(vision->post_b, 0U, 1U, vec) ||
        !q36_tensor_shape(vision->mm0_w, 8U, 2U, mm0) || !q36_tensor_shape(vision->mm0_b, 0U, 1U, mm0b) ||
        !q36_tensor_shape(vision->mm2_w, 8U, 2U, mm2) || !q36_tensor_shape(vision->mm2_b, 0U, 1U, mm2b)) return false;
    for (uint32_t layer = 0U; layer < Q36_VISION_LAYERS; ++layer)
        if (!q36_validate_layer(vision, layer)) return false;
    return true;
}

static id<MTLBuffer> q36_weight(q36_vision * vision, const q36_tensor_info * tensor) {
    if (tensor == NULL) return nil;
    const uint64_t item = (uint64_t) (tensor - vision->index.tensors);
    return item < vision->index.tensor_count ? vision->weights[item] : nil;
}

static q36_status q36_encode_matmul(q36_vision * vision, id<MTLComputeCommandEncoder> encoder,
                                    const q36_tensor_info * tensor, uint32_t token_count,
                                    id<MTLBuffer> input, id<MTLBuffer> output) {
    if (tensor == NULL || tensor->dimension_count != 2U || tensor->dimensions[0] > UINT32_MAX ||
        tensor->dimensions[1] > UINT32_MAX || token_count == 0U) return Q36_ERR_FORMAT;
    const uint32_t input_count = (uint32_t) tensor->dimensions[0];
    const uint32_t output_count = (uint32_t) tensor->dimensions[1];
    uint32_t row_bytes = 0U;
    enum q36_vision_pipeline slot = VP_MATMUL_Q8;
    if (tensor->type == 8U && input_count % 32U == 0U) row_bytes = input_count / 32U * 34U;
    else if (tensor->type == 1U && input_count <= UINT32_MAX / 2U) { row_bytes = input_count * 2U; slot = VP_MATMUL_F16; }
    else return Q36_ERR_FORMAT;
    q36_matmul_params p = { input_count, output_count, token_count, row_bytes };
    [encoder setComputePipelineState:vision->pipeline[slot]];
    [encoder setBuffer:q36_weight(vision, tensor) offset:0U atIndex:0U];
    [encoder setBuffer:input offset:0U atIndex:1U];
    [encoder setBuffer:output offset:0U atIndex:2U];
    [encoder setBytes:&p length:sizeof(p) atIndex:3U];
    [encoder setThreadgroupMemoryLength:4096U atIndex:0U];
    [encoder dispatchThreadgroups:MTLSizeMake((token_count + 127U) / 128U, (output_count + 63U) / 64U, 1U)
              threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
    return Q36_OK;
}

static void q36_encode_bias(q36_vision * vision, id<MTLComputeCommandEncoder> encoder,
                            id<MTLBuffer> values, const q36_tensor_info * bias,
                            uint32_t width, uint32_t tokens) {
    const uint32_t shape[2] = { width, tokens };
    [encoder setComputePipelineState:vision->pipeline[VP_BIAS]];
    [encoder setBuffer:values offset:0U atIndex:0U];
    [encoder setBuffer:q36_weight(vision, bias) offset:0U atIndex:1U];
    [encoder setBytes:shape length:sizeof(shape) atIndex:2U];
    [encoder dispatchThreads:MTLSizeMake(width, tokens, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
}

static void q36_encode_norm(q36_vision * vision, id<MTLComputeCommandEncoder> encoder,
                            id<MTLBuffer> input, const q36_tensor_info * weight,
                            const q36_tensor_info * bias, id<MTLBuffer> output,
                            uint32_t tokens) {
    const uint32_t shape[2] = { Q36_VISION_EMBED, tokens };
    [encoder setComputePipelineState:vision->pipeline[VP_NORM]];
    [encoder setBuffer:input offset:0U atIndex:0U];
    [encoder setBuffer:q36_weight(vision, weight) offset:0U atIndex:1U];
    [encoder setBuffer:q36_weight(vision, bias) offset:0U atIndex:2U];
    [encoder setBuffer:output offset:0U atIndex:3U];
    [encoder setBytes:shape length:sizeof(shape) atIndex:4U];
    [encoder setThreadgroupMemoryLength:16U * sizeof(float) atIndex:0U];
    [encoder dispatchThreadgroups:MTLSizeMake(tokens, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
}

static void q36_encode_add(q36_vision * vision, id<MTLComputeCommandEncoder> encoder,
                           id<MTLBuffer> destination, id<MTLBuffer> source, uint32_t count) {
    [encoder setComputePipelineState:vision->pipeline[VP_ADD]];
    [encoder setBuffer:destination offset:0U atIndex:0U];
    [encoder setBuffer:source offset:0U atIndex:1U];
    [encoder setBytes:&count length:sizeof(count) atIndex:2U];
    [encoder dispatchThreads:MTLSizeMake(count, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
}

static q36_status q36_allocate_workspace(q36_vision * vision) {
    const uint64_t sizes[VW_COUNT] = {
        (uint64_t) Q36_VISION_MAX_TOKENS * 32U * 32U * 3U * sizeof(float),
        (uint64_t) Q36_VISION_MAX_PATCHES * Q36_VISION_EMBED * sizeof(float),
        (uint64_t) Q36_VISION_MAX_PATCHES * Q36_VISION_EMBED * sizeof(float),
        (uint64_t) Q36_VISION_MAX_PATCHES * Q36_VISION_EMBED * sizeof(float),
        (uint64_t) Q36_VISION_MAX_PATCHES * Q36_VISION_QKV * sizeof(float),
        (uint64_t) Q36_VISION_MAX_PATCHES * Q36_VISION_FFN * sizeof(float),
        (uint64_t) Q36_VISION_MAX_TOKENS * 4608U * sizeof(float),
        (uint64_t) Q36_VISION_MAX_TOKENS * Q36_VISION_PROJECT * sizeof(float)
    };
    for (uint32_t i = 0U; i < VW_COUNT; ++i) {
        if (sizes[i] > NSUIntegerMax) return Q36_ERR_RANGE;
        vision->workspace[i] = [vision->device newBufferWithLength:(NSUInteger) sizes[i] options:MTLResourceStorageModeShared];
        if (vision->workspace[i] == nil) return Q36_ERR_MEMORY;
        vision->workspace_bytes += sizes[i];
    }
    return Q36_OK;
}

static q36_status q36_set_workspace_shape(q36_vision * vision, uint32_t width, uint32_t height) {
    const uint64_t raw = (uint64_t) (width / Q36_VISION_PATCH) * (height / Q36_VISION_PATCH);
    const uint64_t visual = raw / (Q36_VISION_MERGE * Q36_VISION_MERGE);
    if (raw > Q36_VISION_MAX_PATCHES || visual > Q36_VISION_MAX_TOKENS) return Q36_ERR_RANGE;
    vision->raw_patches = (uint32_t) raw;
    vision->visual_tokens = (uint32_t) visual;
    return Q36_OK;
}

static uint32_t q36_round_factor(float value, uint32_t factor) {
    return (uint32_t) lroundf(value / (float) factor) * factor;
}

static q36_status q36_target_size(const q36_decoded_rgb8 * image, uint32_t * out_width, uint32_t * out_height) {
    if (image == NULL || image->pixels == NULL || image->width == 0U || image->height == 0U ||
        image->width > Q36_VISION_MAX_EDGE || image->height > Q36_VISION_MAX_EDGE ||
        image->row_bytes < (size_t) image->width * 3U) return Q36_ERR_ARGUMENT;
    const size_t final_row_bytes = (size_t) image->width * 3U;
    if (image->height > 1U && image->row_bytes > (SIZE_MAX - final_row_bytes) / (image->height - 1U))
        return Q36_ERR_ARGUMENT;
    const uint32_t factor = Q36_VISION_PATCH * Q36_VISION_MERGE;
    uint32_t width = q36_round_factor((float) image->width, factor);
    uint32_t height = q36_round_factor((float) image->height, factor);
    width = width < factor ? factor : width;
    height = height < factor ? factor : height;
    const uint64_t min_pixels = (uint64_t) Q36_VISION_MIN_TOKENS * factor * factor;
    const uint64_t max_pixels = (uint64_t) Q36_VISION_MAX_TOKENS * factor * factor;
    uint64_t pixels = (uint64_t) width * height;
    if (pixels > max_pixels) {
        const double beta = sqrt((double) image->width * image->height / (double) max_pixels);
        width = (uint32_t) floor((double) image->width / beta / factor) * factor;
        height = (uint32_t) floor((double) image->height / beta / factor) * factor;
        width = width < factor ? factor : width;
        height = height < factor ? factor : height;
    } else if (pixels < min_pixels) {
        const double beta = sqrt((double) min_pixels / ((double) image->width * image->height));
        width = (uint32_t) ceil((double) image->width * beta / factor) * factor;
        height = (uint32_t) ceil((double) image->height * beta / factor) * factor;
    }
    pixels = (uint64_t) width * height;
    if (pixels < min_pixels || pixels > max_pixels || width % factor != 0U || height % factor != 0U) return Q36_ERR_RANGE;
    *out_width = width; *out_height = height;
    return Q36_OK;
}

q36_status q36_vision_query_request(const q36_decoded_rgb8 *image,
                                    uint32_t *token_count,
                                    uint32_t *grid_width,
                                    uint32_t *grid_height) {
    if (token_count == NULL || grid_width == NULL || grid_height == NULL) return Q36_ERR_ARGUMENT;
    uint32_t width = 0U, height = 0U;
    const q36_status status = q36_target_size(image, &width, &height);
    if (status != Q36_OK) return status;
    *grid_width = width / (Q36_VISION_PATCH * Q36_VISION_MERGE);
    *grid_height = height / (Q36_VISION_PATCH * Q36_VISION_MERGE);
    *token_count = *grid_width * *grid_height;
    return Q36_OK;
}

static void q36_preprocess_rgb8(const q36_decoded_rgb8 * image, uint32_t width, uint32_t height, float * output) {
    const float x_ratio = width > 1U ? (float) (image->width - 1U) / (float) (width - 1U) : 0.0f;
    const float y_ratio = height > 1U ? (float) (image->height - 1U) / (float) (height - 1U) : 0.0f;
    const uint64_t plane = (uint64_t) width * height;
    for (uint32_t y = 0U; y < height; ++y) {
        const float sy = (float) y * y_ratio;
        const uint32_t y0 = (uint32_t) sy;
        const uint32_t y1 = y0 + 1U < image->height ? y0 + 1U : y0;
        const float yf = sy - (float) y0;
        const uint8_t * row0 = image->pixels + (size_t) y0 * image->row_bytes;
        const uint8_t * row1 = image->pixels + (size_t) y1 * image->row_bytes;
        for (uint32_t x = 0U; x < width; ++x) {
            const float sx = (float) x * x_ratio;
            const uint32_t x0 = (uint32_t) sx;
            const uint32_t x1 = x0 + 1U < image->width ? x0 + 1U : x0;
            const float xf = sx - (float) x0;
            for (uint32_t c = 0U; c < 3U; ++c) {
                const float a = (float) row0[(size_t) x0 * 3U + c];
                const float b = (float) row0[(size_t) x1 * 3U + c];
                const float d = (float) row1[(size_t) x0 * 3U + c];
                const float e = (float) row1[(size_t) x1 * 3U + c];
                const float value = (a + (b - a) * xf) + ((d + (e - d) * xf) - (a + (b - a) * xf)) * yf;
                output[(uint64_t) c * plane + (uint64_t) y * width + x] = value / 127.5f - 1.0f;
            }
        }
    }
}

static q36_status q36_vision_open_impl(const char *projector_path,
                                       const char *metal_source_path,
                                       bool artifact_is_trusted,
                                       q36_vision **result) {
    if (projector_path == NULL || result == NULL) return Q36_ERR_ARGUMENT;
    *result = NULL;
    q36_vision * vision = calloc(1U, sizeof(*vision));
    if (vision == NULL) return Q36_ERR_MEMORY;
    vision->index.descriptor = -1;
    q36_status status = q36_gguf_open(projector_path, &vision->index);
    if (status != Q36_OK || vision->index.file_size != UINT64_C(614194304) || vision->index.tensor_count != 334U) {
        q36_vision_close(vision); return status == Q36_OK ? Q36_ERR_FORMAT : status;
    }
    if (!artifact_is_trusted) {
        uint8_t digest[32];
        status = q36_sha256_fd(vision->index.descriptor, digest);
        if (status != Q36_OK || memcmp(digest, q36_projector_sha256, sizeof(digest)) != 0) {
            q36_vision_close(vision); return status == Q36_OK ? Q36_ERR_FORMAT : status;
        }
    }
    if (!q36_validate_schema(vision)) { q36_vision_close(vision); return Q36_ERR_FORMAT; }
    vision->device = MTLCreateSystemDefaultDevice();
    vision->queue = [vision->device newCommandQueue];
    if (vision->device == nil || vision->queue == nil) { q36_vision_close(vision); return Q36_ERR_IO; }
    NSError * error = nil;
    NSString *source_path = metal_source_path == NULL ? @"kernels/q36_decode.metal" :
        [NSString stringWithUTF8String:metal_source_path];
    if (metal_source_path != NULL) {
        const int source_descriptor = open(metal_source_path, O_RDONLY | O_CLOEXEC);
        if (source_descriptor < 0 || lseek(source_descriptor, 0, SEEK_SET) < 0) {
            if (source_descriptor >= 0) (void)close(source_descriptor);
            q36_vision_close(vision); return Q36_ERR_IO;
        }
        (void)close(source_descriptor);
    }
    NSString * source = [NSString stringWithContentsOfFile:source_path encoding:NSUTF8StringEncoding error:&error];
    id<MTLLibrary> library = source == nil ? nil : [vision->device newLibraryWithSource:source options:nil error:&error];
    const char * names[VP_COUNT] = { "q36_matmul_q8_0", "q36_matmul_f16", "q36_vision_patch_embed",
        "q36_vision_layer_norm", "q36_vision_add_bias", "q36_vision_qkv_rope", "q36_vision_attention",
        "q36_add_batch", "q36_vision_gelu", "q36_vision_merge" };
    for (uint32_t i = 0U; library != nil && i < VP_COUNT; ++i) {
        id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
        vision->pipeline[i] = function == nil ? nil : [vision->device newComputePipelineStateWithFunction:function error:&error];
        [function release];
        if (vision->pipeline[i] == nil) break;
    }
    [library release];
    if (vision->pipeline[VP_COUNT - 1U] == nil) {
        if (error != nil) (void) fprintf(stderr, "q36 vision Metal setup: %s\n", [[error description] UTF8String]);
        q36_vision_close(vision); return Q36_ERR_IO;
    }
    vision->weights = calloc((size_t) vision->index.tensor_count, sizeof(*vision->weights));
    if (vision->weights == NULL) { q36_vision_close(vision); return Q36_ERR_MEMORY; }
    for (uint64_t i = 0U; i < vision->index.tensor_count; ++i) {
        const q36_tensor_info * tensor = &vision->index.tensors[i];
        if (tensor->byte_count > NSUIntegerMax) { status = Q36_ERR_RANGE; break; }
        vision->weights[i] = [vision->device newBufferWithLength:(NSUInteger) tensor->byte_count options:MTLResourceStorageModeShared];
        if (vision->weights[i] == nil) { status = Q36_ERR_MEMORY; break; }
        status = q36_read_at(vision->index.descriptor, vision->index.data_offset + tensor->relative_offset,
                             [vision->weights[i] contents], (size_t) tensor->byte_count);
        if (status != Q36_OK) break;
        vision->resident_bytes += tensor->byte_count;
    }
    if (status == Q36_OK) status = q36_allocate_workspace(vision);
    if (status != Q36_OK) { q36_vision_close(vision); return status; }
    vision->peak_footprint = q36_vision_footprint();
    *result = vision;
    return Q36_OK;
}

q36_status q36_vision_open(const char *projector_path, q36_vision **result) {
    return q36_vision_open_impl(projector_path, NULL, false, result);
}

q36_status q36_vision_open_trusted(const char *projector_path,
                                   const char *metal_source_path,
                                   q36_vision **result) {
    if (metal_source_path == NULL) return Q36_ERR_ARGUMENT;
    return q36_vision_open_impl(projector_path, metal_source_path, true, result);
}

q36_status q36_vision_encode_request(q36_vision * vision, const q36_decoded_rgb8 * images,
                                     uint32_t image_count, q36_vision_result * result) {
    if (vision == NULL || result == NULL || image_count != 1U || images == NULL) return Q36_ERR_ARGUMENT;
    memset(result, 0, sizeof(*result));
    uint32_t width = 0U, height = 0U;
    q36_status status = q36_target_size(&images[0], &width, &height);
    if (status != Q36_OK) return status;
    status = q36_set_workspace_shape(vision, width, height);
    if (status != Q36_OK) return status;
    const CFAbsoluteTime pre_start = CFAbsoluteTimeGetCurrent();
    q36_preprocess_rgb8(&images[0], width, height, (float *) [vision->workspace[VW_PIXELS] contents]);
    vision->preprocess_seconds = CFAbsoluteTimeGetCurrent() - pre_start;

    id<MTLCommandBuffer> command = [vision->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    const uint32_t patches_x = width / Q36_VISION_PATCH, patches_y = height / Q36_VISION_PATCH;
    const q36_vision_patch_params patch = { width, height, patches_x, patches_y };
    [encoder setComputePipelineState:vision->pipeline[VP_PATCH]];
    [encoder setBuffer:vision->workspace[VW_PIXELS] offset:0U atIndex:0U];
    [encoder setBuffer:q36_weight(vision, vision->patch_w0) offset:0U atIndex:1U];
    [encoder setBuffer:q36_weight(vision, vision->patch_w1) offset:0U atIndex:2U];
    [encoder setBuffer:q36_weight(vision, vision->patch_b) offset:0U atIndex:3U];
    [encoder setBuffer:q36_weight(vision, vision->position) offset:0U atIndex:4U];
    [encoder setBuffer:vision->workspace[VW_HIDDEN] offset:0U atIndex:5U];
    [encoder setBytes:&patch length:sizeof(patch) atIndex:6U];
    [encoder dispatchThreads:MTLSizeMake(Q36_VISION_EMBED, vision->raw_patches, 1U)
          threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
    for (uint32_t layer = 0U; status == Q36_OK && layer < Q36_VISION_LAYERS; ++layer) {
        const q36_vision_layer * v = &vision->layers[layer];
        q36_encode_norm(vision, encoder, vision->workspace[VW_HIDDEN], v->ln1_w, v->ln1_b,
                        vision->workspace[VW_NORM], vision->raw_patches);
        status = q36_encode_matmul(vision, encoder, v->qkv_w, vision->raw_patches,
                                   vision->workspace[VW_NORM], vision->workspace[VW_QKV]);
        if (status != Q36_OK) break;
        q36_encode_bias(vision, encoder, vision->workspace[VW_QKV], v->qkv_b, Q36_VISION_QKV, vision->raw_patches);
        const uint32_t rope_shape[3] = { patches_x, patches_y, vision->raw_patches };
        [encoder setComputePipelineState:vision->pipeline[VP_ROPE]];
        [encoder setBuffer:vision->workspace[VW_QKV] offset:0U atIndex:0U];
        [encoder setBytes:rope_shape length:sizeof(rope_shape) atIndex:1U];
        [encoder dispatchThreads:MTLSizeMake(36U, 16U, vision->raw_patches)
              threadsPerThreadgroup:MTLSizeMake(36U, 1U, 1U)];
        [encoder setComputePipelineState:vision->pipeline[VP_ATTN]];
        [encoder setBuffer:vision->workspace[VW_QKV] offset:0U atIndex:0U];
        [encoder setBuffer:vision->workspace[VW_ATTN] offset:0U atIndex:1U];
        [encoder setBytes:&vision->raw_patches length:sizeof(vision->raw_patches) atIndex:2U];
        [encoder dispatchThreadgroups:MTLSizeMake(16U, vision->raw_patches, 1U)
                  threadsPerThreadgroup:MTLSizeMake(32U, 1U, 1U)];
        status = q36_encode_matmul(vision, encoder, v->out_w, vision->raw_patches,
                                   vision->workspace[VW_ATTN], vision->workspace[VW_NORM]);
        if (status != Q36_OK) break;
        q36_encode_bias(vision, encoder, vision->workspace[VW_NORM], v->out_b, Q36_VISION_EMBED, vision->raw_patches);
        q36_encode_add(vision, encoder, vision->workspace[VW_HIDDEN], vision->workspace[VW_NORM],
                       vision->raw_patches * Q36_VISION_EMBED);
        q36_encode_norm(vision, encoder, vision->workspace[VW_HIDDEN], v->ln2_w, v->ln2_b,
                        vision->workspace[VW_NORM], vision->raw_patches);
        status = q36_encode_matmul(vision, encoder, v->up_w, vision->raw_patches,
                                   vision->workspace[VW_NORM], vision->workspace[VW_FFN]);
        if (status != Q36_OK) break;
        q36_encode_bias(vision, encoder, vision->workspace[VW_FFN], v->up_b, Q36_VISION_FFN, vision->raw_patches);
        const uint32_t ffn_count = vision->raw_patches * Q36_VISION_FFN;
        [encoder setComputePipelineState:vision->pipeline[VP_GELU]];
        [encoder setBuffer:vision->workspace[VW_FFN] offset:0U atIndex:0U];
        [encoder setBytes:&ffn_count length:sizeof(ffn_count) atIndex:1U];
        [encoder dispatchThreads:MTLSizeMake(ffn_count, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
        status = q36_encode_matmul(vision, encoder, v->down_w, vision->raw_patches,
                                   vision->workspace[VW_FFN], vision->workspace[VW_ATTN]);
        if (status != Q36_OK) break;
        q36_encode_bias(vision, encoder, vision->workspace[VW_ATTN], v->down_b, Q36_VISION_EMBED, vision->raw_patches);
        q36_encode_add(vision, encoder, vision->workspace[VW_HIDDEN], vision->workspace[VW_ATTN],
                       vision->raw_patches * Q36_VISION_EMBED);
    }
    if (status == Q36_OK) {
        q36_encode_norm(vision, encoder, vision->workspace[VW_HIDDEN], vision->post_w, vision->post_b,
                        vision->workspace[VW_NORM], vision->raw_patches);
        [encoder setComputePipelineState:vision->pipeline[VP_MERGE]];
        [encoder setBuffer:vision->workspace[VW_NORM] offset:0U atIndex:0U];
        [encoder setBuffer:vision->workspace[VW_MERGED] offset:0U atIndex:1U];
        [encoder setBytes:&vision->visual_tokens length:sizeof(vision->visual_tokens) atIndex:2U];
        [encoder dispatchThreads:MTLSizeMake(4608U, vision->visual_tokens, 1U)
              threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
        status = q36_encode_matmul(vision, encoder, vision->mm0_w, vision->visual_tokens,
                                   vision->workspace[VW_MERGED], vision->workspace[VW_ATTN]);
    }
    if (status == Q36_OK) {
        q36_encode_bias(vision, encoder, vision->workspace[VW_ATTN], vision->mm0_b, 4608U, vision->visual_tokens);
        const uint32_t merger_count = vision->visual_tokens * 4608U;
        [encoder setComputePipelineState:vision->pipeline[VP_GELU]];
        [encoder setBuffer:vision->workspace[VW_ATTN] offset:0U atIndex:0U];
        [encoder setBytes:&merger_count length:sizeof(merger_count) atIndex:1U];
        [encoder dispatchThreads:MTLSizeMake(merger_count, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
        status = q36_encode_matmul(vision, encoder, vision->mm2_w, vision->visual_tokens,
                                   vision->workspace[VW_ATTN], vision->workspace[VW_OUTPUT]);
        if (status == Q36_OK) q36_encode_bias(vision, encoder, vision->workspace[VW_OUTPUT], vision->mm2_b,
                                              Q36_VISION_PROJECT, vision->visual_tokens);
    }
    [encoder endEncoding];
    if (status != Q36_OK) return status;
    const CFAbsoluteTime encode_start = CFAbsoluteTimeGetCurrent();
    [command commit]; [command waitUntilCompleted];
    vision->encode_seconds = CFAbsoluteTimeGetCurrent() - encode_start;
    if ([command status] != MTLCommandBufferStatusCompleted) return Q36_ERR_IO;
    const uint64_t footprint = q36_vision_footprint();
    if (footprint != UINT64_MAX && (vision->peak_footprint == UINT64_MAX || footprint > vision->peak_footprint))
        vision->peak_footprint = footprint;
    *result = (q36_vision_result) {
        .embeddings = (const float *) [vision->workspace[VW_OUTPUT] contents],
        .token_count = vision->visual_tokens,
        .grid_width = patches_x / Q36_VISION_MERGE,
        .grid_height = patches_y / Q36_VISION_MERGE,
        .resized_width = width,
        .resized_height = height
    };
    return Q36_OK;
}

q36_status q36_vision_get_metrics(q36_vision * vision, q36_vision_metrics * metrics) {
    if (vision == NULL || metrics == NULL) return Q36_ERR_ARGUMENT;
    const uint64_t current = q36_vision_footprint();
    if (current != UINT64_MAX && (vision->peak_footprint == UINT64_MAX || current > vision->peak_footprint))
        vision->peak_footprint = current;
    *metrics = (q36_vision_metrics) {
        .projector_file_bytes = vision->index.file_size,
        .host_bytes = sizeof(*vision) + vision->index.tensor_count * sizeof(*vision->index.tensors) +
            vision->index.name_slot_count * sizeof(*vision->index.name_slots) +
            vision->index.tensor_count * sizeof(*vision->weights),
        .resident_weight_bytes = vision->resident_bytes,
        .workspace_bytes = vision->workspace_bytes,
        .current_footprint_bytes = current,
        .peak_footprint_bytes = vision->peak_footprint,
        .raw_patch_count = vision->raw_patches,
        .visual_token_count = vision->visual_tokens,
        .preprocessing_seconds = vision->preprocess_seconds,
        .encoder_seconds = vision->encode_seconds
    };
    return Q36_OK;
}

void q36_vision_close(q36_vision * vision) {
    if (vision == NULL) return;
    for (uint32_t i = 0U; i < VW_COUNT; ++i) [vision->workspace[i] release];
    if (vision->weights != NULL) {
        for (uint64_t i = 0U; i < vision->index.tensor_count; ++i) [vision->weights[i] release];
        free(vision->weights);
    }
    for (uint32_t i = 0U; i < VP_COUNT; ++i) [vision->pipeline[i] release];
    [vision->queue release]; [vision->device release];
    q36_gguf_close(&vision->index);
    free(vision);
}

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    HEAD_COUNT = 16,
    THREAD_COUNT = 256,
    CAPACITY = 768,
    REPETITION_COUNT = 512,
};

static void input_fill(float *scores) {
    for (uint32_t head = 0; head < HEAD_COUNT; ++head) {
        for (uint32_t token = 0; token < CAPACITY; ++token) {
            const float x = (float)((head + 1U) * (token + 3U));
            scores[(size_t)head * CAPACITY + token] =
                3.75F * sinf(x * 0.017F) + 1.25F * cosf(x * 0.0031F) -
                0.0007F * (float)token;
        }
    }
}

static int output_check(const float *input, const float *output, uint32_t length,
                        double *max_abs_error, double *max_sum_error) {
    for (uint32_t head = 0; head < HEAD_COUNT; ++head) {
        const float *source = input + (size_t)head * CAPACITY;
        const float *result = output + (size_t)head * CAPACITY;
        double maximum = -INFINITY;
        for (uint32_t token = 0; token < length; ++token)
            if ((double)source[token] > maximum) maximum = (double)source[token];
        double sum = 0.0;
        for (uint32_t token = 0; token < length; ++token)
            sum += exp((double)source[token] - maximum);
        double output_sum = 0.0;
        for (uint32_t token = 0; token < length; ++token) {
            const double actual = (double)result[token];
            const double reference = exp((double)source[token] - maximum) / sum;
            const double error = fabs(actual - reference);
            if (!isfinite(actual) || actual < 0.0) return 1;
            if (error > *max_abs_error) *max_abs_error = error;
            output_sum += actual;
        }
        const double sum_error = fabs(output_sum - 1.0);
        if (sum_error > *max_sum_error) *max_sum_error = sum_error;
    }
    return 0;
}

int main(int argc, const char **argv) {
    if (argc != 2) {
        (void)fprintf(stderr, "usage: %s METAL_SOURCE\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        NSError *error = nil;
        NSString *path = [NSString stringWithUTF8String:argv[1]];
        NSString *source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> library = source == nil ? nil :
            [device newLibraryWithSource:source options:nil error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"q36_attention_softmax"];
        id<MTLComputePipelineState> pipeline = function == nil ? nil :
            [device newComputePipelineStateWithFunction:function error:&error];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (device == nil || pipeline == nil || queue == nil) {
            (void)fprintf(stderr, "Metal setup failed: %s\n",
                          error.localizedDescription.UTF8String);
            return 1;
        }

        const size_t byte_count = (size_t)HEAD_COUNT * CAPACITY * sizeof(float);
        float *input = malloc(byte_count);
        float *first = malloc(byte_count);
        id<MTLBuffer> scores = [device newBufferWithLength:byte_count
                                                   options:MTLResourceStorageModeShared];
        if (input == NULL || first == NULL || scores == nil) return 1;
        input_fill(input);

        const uint32_t lengths[] = {255U, 256U, 257U, 394U, 511U, 512U, 513U};
        uint64_t mismatches = 0U;
        double max_abs_error = 0.0;
        double max_sum_error = 0.0;
        for (size_t length_index = 0U;
             length_index < sizeof(lengths) / sizeof(lengths[0]); ++length_index) {
            const uint32_t length = lengths[length_index];
            uint64_t length_mismatches = 0U;
            for (uint32_t repetition = 0U; repetition < REPETITION_COUNT; ++repetition) {
                memcpy(scores.contents, input, byte_count);
                const uint32_t range[2] = {length - 1U, CAPACITY};
                id<MTLCommandBuffer> command = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                [encoder setComputePipelineState:pipeline];
                [encoder setBuffer:scores offset:0 atIndex:0];
                [encoder setBytes:range length:sizeof(range) atIndex:1];
                [encoder setThreadgroupMemoryLength:8U * sizeof(float) atIndex:0];
                [encoder dispatchThreadgroups:MTLSizeMake(HEAD_COUNT, 1U, 1U)
                          threadsPerThreadgroup:MTLSizeMake(THREAD_COUNT, 1U, 1U)];
                [encoder endEncoding];
                [command commit];
                [command waitUntilCompleted];
                if (command.status != MTLCommandBufferStatusCompleted) return 1;

                const float *output = scores.contents;
                if (repetition == 0U) {
                    memcpy(first, output, byte_count);
                } else if (memcmp(first, output, byte_count) != 0) {
                    if (mismatches == 0U) {
                        const uint32_t *expected = (const uint32_t *)first;
                        const uint32_t *observed = (const uint32_t *)output;
                        for (size_t index = 0U; index < byte_count / sizeof(float); ++index) {
                            if (expected[index] != observed[index]) {
                                (void)printf("first_mismatch length=%u repetition=%u "
                                             "head=%zu token=%zu expected_bits=%08x "
                                             "observed_bits=%08x\n",
                                             length, repetition, index / CAPACITY,
                                             index % CAPACITY, expected[index], observed[index]);
                                break;
                            }
                        }
                    }
                    ++mismatches;
                    ++length_mismatches;
                }
                if (output_check(input, output, length, &max_abs_error, &max_sum_error))
                    return 1;
            }
            (void)printf("length=%u repetitions=%u bit_mismatches=%llu\n", length,
                         REPETITION_COUNT, (unsigned long long)length_mismatches);
        }
        (void)printf("dispatches=%zu bit_mismatches=%llu max_abs_error=%.9g "
                     "max_sum_error=%.9g\n",
                     (sizeof(lengths) / sizeof(lengths[0])) * (size_t)REPETITION_COUNT,
                     (unsigned long long)mismatches, max_abs_error, max_sum_error);
        free(first);
        free(input);
        return mismatches == 0U && max_abs_error <= 2.0e-6 && max_sum_error <= 2.0e-5 ?
            0 : 1;
    }
}

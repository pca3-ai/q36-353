#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Network/Network.h>
#import <dispatch/dispatch.h>
#import <arpa/inet.h>
#import <signal.h>
#import <stdatomic.h>
#import <sys/stat.h>
#import <time.h>
#import <unistd.h>

#include "q36.h"

static const uint64_t GB = UINT64_C(1000000000);
static const NSUInteger REQUEST_LINE_LIMIT = 8u * 1024u;
static const NSUInteger HEADER_LIMIT = 32u * 1024u;
static const NSUInteger BODY_LIMIT = 24u * 1024u * 1024u;
static const NSUInteger ENCODED_IMAGE_LIMIT = 16u * 1024u * 1024u;
static const NSUInteger RGB_LIMIT = 64u * 1024u * 1024u;
static const uint32_t VOCABULARY_SIZE = UINT32_C(248320);
static NSString *const MODEL_ID = @"qwen3.6-35b-a3b-q4-k-m";

static NSError *ProductError(NSInteger code, NSString *message) {
    return [NSError errorWithDomain:@"q36-local" code:code
                            userInfo:@{NSLocalizedDescriptionKey: message ?: @"unknown error"}];
}

static double MonotonicSeconds(void) {
    struct timespec value = {0};
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return NAN;
    return (double)value.tv_sec + (double)value.tv_nsec / 1000000000.0;
}

static NSString *StringFromQBytes(q36_bytes_t bytes) {
    if (bytes.size_bytes == 0) return @"";
    NSData *data = [NSData dataWithBytes:bytes.data length:bytes.size_bytes];
    return [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
}

static q36_bytes_t QBytes(NSData *data) {
    q36_bytes_t result = {(const uint8_t *)data.bytes, data.length};
    return result;
}

static BOOL CheckedSubtract(uint64_t value, uint64_t reserve, uint64_t *out) {
    if (value < reserve) return NO;
    *out = value - reserve;
    return *out != 0;
}

static BOOL StrictUnsigned(NSNumber *number, uint64_t maximum, uint64_t *out) {
    if (![number isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)number) == CFBooleanGetTypeID()) return NO;
    const char *type = number.objCType;
    if (strchr("fd", type[0]) != NULL) {
        double value = number.doubleValue;
        if (!isfinite(value) || value < 0.0 || floor(value) != value || value > (double)maximum) return NO;
        *out = (uint64_t)value;
        return YES;
    }
    NSString *text = number.stringValue;
    if ([text hasPrefix:@"-"]) return NO;
    NSScanner *scanner = [NSScanner scannerWithString:text];
    unsigned long long value = 0;
    if (![scanner scanUnsignedLongLong:&value] || !scanner.isAtEnd || value > maximum) return NO;
    *out = (uint64_t)value;
    return YES;
}

static BOOL ParseASCIIUnsigned(NSString *text, uint64_t maximum, uint64_t *out);

static BOOL StrictReasoningBudget(id value, int64_t *out) {
    if (![value isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) return NO;
    const char *type = [value objCType];
    if (strchr("fd", type[0]) != NULL) {
        double number = [value doubleValue];
        if (!isfinite(number) || floor(number) != number || number < -1.0 || number > (double)UINT32_MAX) return NO;
        *out = (int64_t)number;
        return YES;
    }
    NSString *text = [value stringValue];
    if ([text isEqualToString:@"-1"]) { *out = Q36_REASONING_BUDGET_UNLIMITED; return YES; }
    uint64_t parsed = 0;
    if (!ParseASCIIUnsigned(text, UINT32_MAX, &parsed)) return NO;
    *out = (int64_t)parsed;
    return YES;
}

static BOOL StrictFiniteNumber(id value, double minimum, double maximum, double *out) {
    if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) return NO;
    double number = [value doubleValue];
    if (!isfinite(number) || number < minimum || number > maximum) return NO;
    *out = number;
    return YES;
}

static BOOL ParseASCIIUnsigned(NSString *text, uint64_t maximum, uint64_t *out) {
    if (text.length == 0) return NO;
    uint64_t value = 0;
    for (NSUInteger i = 0; i < text.length; ++i) {
        unichar c = [text characterAtIndex:i];
        if (c < '0' || c > '9') return NO;
        uint64_t digit = (uint64_t)(c - '0');
        if (value > (maximum - digit) / 10u) return NO;
        value = value * 10u + digit;
    }
    *out = value;
    return YES;
}

@interface QImage : NSObject
@property(nonatomic, strong) NSData *rgb;
@property(nonatomic) uint32_t width;
@property(nonatomic) uint32_t height;
@property(nonatomic) size_t stride;
@end
@implementation QImage @end

@interface QMessage : NSObject
@property(nonatomic) q36_role_t role;
@property(nonatomic, strong) NSData *content;
@property(nonatomic, strong) QImage *image;
@property(nonatomic, strong) NSArray<NSMutableDictionary *> *toolCalls;
@property(nonatomic, strong) NSData *toolCallId;
@property(nonatomic, strong) NSData *toolName;
@end
@implementation QMessage @end

static NSData *UTF8Data(NSString *string) {
    return [string dataUsingEncoding:NSUTF8StringEncoding] ?: [NSData data];
}

static BOOL DataIsUTF8(NSData *data) {
    return [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding] != nil;
}

static QImage *DecodeImageData(NSData *encoded, NSString *declaredType, NSError **error) {
    if (encoded.length == 0 || encoded.length > ENCODED_IMAGE_LIMIT) {
        if (error) *error = ProductError(200, @"encoded image must be 1..16 MiB");
        return nil;
    }
    CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)encoded, NULL);
    if (!source) {
        if (error) *error = ProductError(201, @"image cannot be decoded");
        return nil;
    }
    CFStringRef actualType = CGImageSourceGetType(source);
    BOOL typeOK = ([declaredType isEqualToString:@"image/png"] && actualType && CFEqual(actualType, CFSTR("public.png"))) ||
                  ([declaredType isEqualToString:@"image/jpeg"] && actualType && CFEqual(actualType, CFSTR("public.jpeg")));
    if (!typeOK) {
        CFRelease(source);
        if (error) *error = ProductError(202, @"image bytes do not match declared PNG/JPEG type");
        return nil;
    }
    NSDictionary *properties = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(source, 0, NULL));
    uint64_t sourceWidth = [properties[(__bridge NSString *)kCGImagePropertyPixelWidth] unsignedLongLongValue];
    uint64_t sourceHeight = [properties[(__bridge NSString *)kCGImagePropertyPixelHeight] unsignedLongLongValue];
    if (sourceWidth == 0 || sourceHeight == 0 || sourceWidth > Q36_IMAGE_MAX_EDGE_PIXELS || sourceHeight > Q36_IMAGE_MAX_EDGE_PIXELS) {
        CFRelease(source);
        if (error) *error = ProductError(203, @"image dimensions must be 1..16384 pixels per edge");
        return nil;
    }
    if (sourceWidth > UINT64_MAX / 3u || sourceWidth * 3u > UINT64_MAX / sourceHeight || sourceWidth * 3u * sourceHeight > RGB_LIMIT) {
        CFRelease(source);
        if (error) *error = ProductError(213, @"decoded RGB8 image would exceed 64 MiB");
        return nil;
    }
    NSDictionary *options = @{
        (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
        (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform: @YES,
        (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize: @(MAX(sourceWidth, sourceHeight))
    };
    CGImageRef image = CGImageSourceCreateThumbnailAtIndex(source, 0, (__bridge CFDictionaryRef)options);
    CFRelease(source);
    if (!image) {
        if (error) *error = ProductError(204, @"ImageIO failed to materialize the image");
        return nil;
    }
    size_t width = CGImageGetWidth(image), height = CGImageGetHeight(image);
    if (width == 0 || height == 0 || width > Q36_IMAGE_MAX_EDGE_PIXELS || height > Q36_IMAGE_MAX_EDGE_PIXELS ||
        width > SIZE_MAX / 3u || width * 3u > SIZE_MAX / height || width * 3u * height > RGB_LIMIT) {
        CGImageRelease(image);
        if (error) *error = ProductError(205, @"decoded RGB8 image exceeds 64 MiB");
        return nil;
    }
    if (width > SIZE_MAX / 4u || width * 4u > SIZE_MAX / height) {
        CGImageRelease(image);
        if (error) *error = ProductError(206, @"image allocation overflow");
        return nil;
    }
    size_t rgbaStride = width * 4u, rgbaSize = rgbaStride * height;
    uint8_t *rgba = calloc(1, rgbaSize);
    size_t rgbStride = width * 3u, rgbSize = rgbStride * height;
    uint8_t *rgb = malloc(rgbSize);
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef context = (rgba && rgb && space) ? CGBitmapContextCreate(rgba, width, height, 8, rgbaStride, space,
        (CGBitmapInfo)((uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big)) : NULL;
    if (!context) {
        if (space) CGColorSpaceRelease(space);
        free(rgba); free(rgb); CGImageRelease(image);
        if (error) *error = ProductError(207, @"cannot allocate image conversion buffer");
        return nil;
    }
    CGContextSetRGBFillColor(context, 1, 1, 1, 1);
    CGContextFillRect(context, CGRectMake(0, 0, (CGFloat)width, (CGFloat)height));
    CGContextDrawImage(context, CGRectMake(0, 0, (CGFloat)width, (CGFloat)height), image);
    for (size_t i = 0; i < width * height; ++i) {
        uint8_t a = rgba[i * 4u + 3u];
        for (size_t c = 0; c < 3u; ++c) {
            uint16_t premultiplied = rgba[i * 4u + c];
            rgb[i * 3u + c] = (uint8_t)(premultiplied + (uint16_t)(255u - a));
        }
    }
    CGContextRelease(context); CGColorSpaceRelease(space); CGImageRelease(image); free(rgba);
    QImage *result = [QImage new];
    result.rgb = [NSData dataWithBytesNoCopy:rgb length:rgbSize freeWhenDone:YES];
    result.width = (uint32_t)width; result.height = (uint32_t)height; result.stride = rgbStride;
    return result;
}

static QImage *DecodeImageFile(NSString *path, NSError **error) {
    if (![path isAbsolutePath]) {
        if (error) *error = ProductError(208, @"/image requires an absolute path");
        return nil;
    }
    NSDictionary *attrs = [[NSFileManager defaultManager] attributesOfItemAtPath:path error:error];
    if (!attrs || ![attrs[NSFileType] isEqual:NSFileTypeRegular] || [attrs[NSFileSize] unsignedLongLongValue] > ENCODED_IMAGE_LIMIT) {
        if (error && !*error) *error = ProductError(209, @"image must be a regular file no larger than 16 MiB");
        return nil;
    }
    NSData *data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:error];
    NSString *extension = path.pathExtension.lowercaseString;
    NSString *type = [extension isEqualToString:@"png"] ? @"image/png" :
                     (([extension isEqualToString:@"jpg"] || [extension isEqualToString:@"jpeg"]) ? @"image/jpeg" : nil);
    if (!type) {
        if (error) *error = ProductError(210, @"only PNG and JPEG files are accepted");
        return nil;
    }
    return DecodeImageData(data, type, error);
}

static QImage *DecodeDataURI(NSString *uri, NSError **error) {
    NSString *png = @"data:image/png;base64,";
    NSString *jpeg = @"data:image/jpeg;base64,";
    NSString *prefix = [uri hasPrefix:png] ? png : ([uri hasPrefix:jpeg] ? jpeg : nil);
    if (!prefix) {
        if (error) *error = ProductError(211, @"image_url must be a PNG or JPEG base64 data URI");
        return nil;
    }
    NSString *payload = [uri substringFromIndex:prefix.length];
    NSData *data = [[NSData alloc] initWithBase64EncodedString:payload options:0];
    if (!data) {
        if (error) *error = ProductError(212, @"invalid base64 image payload");
        return nil;
    }
    return DecodeImageData(data, [prefix isEqualToString:png] ? @"image/png" : @"image/jpeg", error);
}

@interface QConversationBuffer : NSObject
@property(nonatomic, readonly) q36_conversation_t value;
- (instancetype)initWithMessages:(NSArray<QMessage *> *)messages tools:(NSArray<NSDictionary *> *)tools error:(NSError **)error;
@end

@implementation QConversationBuffer {
    q36_conversation_t _value;
    q36_message_t *_messages;
    q36_tool_definition_t *_tools;
    q36_image_t *_images;
    q36_tool_call_t **_callArrays;
    NSMutableArray<NSData *> *_retained;
}
- (q36_conversation_t)value { return _value; }
- (instancetype)initWithMessages:(NSArray<QMessage *> *)messages tools:(NSArray<NSDictionary *> *)tools error:(NSError **)error {
    self = [super init]; if (!self) return nil;
    _retained = [NSMutableArray array];
    _messages = calloc(MAX(messages.count, 1u), sizeof(*_messages));
    _images = calloc(MAX(messages.count, 1u), sizeof(*_images));
    _callArrays = calloc(MAX(messages.count, 1u), sizeof(*_callArrays));
    _tools = calloc(MAX(tools.count, 1u), sizeof(*_tools));
    if (!_messages || !_images || !_callArrays || !_tools) { if (error) *error = ProductError(300, @"out of memory"); return nil; }
    for (NSUInteger i = 0; i < tools.count; ++i) {
        NSDictionary *function = tools[i][@"function"] ?: tools[i];
        NSString *name = function[@"name"], *description = function[@"description"] ?: @"";
        id parameters = function[@"parameters"] ?: @{};
        if (![name isKindOfClass:NSString.class] || name.length == 0 || ![description isKindOfClass:NSString.class] || ![NSJSONSerialization isValidJSONObject:parameters]) {
            if (error) *error = ProductError(301, @"invalid function tool definition"); return nil;
        }
        NSData *n = UTF8Data(name), *d = UTF8Data(description);
        NSData *p = [NSJSONSerialization dataWithJSONObject:parameters options:0 error:error];
        if (!p) return nil;
        [_retained addObjectsFromArray:@[n,d,p]];
        _tools[i] = (q36_tool_definition_t){QBytes(n), QBytes(d), QBytes(p)};
    }
    for (NSUInteger i = 0; i < messages.count; ++i) {
        QMessage *source = messages[i];
        NSData *content = source.content ?: [NSData data]; [_retained addObject:content];
        _messages[i].role = source.role; _messages[i].content_utf8 = QBytes(content);
        if (source.image) {
            _images[i] = (q36_image_t){(const uint8_t *)source.image.rgb.bytes, source.image.rgb.length,
                source.image.stride, source.image.width, source.image.height, Q36_PIXEL_FORMAT_RGB8_SRGB};
            _messages[i].images = &_images[i]; _messages[i].image_count = 1;
            [_retained addObject:source.image.rgb];
        }
        if (source.toolCalls.count) {
            _callArrays[i] = calloc(source.toolCalls.count, sizeof(q36_tool_call_t));
            if (!_callArrays[i]) { if (error) *error = ProductError(302, @"out of memory"); return nil; }
            for (NSUInteger j = 0; j < source.toolCalls.count; ++j) {
                NSDictionary *call = source.toolCalls[j];
                NSData *cid = UTF8Data(call[@"id"] ?: @"");
                NSData *cn = UTF8Data(call[@"name"] ?: @"");
                NSData *ca = UTF8Data(call[@"arguments"] ?: @"{}");
                [_retained addObjectsFromArray:@[cid,cn,ca]];
                _callArrays[i][j] = (q36_tool_call_t){QBytes(cid),QBytes(cn),QBytes(ca)};
            }
            _messages[i].tool_calls = _callArrays[i]; _messages[i].tool_call_count = source.toolCalls.count;
        }
        if (source.toolCallId) { [_retained addObject:source.toolCallId]; _messages[i].tool_call_id_utf8 = QBytes(source.toolCallId); }
        if (source.toolName) { [_retained addObject:source.toolName]; _messages[i].tool_name_utf8 = QBytes(source.toolName); }
    }
    _value = (q36_conversation_t){_tools, tools.count, _messages, messages.count};
    return self;
}
- (void)dealloc {
    if (_callArrays) { for (size_t i = 0; i < _value.message_count; ++i) free(_callArrays[i]); }
    free(_callArrays); free(_images); free(_messages); free(_tools);
}
@end

static NSString *CallID(void) {
    return [@"call_" stringByAppendingString:[[NSUUID.UUID.UUIDString stringByReplacingOccurrencesOfString:@"-" withString:@""] lowercaseString]];
}

static QMessage *TextMessage(q36_role_t role, NSString *content) {
    QMessage *message = [QMessage new]; message.role = role; message.content = UTF8Data(content ?: @""); return message;
}

static NSMutableDictionary *FindUnresolvedCall(NSArray<QMessage *> *messages, NSString *identifier, NSError **error) {
    NSMutableDictionary *found = nil;
    for (QMessage *message in messages) if (message.role == Q36_ROLE_ASSISTANT) {
        for (NSMutableDictionary *call in message.toolCalls) if ([call[@"id"] isEqualToString:identifier]) {
            if (found) { if (error) *error = ProductError(320, @"ambiguous tool_call_id"); return nil; }
            found = call;
        }
    }
    if (!found) { if (error) *error = ProductError(321, @"unknown tool_call_id"); return nil; }
    if ([found[@"resolved"] boolValue]) { if (error) *error = ProductError(322, @"tool_call_id is already resolved"); return nil; }
    return found;
}

typedef struct {
    q36_generation_config_t value;
    uint32_t stopTokens[Q36_MAX_STOP_TOKENS];
    q36_bytes_t stopStrings[Q36_MAX_STOP_STRINGS];
    __unsafe_unretained NSArray<NSData *> *retainedStops;
    __unsafe_unretained NSData *retainedTransitionMessage;
} GenerationConfig;

static NSString *HostHeadroomWarning(const q36_resource_plan_t *plan, NSString *profile, NSString *advanced) {
    if (plan->host_available_bytes_at_admission == 0 ||
        plan->host_available_bytes_at_admission >= plan->committed_budget_bytes) return nil;
    NSString *selection = advanced
        ? [NSString stringWithFormat:@"explicit-budget(%llu bytes)", plan->budget_bytes]
        : [NSString stringWithFormat:@"profile(%@)", profile];
    return [NSString stringWithFormat:
        @"warning: host headroom below committed budget: selection=%@ requested_context=%u effective_context=%u committed_bytes=%llu host_available_bytes=%llu; continuing with the exact requested budget and context; macOS memory compression or swap may occur",
        selection, plan->requested_context_tokens, plan->effective_context_tokens,
        plan->committed_budget_bytes, plan->host_available_bytes_at_admission];
}

static id GenerationValue(NSDictionary *defaults, NSDictionary *overrides, NSString *key) {
    id value = overrides[key];
    return value ?: defaults[key];
}

static BOOL ParseGeneration(NSDictionary *defaults, NSDictionary *overrides, GenerationConfig *result, NSError **error) {
    memset(result, 0, sizeof(*result)); result->value = q36_generation_config_default();
    result->value.maximum_output_tokens = 4096;
    BOOL requestHasMaximum = overrides[@"max_tokens"] || overrides[@"max_completion_tokens"];
    NSDictionary *maximumSource = requestHasMaximum ? overrides : defaults;
    NSNumber *a = maximumSource[@"max_tokens"], *b = maximumSource[@"max_completion_tokens"];
    uint64_t av = 0, bv = 0;
    if (a && (!StrictUnsigned(a, UINT32_MAX, &av) || av == 0)) { if (error) *error = ProductError(330, @"max_tokens must be a positive uint32"); return NO; }
    if (b && (!StrictUnsigned(b, UINT32_MAX, &bv) || bv == 0)) { if (error) *error = ProductError(331, @"max_completion_tokens must be a positive uint32"); return NO; }
    if (a && b && av != bv) { if (error) *error = ProductError(332, @"max token aliases conflict"); return NO; }
    if (a || b) result->value.maximum_output_tokens = (uint32_t)(a ? av : bv);
    double number;
    id temperature = GenerationValue(defaults, overrides, @"temperature");
    if (temperature) { if (!StrictFiniteNumber(temperature, 0, FLT_MAX, &number)) { if (error) *error = ProductError(333, @"temperature must be finite, nonnegative, and representable as float"); return NO; } result->value.temperature = (float)number; }
    id topP = GenerationValue(defaults, overrides, @"top_p");
    if (topP) { if (!StrictFiniteNumber(topP, DBL_MIN, 1, &number) || number <= 0) { if (error) *error = ProductError(334, @"top_p must be in (0,1]"); return NO; } result->value.top_p = (float)number; }
    uint64_t integer;
    id topK = GenerationValue(defaults, overrides, @"top_k");
    if (topK) { if (!StrictUnsigned(topK, UINT32_MAX, &integer) || (result->value.temperature > 0 && (integer == 0 || integer > VOCABULARY_SIZE))) { if (error) *error = ProductError(335, @"top_k must be uint32 and 1..248320 when sampling"); return NO; } result->value.top_k = (uint32_t)integer; }
    id seed = GenerationValue(defaults, overrides, @"seed");
    if (seed) { if (!StrictUnsigned(seed, UINT64_C(9007199254740991), &integer)) { if (error) *error = ProductError(336, @"seed must be an exact nonnegative JSON integer <= 2^53-1"); return NO; } result->value.seed_mode = Q36_SEED_FIXED; result->value.seed = integer; }
    NSString *thinking = GenerationValue(defaults, overrides, @"thinking");
    if (thinking) {
        if (![thinking isKindOfClass:NSString.class]) { if (error) *error = ProductError(337, @"thinking must be model_default, enabled, or disabled"); return NO; }
        if ([thinking isEqualToString:@"enabled"]) result->value.thinking_mode = Q36_THINKING_ENABLED;
        else if ([thinking isEqualToString:@"disabled"]) result->value.thinking_mode = Q36_THINKING_DISABLED;
        else if ([thinking isEqualToString:@"model_default"]) result->value.thinking_mode = Q36_THINKING_MODEL_DEFAULT;
        else { if (error) *error = ProductError(337, @"thinking must be model_default, enabled, or disabled"); return NO; }
    }
    id effort = overrides[@"reasoning_effort"];
    if (!effort && !overrides[@"thinking"]) effort = defaults[@"reasoning_effort"];
    if (effort && (![effort isKindOfClass:NSString.class] || ![effort isEqualToString:@"none"])) { if (error) *error = ProductError(343, @"only reasoning_effort=none is supported; use reasoning_budget for numeric control"); return NO; }
    if (overrides[@"reasoning_effort"] && overrides[@"thinking"] && ![overrides[@"thinking"] isEqualToString:@"disabled"]) { if (error) *error = ProductError(344, @"reasoning_effort=none conflicts with the explicit thinking mode"); return NO; }
    if (effort) result->value.thinking_mode = Q36_THINKING_DISABLED;

    id stop = GenerationValue(defaults, overrides, @"stop");
    NSArray *stops = stop ? ([stop isKindOfClass:NSString.class] ? @[stop] : stop) : @[];
    if (![stops isKindOfClass:NSArray.class] || stops.count > Q36_MAX_STOP_STRINGS) { if (error) *error = ProductError(338, @"stop must be one string or up to eight strings"); return NO; }
    NSMutableArray<NSData *> *stopData = [NSMutableArray array];
    for (id item in stops) {
        if (![item isKindOfClass:NSString.class]) { if (error) *error = ProductError(339, @"stop entries must be strings"); return NO; }
        NSData *data = UTF8Data(item); if (data.length == 0 || data.length > Q36_MAX_STOP_STRING_BYTES) { if (error) *error = ProductError(340, @"stop strings must be 1..64 UTF-8 bytes"); return NO; }
        [stopData addObject:data]; result->stopStrings[result->value.stop_string_count++] = QBytes(data);
    }
    result->retainedStops = stopData; result->value.stop_strings_utf8 = result->stopStrings;
    id tokens = GenerationValue(defaults, overrides, @"q36_stop_tokens") ?: @[];
    if (![tokens isKindOfClass:NSArray.class] || [tokens count] > Q36_MAX_STOP_TOKENS) { if (error) *error = ProductError(341, @"q36_stop_tokens must contain up to 16 IDs"); return NO; }
    for (id token in tokens) { if (!StrictUnsigned(token, UINT32_MAX, &integer)) { if (error) *error = ProductError(342, @"stop token IDs must be uint32"); return NO; } result->stopTokens[result->value.stop_token_count++] = (uint32_t)integer; }
    result->value.stop_tokens = result->stopTokens;

    BOOL requestDisablesThinking = overrides[@"reasoning_effort"] || [overrides[@"thinking"] isEqualToString:@"disabled"];
    id budgetValue = requestDisablesThinking && !overrides[@"reasoning_budget"] ? nil : GenerationValue(defaults, overrides, @"reasoning_budget");
    int64_t budget = 0;
    if (requestDisablesThinking && !overrides[@"reasoning_budget"]) {
        budget = 0;
    } else if (budgetValue) {
        if (!StrictReasoningBudget(budgetValue, &budget)) { if (error) *error = ProductError(345, @"reasoning_budget must be -1 or a nonnegative uint32 JSON integer"); return NO; }
    } else if (result->value.thinking_mode == Q36_THINKING_DISABLED) {
        budget = 0;
    } else {
        budget = (int64_t)MIN(UINT32_C(2048), result->value.maximum_output_tokens / UINT32_C(2));
    }
    if (result->value.thinking_mode == Q36_THINKING_DISABLED && budget != 0) { if (error) *error = ProductError(346, @"disabled thinking conflicts with a nonzero reasoning_budget"); return NO; }
    if (budget > 0 && (uint64_t)budget >= result->value.maximum_output_tokens) { if (error) *error = ProductError(347, @"a finite reasoning_budget must be smaller than the maximum output token limit"); return NO; }
    result->value.reasoning_budget_tokens = budget;

    id transition = GenerationValue(defaults, overrides, @"reasoning_budget_message");
    if (transition) {
        if (![transition isKindOfClass:NSString.class]) { if (error) *error = ProductError(348, @"reasoning_budget_message must be a UTF-8 string"); return NO; }
        NSData *transitionData = UTF8Data(transition);
        if (transitionData.length > Q36_MAX_REASONING_TRANSITION_BYTES) { if (error) *error = ProductError(349, @"reasoning_budget_message exceeds 1024 UTF-8 bytes"); return NO; }
        if (budget == Q36_REASONING_BUDGET_UNLIMITED && transitionData.length != 0) { if (error) *error = ProductError(350, @"reasoning_budget_message is unavailable with unlimited reasoning"); return NO; }
        result->retainedTransitionMessage = transitionData;
        result->value.reasoning_transition_message_utf8 = QBytes(transitionData);
    }
    return YES;
}

@interface QRuntime : NSObject
@property(nonatomic, readonly) q36_resource_plan_t plan;
@property(nonatomic, readonly) q36_support_report_t support;
- (instancetype)initWithRelease:(NSString *)release profile:(NSString *)profile advanced:(NSString *)advanced context:(uint32_t)context error:(NSError **)error;
- (uint64_t)beginOperation;
- (q36_status_t)performForEpoch:(uint64_t)epoch operation:(q36_status_t (^)(void))operation;
- (void)cancelEpoch:(uint64_t)epoch;
- (uint64_t)activeEpoch;
- (q36_status_t)restore:(const q36_conversation_t *)conversation diagnostic:(q36_diagnostic_t *)diagnostic;
- (q36_status_t)append:(const q36_message_t *)message diagnostic:(q36_diagnostic_t *)diagnostic;
- (q36_status_t)generate:(const q36_generation_request_t *)request result:(q36_generation_result_t *)result diagnostic:(q36_diagnostic_t *)diagnostic;
- (q36_status_t)metrics:(q36_runtime_metrics_t *)metrics;
- (NSArray<NSMutableDictionary *> *)copyToolCalls:(NSError **)error;
- (void)reset;
#if Q36_SELF_TEST
- (instancetype)initForCancellationSelfTest:(q36_status_t (^)(void))cancel;
#endif
@end

@implementation QRuntime {
    q36_model_t *_model; q36_sequence_t *_sequence; NSLock *_lock;
    uint64_t _epoch; uint64_t _activeEpoch; BOOL _callActive; BOOL _cancelRequested;
    q36_resource_plan_t _plan; q36_support_report_t _support;
#if Q36_SELF_TEST
    q36_status_t (^_testCancel)(void);
#endif
}
- (q36_resource_plan_t)plan { return _plan; } - (q36_support_report_t)support { return _support; }
- (instancetype)initWithRelease:(NSString *)release profile:(NSString *)profile advanced:(NSString *)advanced context:(uint32_t)context error:(NSError **)error {
    self = [super init]; if (!self) return nil; _lock = [NSLock new];
    if (![release isAbsolutePath]) { if (error) *error = ProductError(400, @"release directory must be absolute"); return nil; }
    struct stat releaseStat = {0};
    if (stat(release.fileSystemRepresentation, &releaseStat) != 0 || !S_ISDIR(releaseStat.st_mode) || (releaseStat.st_mode & 0222) != 0) { if (error) *error = ProductError(399, @"producer release directory must exist and be non-writable"); return nil; }
    NSString *receipt = [release stringByAppendingPathComponent:@".q36-trust-receipt"];
    BOOL isDir = NO;
    if (![[NSFileManager defaultManager] fileExistsAtPath:receipt isDirectory:&isDir] || isDir) { if (error) *error = ProductError(401, @"producer-authenticated release receipt is missing"); return nil; }
    q36_diagnostic_t diagnostic = {0}; q36_status_t status = q36_support_query(&_support, &diagnostic);
    if (status != Q36_STATUS_OK || !_support.supported) { if (error) *error = ProductError(402, [NSString stringWithFormat:@"q36 support failed: status=%s device=%s macOS=%u.%u.%u required_capabilities=%llu available_capabilities=%llu physical_bytes=%llu (%s)", q36_status_name(status), _support.device_name, _support.macos_major, _support.macos_minor, _support.macos_patch, _support.required_capabilities, _support.available_capabilities, _support.physical_memory_bytes, diagnostic.message]); return nil; }
    uint64_t budget = 0, remaining = 0, p = _support.physical_memory_bytes;
    if (advanced) {
        uint64_t parsed = 0;
        if (!ParseASCIIUnsigned(advanced, UINT64_MAX, &parsed) || parsed == 0 || !CheckedSubtract(p, 2u*GB, &remaining) || parsed > remaining) { if (error) *error = ProductError(404, @"advanced budget must be ASCII decimal uint64 within physical-memory headroom"); return nil; }
        budget = parsed;
    } else if ([profile isEqualToString:@"conservative"] || [profile isEqualToString:@"shared-machine"]) {
        if (!CheckedSubtract(p, 8u*GB, &remaining)) { if (error) *error = ProductError(405, @"profile unavailable: 8 GB reserve cannot be preserved"); return nil; }
        budget = MIN(([profile isEqualToString:@"conservative"] ? 6u : 10u)*GB, remaining);
    } else if ([profile isEqualToString:@"aggressive"]) {
        if (!CheckedSubtract(p, 4u*GB, &remaining)) { if (error) *error = ProductError(406, @"aggressive profile unavailable"); return nil; } budget = MIN(20u*GB, remaining);
    } else if ([profile isEqualToString:@"entire-machine"]) {
        if (!CheckedSubtract(p, 2u*GB, &budget)) { if (error) *error = ProductError(407, @"entire-machine profile unavailable"); return nil; }
    } else { if (error) *error = ProductError(408, @"unknown memory profile"); return nil; }
    NSData *releaseData = [release dataUsingEncoding:NSUTF8StringEncoding];
    NSMutableData *nul = [releaseData mutableCopy]; uint8_t zero = 0; [nul appendBytes:&zero length:1];
    q36_model_config_t mc = {(const char *)nul.bytes, budget};
    q36_sequence_config_t sc = {context, Q36_VISION_ENABLED}; q36_plan_request_t request = {&mc, &sc};
    status = q36_resource_plan(&request, &_plan, &diagnostic);
    if (status != Q36_STATUS_OK) { if (error) *error = ProductError(409, [NSString stringWithFormat:@"vision admission failed: %s stage=%u required=%llu available=%llu requested=%u effective=%u: %s", q36_status_name(status), diagnostic.stage, diagnostic.required_bytes, diagnostic.available_bytes, diagnostic.requested_tokens, diagnostic.effective_tokens, diagnostic.message]); return nil; }
    NSString *headroomWarning = HostHeadroomWarning(&_plan, profile, advanced);
    if (headroomWarning) fprintf(stderr, "q36-local: %s\n", headroomWarning.UTF8String);
    status = q36_model_create(&mc, &_model, &diagnostic);
    if (status != Q36_STATUS_OK) { if (error) *error = ProductError(410, [NSString stringWithFormat:@"model open failed: %s stage=%u: %s", q36_status_name(status), diagnostic.stage, diagnostic.message]); return nil; }
    q36_sequence_creation_t creation = {0}; status = q36_sequence_create(_model, &sc, &creation, &diagnostic);
    if (status != Q36_STATUS_OK) { (void)q36_model_destroy(_model, NULL); _model = NULL; if (error) *error = ProductError(411, [NSString stringWithFormat:@"sequence create failed: %s stage=%u: %s", q36_status_name(status), diagnostic.stage, diagnostic.message]); return nil; }
    _sequence = creation.sequence; _plan = creation.plan; return self;
}
- (uint64_t)beginOperation { [_lock lock]; _epoch++; if (_epoch == 0) _epoch++; _activeEpoch = _epoch; _cancelRequested = NO; _callActive = NO; [_lock unlock]; return _epoch; }
- (q36_status_t)performForEpoch:(uint64_t)epoch operation:(q36_status_t (^)(void))operation {
    [_lock lock];
    if (_activeEpoch != epoch || _cancelRequested) { [_lock unlock]; return Q36_STATUS_CANCELLED; }
    _callActive = YES; [_lock unlock];
    q36_status_t status = operation();
    [_lock lock]; if (_activeEpoch == epoch) _callActive = NO; [_lock unlock];
    return status;
}
- (void)cancelEpoch:(uint64_t)epoch {
    [_lock lock];
    if (_activeEpoch != epoch) { [_lock unlock]; return; }
    _cancelRequested = YES;
    while (_callActive && _activeEpoch == epoch) {
        q36_status_t status;
#if Q36_SELF_TEST
        if (_testCancel) status = _testCancel(); else
#endif
        status = _sequence ? q36_sequence_cancel(_sequence) : Q36_STATUS_INVALID_STATE;
        if (status != Q36_STATUS_INVALID_STATE) { [_lock unlock]; return; }
        [_lock unlock]; usleep(1000); [_lock lock];
    }
    [_lock unlock];
}
- (uint64_t)activeEpoch { [_lock lock]; uint64_t e = _activeEpoch; [_lock unlock]; return e; }
- (q36_status_t)restore:(const q36_conversation_t *)c diagnostic:(q36_diagnostic_t *)d { return q36_sequence_restore_chat(_sequence, c, d); }
- (q36_status_t)append:(const q36_message_t *)m diagnostic:(q36_diagnostic_t *)d { return q36_sequence_append(_sequence, m, d); }
- (q36_status_t)generate:(const q36_generation_request_t *)r result:(q36_generation_result_t *)result diagnostic:(q36_diagnostic_t *)d { return q36_sequence_generate(_sequence, r, result, d); }
- (q36_status_t)metrics:(q36_runtime_metrics_t *)metrics { return q36_sequence_metrics(_sequence, metrics); }
- (NSArray<NSMutableDictionary *> *)copyToolCalls:(NSError **)error {
    size_t count = 0; q36_status_t status = q36_sequence_tool_call_count(_sequence, &count);
    if (status != Q36_STATUS_OK) { if (error) *error = ProductError(412, @"cannot query generated tool calls"); return nil; }
    NSMutableArray *calls = [NSMutableArray array];
    for (size_t i = 0; i < count; ++i) { q36_tool_call_t call = {0}; status = q36_sequence_tool_call(_sequence, i, &call); if (status != Q36_STATUS_OK) { if (error) *error = ProductError(413, @"cannot read generated tool call"); return nil; }
        NSString *name = StringFromQBytes(call.name_utf8), *args = StringFromQBytes(call.arguments_json_utf8);
        if (!name || !args) { if (error) *error = ProductError(414, @"generated tool call is invalid UTF-8"); return nil; }
        [calls addObject:[@{@"id":CallID(),@"name":name,@"arguments":args,@"resolved":@NO} mutableCopy]];
    } return calls;
}
- (void)reset { [_lock lock]; if (_callActive) { [_lock unlock]; return; } if (_sequence) (void)q36_sequence_reset(_sequence); _cancelRequested = NO; _activeEpoch = 0; [_lock unlock]; }
- (void)dealloc { if (_sequence) (void)q36_sequence_destroy(_sequence, NULL); if (_model) (void)q36_model_destroy(_model, NULL); }
#if Q36_SELF_TEST
- (instancetype)initForCancellationSelfTest:(q36_status_t (^)(void))cancel { self = [super init]; if (self) { _lock = [NSLock new]; _testCancel = [cancel copy]; } return self; }
#endif
@end

@interface QCollector : NSObject
@property(nonatomic, strong) NSMutableData *reasoningData;
@property(nonatomic, strong) NSMutableData *finalData;
@property(nonatomic, copy) void (^writer)(q36_stream_phase_t, NSData *);
@property(nonatomic) uint32_t tokenCount;
@property(nonatomic) uint32_t reasoningTokens;
@property(nonatomic) uint32_t finalTokens;
@property(nonatomic) uint32_t controlTokens;
@property(nonatomic) BOOL invalidPhase;
@end
@implementation QCollector @end
static void StreamCallback(const q36_stream_event_t *event, void *context) {
    @autoreleasepool { QCollector *collector = (__bridge QCollector *)context; collector.tokenCount++;
        NSData *copy = [NSData dataWithBytes:event->utf8.data length:event->utf8.size_bytes];
        switch (event->phase) {
            case Q36_STREAM_PHASE_REASONING: collector.reasoningTokens++; [collector.reasoningData appendData:copy]; break;
            case Q36_STREAM_PHASE_FINAL: collector.finalTokens++; [collector.finalData appendData:copy]; break;
            case Q36_STREAM_PHASE_CONTROL: collector.controlTokens++; break;
            default: collector.invalidPhase = YES; return;
        }
        if (collector.writer && copy.length && event->phase != Q36_STREAM_PHASE_CONTROL) collector.writer(event->phase, copy); }
}

static NSString *FinishReason(q36_finish_reason_t reason, BOOL hasTools) {
    if (hasTools) return @"tool_calls";
    switch (reason) { case Q36_FINISH_MAXIMUM_TOKENS: return @"length"; case Q36_FINISH_CANCELLED: return @"cancelled"; default: return @"stop"; }
}

static NSString *Q36FinishReasonName(q36_finish_reason_t reason) {
    switch (reason) {
        case Q36_FINISH_EOS: return @"Q36_FINISH_EOS";
        case Q36_FINISH_STOP_TOKEN: return @"Q36_FINISH_STOP_TOKEN";
        case Q36_FINISH_STOP_STRING: return @"Q36_FINISH_STOP_STRING";
        case Q36_FINISH_MAXIMUM_TOKENS: return @"Q36_FINISH_MAXIMUM_TOKENS";
        case Q36_FINISH_CANCELLED: return @"Q36_FINISH_CANCELLED";
    }
    return @"Q36_FINISH_UNKNOWN";
}

static NSString *MetricCount(id value) {
    return value == NSNull.null || !value ? @"n/a" : [value stringValue];
}

static NSString *MetricSeconds(id value) {
    if (value == NSNull.null || !value || !isfinite([value doubleValue]) || [value doubleValue] < 0.0) return @"n/a";
    return [NSString stringWithFormat:@"%.6f", [value doubleValue]];
}

static NSString *MetricRate(id tokens, id seconds) {
    if (tokens == NSNull.null || !tokens || seconds == NSNull.null || !seconds) return @"n/a";
    double duration = [seconds doubleValue];
    if (!isfinite(duration) || duration <= 0.0) return @"n/a";
    return [NSString stringWithFormat:@"%.3f", [tokens doubleValue] / duration];
}

static NSDictionary *CancelledRun(void) {
    return @{@"text":@"",@"reasoning":@"",@"tool_calls":@[],@"finish_reason":@"cancelled",@"q36_finish_reason":@"Q36_FINISH_CANCELLED",
        @"prompt_tokens":@0,@"completion_tokens":@0,@"reasoning_tokens":@0,@"final_answer_tokens":@0,@"control_tokens":@0,
        @"injected_transition_tokens":@0,@"final_phase_entered":@NO,@"utf8_bytes":@0,@"reasoning_utf8_bytes":@0,@"final_utf8_bytes":@0};
}

static NSDictionary *RunConversation(QRuntime *runtime, NSArray<QMessage *> *messages, NSArray<NSDictionary *> *tools,
                                     GenerationConfig *config, void (^writer)(q36_stream_phase_t, NSData *), uint64_t (^publishEpoch)(uint64_t),
                                     BOOL (^disconnected)(void), NSError **error) {
    uint64_t epoch = [runtime beginOperation]; if (publishEpoch) publishEpoch(epoch);
    if (disconnected && disconnected()) { [runtime cancelEpoch:epoch]; [runtime reset]; if (error) *error = ProductError(501, @"client disconnected"); return nil; }
    QConversationBuffer *buffer = [[QConversationBuffer alloc] initWithMessages:messages tools:tools error:error]; if (!buffer) { [runtime reset]; return nil; }
    __block q36_diagnostic_t diagnostic = {0};
    if (disconnected && disconnected()) [runtime cancelEpoch:epoch];
    q36_conversation_t conversation = buffer.value; q36_status_t status = [runtime performForEpoch:epoch operation:^{ return [runtime restore:&conversation diagnostic:&diagnostic]; }];
    if (status == Q36_STATUS_CANCELLED) { [runtime reset]; if (disconnected && disconnected()) { if (error) *error = ProductError(501, @"client disconnected"); return nil; } return CancelledRun(); }
    if (status != Q36_STATUS_OK) { [runtime reset]; if (error) *error = ProductError(500, [NSString stringWithFormat:@"restore failed: %s stage=%u requested=%u effective=%u: %s", q36_status_name(status), diagnostic.stage, diagnostic.requested_tokens, diagnostic.effective_tokens, diagnostic.message]); return nil; }
    if (disconnected && disconnected()) { [runtime reset]; if (error) *error = ProductError(501, @"client disconnected"); return nil; }
    QCollector *collector = [QCollector new]; collector.reasoningData = [NSMutableData data]; collector.finalData = [NSMutableData data]; collector.writer = writer;
    q36_generation_request_t request = {&config->value, StreamCallback, (__bridge void *)collector}; __block q36_generation_result_t result = {0};
    if (disconnected && disconnected()) [runtime cancelEpoch:epoch];
    status = [runtime performForEpoch:epoch operation:^{ return [runtime generate:&request result:&result diagnostic:&diagnostic]; }];
    if (status == Q36_STATUS_CANCELLED) { [runtime reset]; if (disconnected && disconnected()) { if (error) *error = ProductError(501, @"client disconnected"); return nil; } return CancelledRun(); }
    if (status != Q36_STATUS_OK) { [runtime reset]; if (error) *error = ProductError(502, [NSString stringWithFormat:@"generation failed: %s stage=%u: %s", q36_status_name(status), diagnostic.stage, diagnostic.message]); return nil; }
    if (collector.invalidPhase || result.generated_tokens != collector.tokenCount || result.reasoning_tokens != collector.reasoningTokens ||
        result.final_answer_tokens != collector.finalTokens || result.control_tokens != collector.controlTokens ||
        result.generated_tokens != result.reasoning_tokens + result.final_answer_tokens + result.control_tokens) {
        [runtime reset]; if (error) *error = ProductError(506, @"q36 phase-event accounting is inconsistent"); return nil;
    }
    NSArray *calls = [runtime copyToolCalls:error]; if (!calls) { [runtime reset]; return nil; }
    NSString *reasoning = [[NSString alloc] initWithData:collector.reasoningData encoding:NSUTF8StringEncoding] ?: @"";
    NSString *text = [[NSString alloc] initWithData:collector.finalData encoding:NSUTF8StringEncoding] ?: @"";
    uint64_t promptTokens = (uint64_t)result.input_tokens + (uint64_t)result.injected_transition_tokens;
    NSDictionary *response = @{@"text":text,@"reasoning":reasoning,@"tool_calls":calls,@"finish_reason":FinishReason(result.finish_reason,calls.count>0),
        @"q36_finish_reason":Q36FinishReasonName(result.finish_reason), @"prompt_tokens":@(promptTokens),
        @"completion_tokens":@(result.generated_tokens), @"reasoning_tokens":@(result.reasoning_tokens),
        @"final_answer_tokens":@(result.final_answer_tokens), @"control_tokens":@(result.control_tokens),
        @"injected_transition_tokens":@(result.injected_transition_tokens), @"final_phase_entered":@(result.final_phase_entered),
        @"reasoning_utf8_bytes":@(collector.reasoningData.length), @"final_utf8_bytes":@(collector.finalData.length),
        @"utf8_bytes":@(collector.reasoningData.length + collector.finalData.length)};
    [runtime reset]; return response;
}

static NSDictionary *RunCLIConversation(QRuntime *runtime, NSArray<QMessage *> *history, QMessage *pending,
                                        NSArray<NSDictionary *> *tools, GenerationConfig *config, BOOL *live,
                                        BOOL *inputApplied, void (^writer)(q36_stream_phase_t, NSData *), NSError **error) {
    *inputApplied = NO;
    uint64_t epoch = [runtime beginOperation];
    __block q36_diagnostic_t diagnostic = {0};
    q36_runtime_metrics_t before = {0}, afterPrefill = {0};
    BOOL beforeValid = [runtime metrics:&before] == Q36_STATUS_OK;
    __block double prefillStart = NAN, prefillEnd = NAN;
    q36_status_t status;
    if (!*live) {
        NSMutableArray<QMessage *> *initial = [history mutableCopy]; [initial addObject:pending];
        QConversationBuffer *buffer = [[QConversationBuffer alloc] initWithMessages:initial tools:tools error:error];
        if (!buffer) { [runtime reset]; return nil; }
        q36_conversation_t conversation = buffer.value;
        status = [runtime performForEpoch:epoch operation:^{ prefillStart = MonotonicSeconds();
            q36_status_t callStatus = [runtime restore:&conversation diagnostic:&diagnostic]; prefillEnd = MonotonicSeconds(); return callStatus; }];
    } else {
        QConversationBuffer *buffer = [[QConversationBuffer alloc] initWithMessages:@[pending] tools:@[] error:error];
        if (!buffer) { [runtime reset]; *live = NO; return nil; }
        const q36_message_t *message = buffer.value.messages;
        status = [runtime performForEpoch:epoch operation:^{ prefillStart = MonotonicSeconds();
            q36_status_t callStatus = [runtime append:message diagnostic:&diagnostic]; prefillEnd = MonotonicSeconds(); return callStatus; }];
    }
    BOOL afterPrefillValid = status == Q36_STATUS_OK && [runtime metrics:&afterPrefill] == Q36_STATUS_OK;
    id prefillTokens = beforeValid && afterPrefillValid && afterPrefill.physical_position_tokens >= before.physical_position_tokens ?
        @(afterPrefill.physical_position_tokens - before.physical_position_tokens) : NSNull.null;
    double prefillSeconds = isfinite(prefillStart) && isfinite(prefillEnd) && prefillEnd >= prefillStart ? prefillEnd - prefillStart : NAN;
    if (status == Q36_STATUS_CANCELLED) {
        NSMutableDictionary *cancelled = [CancelledRun() mutableCopy]; cancelled[@"prefill_tokens"] = prefillTokens;
        cancelled[@"prefill_seconds"] = isfinite(prefillSeconds) ? @(prefillSeconds) : NSNull.null;
        cancelled[@"decode_prompt_tokens"] = NSNull.null; cancelled[@"decode_seconds"] = NSNull.null;
        [runtime reset]; *live = NO; return cancelled;
    }
    if (status != Q36_STATUS_OK) {
        [runtime reset]; *live = NO;
        if (error) *error = ProductError(503, [NSString stringWithFormat:@"CLI conversation update failed: %s stage=%u requested=%u effective=%u: %s", q36_status_name(status), diagnostic.stage, diagnostic.requested_tokens, diagnostic.effective_tokens, diagnostic.message]);
        return nil;
    }
    *inputApplied = YES;
    QCollector *collector = [QCollector new]; collector.reasoningData = [NSMutableData data]; collector.finalData = [NSMutableData data]; collector.writer = writer;
    q36_generation_request_t request = {&config->value, StreamCallback, (__bridge void *)collector};
    __block q36_generation_result_t result = {0};
    __block double decodeStart = NAN, decodeEnd = NAN;
    status = [runtime performForEpoch:epoch operation:^{ decodeStart = MonotonicSeconds();
        q36_status_t callStatus = [runtime generate:&request result:&result diagnostic:&diagnostic]; decodeEnd = MonotonicSeconds(); return callStatus; }];
    double decodeSeconds = isfinite(decodeStart) && isfinite(decodeEnd) && decodeEnd >= decodeStart ? decodeEnd - decodeStart : NAN;
    if (status == Q36_STATUS_CANCELLED) {
        NSMutableDictionary *cancelled = [CancelledRun() mutableCopy]; cancelled[@"completion_tokens"] = @(collector.tokenCount);
        cancelled[@"reasoning_tokens"] = @(collector.reasoningTokens); cancelled[@"final_answer_tokens"] = @(collector.finalTokens);
        cancelled[@"control_tokens"] = @(collector.controlTokens); cancelled[@"reasoning_utf8_bytes"] = @(collector.reasoningData.length);
        cancelled[@"final_utf8_bytes"] = @(collector.finalData.length); cancelled[@"utf8_bytes"] = @(collector.reasoningData.length + collector.finalData.length); cancelled[@"prefill_tokens"] = prefillTokens;
        cancelled[@"prefill_seconds"] = isfinite(prefillSeconds) ? @(prefillSeconds) : NSNull.null;
        cancelled[@"decode_prompt_tokens"] = NSNull.null;
        cancelled[@"decode_seconds"] = isfinite(decodeSeconds) ? @(decodeSeconds) : NSNull.null;
        [runtime reset]; *live = NO; return cancelled;
    }
    if (status != Q36_STATUS_OK) {
        [runtime reset]; *live = NO;
        if (error) *error = ProductError(504, [NSString stringWithFormat:@"CLI generation failed: %s stage=%u: %s", q36_status_name(status), diagnostic.stage, diagnostic.message]);
        return nil;
    }
    if (collector.invalidPhase || result.generated_tokens != collector.tokenCount || result.reasoning_tokens != collector.reasoningTokens ||
        result.final_answer_tokens != collector.finalTokens || result.control_tokens != collector.controlTokens ||
        result.generated_tokens != result.reasoning_tokens + result.final_answer_tokens + result.control_tokens) {
        [runtime reset]; *live = NO;
        if (error) *error = ProductError(505, @"q36 phase-event accounting did not match synchronous callback events");
        return nil;
    }
    q36_runtime_metrics_t afterGenerate = {0};
    BOOL afterGenerateValid = [runtime metrics:&afterGenerate] == Q36_STATUS_OK;
    NSArray *calls = [runtime copyToolCalls:error];
    if (!calls) { [runtime reset]; *live = NO; return nil; }
    NSString *reasoning = [[NSString alloc] initWithData:collector.reasoningData encoding:NSUTF8StringEncoding] ?: @"";
    NSString *text = [[NSString alloc] initWithData:collector.finalData encoding:NSUTF8StringEncoding] ?: @"";
    id decodePromptTokens = afterPrefillValid && result.input_tokens >= afterPrefill.physical_position_tokens ?
        @(result.input_tokens - afterPrefill.physical_position_tokens) : NSNull.null;
    *live = YES;
    uint64_t promptTokens = (uint64_t)result.input_tokens + (uint64_t)result.injected_transition_tokens;
    return @{@"text":text,@"reasoning":reasoning,@"tool_calls":calls,@"finish_reason":FinishReason(result.finish_reason,calls.count>0),
        @"q36_finish_reason":Q36FinishReasonName(result.finish_reason), @"prompt_tokens":@(promptTokens),
        @"completion_tokens":@(result.generated_tokens), @"reasoning_tokens":@(result.reasoning_tokens),
        @"final_answer_tokens":@(result.final_answer_tokens), @"control_tokens":@(result.control_tokens),
        @"injected_transition_tokens":@(result.injected_transition_tokens), @"final_phase_entered":@(result.final_phase_entered),
        @"reasoning_utf8_bytes":@(collector.reasoningData.length), @"final_utf8_bytes":@(collector.finalData.length),
        @"utf8_bytes":@(collector.reasoningData.length + collector.finalData.length),
        @"prefill_tokens":prefillTokens, @"prefill_seconds":isfinite(prefillSeconds) ? @(prefillSeconds) : NSNull.null,
        @"decode_prompt_tokens":decodePromptTokens, @"decode_seconds":isfinite(decodeSeconds) ? @(decodeSeconds) : NSNull.null,
        @"peak_footprint_bytes":afterGenerateValid ? @(afterGenerate.peak_physical_footprint_bytes) : NSNull.null,
        @"swapouts_delta_pages":afterGenerateValid ? @(afterGenerate.swapouts_delta_pages) : NSNull.null,
        @"pageouts_delta_pages":afterGenerateValid ? @(afterGenerate.pageouts_delta_pages) : NSNull.null,
        @"throttled_delta_pages":afterGenerateValid ? @(afterGenerate.throttled_delta_pages) : NSNull.null};
}

static NSArray<NSDictionary *> *ParseTools(id value, NSError **error) {
    if (!value) return @[];
    if (![value isKindOfClass:NSArray.class]) { if (error) *error = ProductError(520, @"tools must be an array"); return nil; }
    NSMutableArray *result = [NSMutableArray array]; NSMutableSet *names = [NSMutableSet set];
    for (id item in value) {
        if (![item isKindOfClass:NSDictionary.class] || ![item[@"type"] isEqual:@"function"] || ![item[@"function"] isKindOfClass:NSDictionary.class]) { if (error) *error = ProductError(521, @"only OpenAI function tools are supported"); return nil; }
        for (NSString *key in item) if (![@[@"type",@"function"] containsObject:key]) { if (error) *error = ProductError(524, [@"unsupported tool field: " stringByAppendingString:key]); return nil; }
        NSDictionary *function = item[@"function"]; NSString *name = function[@"name"], *description = function[@"description"] ?: @""; id parameters = function[@"parameters"] ?: @{};
        NSSet *allowed = [NSSet setWithArray:@[@"name",@"description",@"parameters"]];
        for (NSString *key in function) if (![allowed containsObject:key]) { if (error) *error = ProductError(522, [@"unsupported function field: " stringByAppendingString:key]); return nil; }
        if (![name isKindOfClass:NSString.class] || name.length == 0 || [names containsObject:name] || ![description isKindOfClass:NSString.class] || ![NSJSONSerialization isValidJSONObject:parameters]) { if (error) *error = ProductError(523, @"invalid or duplicate function definition"); return nil; }
        [names addObject:name]; [result addObject:item];
    }
    return result;
}

static NSArray<QMessage *> *ParseMessages(id value, NSError **error) {
    if (![value isKindOfClass:NSArray.class] || [value count] == 0) { if (error) *error = ProductError(530, @"messages must be a non-empty array"); return nil; }
    NSMutableArray<QMessage *> *messages = [NSMutableArray array]; NSMutableSet *callIDs = [NSMutableSet set]; NSUInteger retainedRGB = 0;
    for (id raw in value) {
        if (![raw isKindOfClass:NSDictionary.class]) { if (error) *error = ProductError(531, @"each message must be an object"); return nil; }
        NSString *role = raw[@"role"]; if (![role isKindOfClass:NSString.class]) { if (error) *error = ProductError(532, @"message role is required"); return nil; }
        QMessage *message = [QMessage new]; NSMutableString *text = [NSMutableString string];
        if ([role isEqualToString:@"system"]) message.role = Q36_ROLE_SYSTEM;
        else if ([role isEqualToString:@"user"]) message.role = Q36_ROLE_USER;
        else if ([role isEqualToString:@"assistant"]) message.role = Q36_ROLE_ASSISTANT;
        else if ([role isEqualToString:@"tool"]) message.role = Q36_ROLE_TOOL;
        else { if (error) *error = ProductError(533, @"unsupported message role"); return nil; }
        NSSet *allowedFields = message.role == Q36_ROLE_ASSISTANT ? [NSSet setWithArray:@[@"role",@"content",@"tool_calls"]] :
                               (message.role == Q36_ROLE_TOOL ? [NSSet setWithArray:@[@"role",@"content",@"tool_call_id",@"name"]] : [NSSet setWithArray:@[@"role",@"content"]]);
        for (NSString *field in raw) if (![allowedFields containsObject:field]) { if (error) *error = ProductError(545, [@"unsupported message field: " stringByAppendingString:field]); return nil; }
        id content = raw[@"content"];
        if ([content isKindOfClass:NSString.class]) [text appendString:content];
        else if ([content isKindOfClass:NSArray.class] && message.role == Q36_ROLE_USER) {
            for (id part in content) {
                if (![part isKindOfClass:NSDictionary.class] || ![part[@"type"] isKindOfClass:NSString.class]) { if (error) *error = ProductError(534, @"invalid content part"); return nil; }
                if ([part[@"type"] isEqual:@"text"] && [part[@"text"] isKindOfClass:NSString.class]) { for (NSString *key in part) if (![@[@"type",@"text"] containsObject:key]) { if (error) *error = ProductError(546, @"unsupported text content field"); return nil; } [text appendString:part[@"text"]]; }
                else if ([part[@"type"] isEqual:@"image_url"] && [part[@"image_url"] isKindOfClass:NSDictionary.class] && [part[@"image_url"][@"url"] isKindOfClass:NSString.class]) {
                    for (NSString *key in part) if (![@[@"type",@"image_url"] containsObject:key]) { if (error) *error = ProductError(547, @"unsupported image content field"); return nil; }
                    for (NSString *key in part[@"image_url"]) if (![key isEqual:@"url"]) { if (error) *error = ProductError(548, @"unsupported image_url field"); return nil; }
                    if (message.image) { if (error) *error = ProductError(535, @"at most one image is allowed per user turn"); return nil; }
                    message.image = DecodeDataURI(part[@"image_url"][@"url"], error); if (!message.image) return nil;
                    if (message.image.rgb.length > RGB_LIMIT - retainedRGB) { if (error) *error = ProductError(536, @"retained decoded RGB8 transcript exceeds 64 MiB"); return nil; }
                    retainedRGB += message.image.rgb.length;
                } else { if (error) *error = ProductError(537, @"unsupported content part"); return nil; }
            }
        } else if (content == [NSNull null] && message.role == Q36_ROLE_ASSISTANT) {
        } else { if (error) *error = ProductError(538, @"unsupported message content"); return nil; }
        message.content = UTF8Data(text);
        id calls = raw[@"tool_calls"];
        if (calls) {
            if (message.role != Q36_ROLE_ASSISTANT || ![calls isKindOfClass:NSArray.class] || [calls count] == 0) { if (error) *error = ProductError(539, @"tool_calls require an assistant message"); return nil; }
            NSMutableArray *parsedCalls = [NSMutableArray array];
            for (id item in calls) {
                NSDictionary *function = [item isKindOfClass:NSDictionary.class] ? item[@"function"] : nil;
                NSString *cid = item[@"id"], *type = item[@"type"], *name = function[@"name"], *arguments = function[@"arguments"];
                if (![cid isKindOfClass:NSString.class] || cid.length == 0 || [callIDs containsObject:cid] || ![type isEqual:@"function"] || ![name isKindOfClass:NSString.class] || name.length == 0 || ![arguments isKindOfClass:NSString.class] || !DataIsUTF8(UTF8Data(arguments))) { if (error) *error = ProductError(540, @"invalid or duplicate assistant tool call"); return nil; }
                [callIDs addObject:cid]; [parsedCalls addObject:[@{@"id":cid,@"name":name,@"arguments":arguments,@"resolved":@NO} mutableCopy]];
            }
            message.toolCalls = parsedCalls;
        }
        if (message.role == Q36_ROLE_TOOL) {
            NSString *cid = raw[@"tool_call_id"], *suppliedName = raw[@"name"];
            if (![cid isKindOfClass:NSString.class] || cid.length == 0) { if (error) *error = ProductError(541, @"tool message requires tool_call_id"); return nil; }
            NSMutableDictionary *call = FindUnresolvedCall(messages, cid, error); if (!call) return nil;
            if (suppliedName && (![suppliedName isKindOfClass:NSString.class] || ![suppliedName isEqualToString:call[@"name"]])) { if (error) *error = ProductError(542, @"tool name does not match tool_call_id"); return nil; }
            call[@"resolved"] = @YES; message.toolCallId = UTF8Data(cid); message.toolName = UTF8Data(call[@"name"]);
        }
        if (message.role != Q36_ROLE_ASSISTANT && calls) { if (error) *error = ProductError(543, @"tool_calls only allowed on assistant messages"); return nil; }
        if (message.role != Q36_ROLE_USER && message.image) { if (error) *error = ProductError(544, @"images only allowed on user messages"); return nil; }
        [messages addObject:message];
    }
    return messages;
}

static NSDictionary *OpenAIToolCalls(NSArray<NSDictionary *> *calls, BOOL includeIndex) {
    NSMutableArray *result = [NSMutableArray array]; NSUInteger index = 0;
    for (NSDictionary *call in calls) {
        NSMutableDictionary *item = [@{@"id":call[@"id"],@"type":@"function",@"function":@{@"name":call[@"name"],@"arguments":call[@"arguments"]}} mutableCopy];
        if (includeIndex) item[@"index"] = @(index);
        [result addObject:item]; index++;
    }
    return @{ @"tool_calls": result };
}

static NSDictionary *OpenAIUsage(NSDictionary *run) {
    NSNumber *prompt = run[@"prompt_tokens"], *completion = run[@"completion_tokens"];
    return @{@"prompt_tokens":prompt,
        @"completion_tokens":completion,
        @"total_tokens":@(prompt.unsignedLongLongValue + completion.unsignedLongLongValue),
        @"completion_tokens_details":@{@"reasoning_tokens":run[@"reasoning_tokens"],
            @"final_answer_tokens":run[@"final_answer_tokens"],
            @"control_tokens":run[@"control_tokens"]}};
}

static NSDictionary *OpenAIResponse(NSDictionary *run) {
    NSMutableDictionary *message = [@{@"role":@"assistant",@"content":run[@"text"],@"reasoning_content":run[@"reasoning"]} mutableCopy];
    NSArray *calls = run[@"tool_calls"]; if (calls.count) message[@"tool_calls"] = OpenAIToolCalls(calls, NO)[@"tool_calls"];
    return @{@"id":[@"chatcmpl-" stringByAppendingString:NSUUID.UUID.UUIDString],@"object":@"chat.completion",@"created":@((long long)NSDate.date.timeIntervalSince1970),@"model":MODEL_ID,
        @"choices":@[@{@"index":@0,@"message":message,@"finish_reason":run[@"finish_reason"]}],
        @"usage":OpenAIUsage(run)};
}

static NSData *JSONData(id object) { return [NSJSONSerialization dataWithJSONObject:object options:0 error:NULL] ?: [NSData data]; }
static NSString *JSONString(id object) { return [[NSString alloc] initWithData:JSONData(object) encoding:NSUTF8StringEncoding] ?: @"{}"; }

@interface AppOptions : NSObject
@property(nonatomic, strong) NSString *releaseDir;
@property(nonatomic, strong) NSString *profile;
@property(nonatomic, strong) NSString *advanced;
@property(nonatomic, strong) NSString *system;
@property(nonatomic, strong) NSString *toolsPath;
@property(nonatomic, strong) NSString *host;
@property(nonatomic) uint32_t context;
@property(nonatomic, strong) NSDictionary *generation;
@property(nonatomic) uint16_t port;
@end
@implementation AppOptions @end

static void PrintHelp(void) {
    fprintf(stderr,
        "usage: q36-local chat|serve [options]\n"
        "  --release-dir ABS      producer-authenticated q36 release\n"
        "  --profile NAME         conservative|shared-machine|aggressive|entire-machine\n"
        "  --memory-bytes UINT64  exact advanced budget\n"
        "  --context TOKENS       1024..262144 (default 32768)\n"
        "  --max-tokens N         total generated-event limit (default 4096)\n"
        "  --temperature F --top-p F --top-k N --seed N\n"
        "  --thinking model_default|enabled|disabled\n"
        "  --reasoning-budget N   -1 unlimited, 0 immediate final, or positive limit\n"
        "  --reasoning-budget-message TEXT  optional transition text (max 1024 UTF-8 bytes)\n"
        "  --stop TEXT --stop-token ID (repeatable)\n"
        "  --system TEXT --tools ABS_JSON_FILE (chat)\n"
        "  --host ADDRESS         serve IPv4 address (default 127.0.0.1)\n"
        "  --port N               serve port (default 8080)\n");
}

static BOOL ParseUIntString(NSString *text, uint64_t max, uint64_t *value) {
    return ParseASCIIUnsigned(text, max, value);
}

static BOOL ParseReasoningBudgetString(NSString *text, int64_t *value) {
    if ([text isEqualToString:@"-1"]) { *value = Q36_REASONING_BUDGET_UNLIMITED; return YES; }
    uint64_t parsed = 0;
    if (!ParseASCIIUnsigned(text, UINT32_MAX, &parsed)) return NO;
    *value = (int64_t)parsed;
    return YES;
}

static BOOL IsIPv4Address(NSString *text) {
    struct in_addr address = {0};
    return text.length > 0 && inet_pton(AF_INET, text.UTF8String, &address) == 1;
}

static BOOL ParseOptions(int argc, const char *argv[], AppOptions *options, NSError **error) {
    options.profile = @"shared-machine"; options.host = @"127.0.0.1"; options.context = Q36_CONTEXT_DEFAULT_TOKENS; options.port = 8080;
    NSMutableDictionary *generation = [NSMutableDictionary dictionary]; NSMutableArray *stops = [NSMutableArray array], *tokens = [NSMutableArray array];
    NSString *environmentRelease = NSProcessInfo.processInfo.environment[@"Q36_RELEASE_DIR"];
    if (environmentRelease) options.releaseDir = environmentRelease;
    for (int i = 2; i < argc; ++i) {
        NSString *arg = @(argv[i]); if ([arg isEqualToString:@"--help"]) { PrintHelp(); exit(0); }
        if (i + 1 >= argc) { if (error) *error = ProductError(550, [@"missing value for " stringByAppendingString:arg]); return NO; }
        NSString *value = @(argv[++i]); uint64_t integer = 0; int64_t reasoningBudget = 0;
        if ([arg isEqualToString:@"--release-dir"]) options.releaseDir = value;
        else if ([arg isEqualToString:@"--profile"]) options.profile = value;
        else if ([arg isEqualToString:@"--memory-bytes"]) options.advanced = value;
        else if ([arg isEqualToString:@"--context"] && ParseUIntString(value, UINT32_MAX, &integer)) options.context = (uint32_t)integer;
        else if ([arg isEqualToString:@"--max-tokens"] && ParseUIntString(value, UINT32_MAX, &integer)) generation[@"max_tokens"] = @(integer);
        else if ([arg isEqualToString:@"--top-k"] && ParseUIntString(value, UINT32_MAX, &integer)) generation[@"top_k"] = @(integer);
        else if ([arg isEqualToString:@"--seed"] && ParseUIntString(value, UINT64_C(9007199254740991), &integer)) generation[@"seed"] = @(integer);
        else if ([arg isEqualToString:@"--stop-token"] && ParseUIntString(value, UINT32_MAX, &integer)) [tokens addObject:@(integer)];
        else if ([arg isEqualToString:@"--temperature"]) generation[@"temperature"] = @([value doubleValue]);
        else if ([arg isEqualToString:@"--top-p"]) generation[@"top_p"] = @([value doubleValue]);
        else if ([arg isEqualToString:@"--thinking"]) generation[@"thinking"] = value;
        else if ([arg isEqualToString:@"--reasoning-budget"] && ParseReasoningBudgetString(value, &reasoningBudget)) generation[@"reasoning_budget"] = @(reasoningBudget);
        else if ([arg isEqualToString:@"--reasoning-budget-message"]) generation[@"reasoning_budget_message"] = value;
        else if ([arg isEqualToString:@"--stop"]) [stops addObject:value];
        else if ([arg isEqualToString:@"--system"]) options.system = value;
        else if ([arg isEqualToString:@"--tools"]) options.toolsPath = value;
        else if ([arg isEqualToString:@"--host"] && IsIPv4Address(value)) options.host = value;
        else if ([arg isEqualToString:@"--host"]) { if (error) *error = ProductError(552, [NSString stringWithFormat:@"--host requires a valid IPv4 address, got: %@", value]); return NO; }
        else if ([arg isEqualToString:@"--port"] && ParseUIntString(value, UINT16_MAX, &integer) && integer > 0) options.port = (uint16_t)integer;
        else { if (error) *error = ProductError(551, [@"invalid option or value: " stringByAppendingString:arg]); return NO; }
    }
    if (stops.count) generation[@"stop"] = stops; if (tokens.count) generation[@"q36_stop_tokens"] = tokens;
    options.generation = generation;
    if (!options.releaseDir) {
        NSString *executable = NSBundle.mainBundle.executablePath.stringByStandardizingPath;
        options.releaseDir = [[[executable stringByDeletingLastPathComponent] stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"q36-release"];
    }
    if (options.context < Q36_CONTEXT_MIN_TOKENS || options.context > Q36_CONTEXT_MAX_TOKENS) { if (error) *error = ProductError(553, @"context must be 1024..262144"); return NO; }
    return YES;
}

static NSArray<NSDictionary *> *LoadToolFile(NSString *path, NSError **error) {
    if (!path) return @[];
    if (![path isAbsolutePath]) { if (error) *error = ProductError(560, @"--tools requires an absolute path"); return nil; }
    NSData *data = [NSData dataWithContentsOfFile:path options:0 error:error]; if (!data || data.length > 1024u*1024u) { if (error && !*error) *error = ProductError(561, @"tool file exceeds 1 MiB"); return nil; }
    id json = [NSJSONSerialization JSONObjectWithData:data options:0 error:error];
    if ([json isKindOfClass:NSDictionary.class]) json = json[@"tools"];
    return ParseTools(json, error);
}

static void PrintPlan(QRuntime *runtime) {
    q36_support_report_t support = runtime.support; q36_resource_plan_t plan = runtime.plan;
    fprintf(stderr, "device=%s physical_bytes=%llu budget_bytes=%llu requested_context=%u effective_context=%u regime=%s accounted_bytes=%llu committed_bytes=%llu\n",
        support.device_name, support.physical_memory_bytes, plan.budget_bytes, plan.requested_context_tokens,
        plan.effective_context_tokens, plan.execution_regime == Q36_EXECUTION_RESIDENT ? "resident" : "constrained",
        plan.accounted_allocation_bytes, plan.committed_budget_bytes);
    if (plan.effective_context_tokens == Q36_CONTEXT_MAX_TOKENS) fprintf(stderr, "notice: 262144 tokens are capacity-qualified, not full-length inference-certified\n");
}

static int RunChat(AppOptions *options) {
    NSError *error = nil; QRuntime *runtime = [[QRuntime alloc] initWithRelease:options.releaseDir profile:options.profile advanced:options.advanced context:options.context error:&error];
    if (!runtime) { fprintf(stderr, "q36-local: %s\n", error.localizedDescription.UTF8String); return 1; }
    PrintPlan(runtime); NSArray *tools = LoadToolFile(options.toolsPath, &error); if (!tools) { fprintf(stderr, "q36-local: %s\n", error.localizedDescription.UTF8String); return 1; }
    GenerationConfig generation; if (!ParseGeneration(@{}, options.generation, &generation, &error)) { fprintf(stderr, "q36-local: %s\n", error.localizedDescription.UTF8String); return 1; }
    NSMutableArray<QMessage *> *messages = [NSMutableArray array]; if (options.system) [messages addObject:TextMessage(Q36_ROLE_SYSTEM, options.system)];
    __block QRuntime *signalRuntime = runtime; signal(SIGINT, SIG_IGN);
    dispatch_queue_t signalQueue = dispatch_queue_create("q36-local.signal", DISPATCH_QUEUE_SERIAL);
    dispatch_source_t source = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGINT, 0, signalQueue);
    dispatch_source_set_event_handler(source, ^{ uint64_t epoch = signalRuntime.activeEpoch; if (epoch) [signalRuntime cancelEpoch:epoch]; }); dispatch_resume(source);
    QImage *pendingImage = nil; BOOL live = NO; char *line = NULL; size_t capacity = 0;
    while (true) {
        fputs("q36> ", stdout); fflush(stdout); ssize_t length = getline(&line, &capacity, stdin); if (length < 0) break;
        while (length > 0 && (line[length-1] == '\n' || line[length-1] == '\r')) line[--length] = 0;
        NSString *input = [[NSString alloc] initWithBytes:line length:(NSUInteger)length encoding:NSUTF8StringEncoding]; if (!input) { fprintf(stderr, "invalid UTF-8 input\n"); continue; }
        if ([input isEqualToString:@"/quit"]) break;
        if ([input isEqualToString:@"/reset"]) { [messages removeAllObjects]; if (options.system) [messages addObject:TextMessage(Q36_ROLE_SYSTEM, options.system)]; pendingImage = nil; [runtime reset]; live = NO; continue; }
        if ([input hasPrefix:@"/image "]) { pendingImage = DecodeImageFile([input substringFromIndex:7], &error); if (!pendingImage) fprintf(stderr, "image: %s\n", error.localizedDescription.UTF8String); else fprintf(stderr, "image attached: %ux%u RGB8\n", pendingImage.width, pendingImage.height); continue; }
        BOOL isToolResult = [input hasPrefix:@"/tool-result "];
        QMessage *pending = nil; NSMutableDictionary *resolvedCall = nil;
        if (isToolResult) {
            NSString *rest = [input substringFromIndex:13]; NSRange space = [rest rangeOfString:@" "];
            if (space.location == NSNotFound) { fprintf(stderr, "usage: /tool-result CALL_ID TEXT_OR_JSON\n"); continue; }
            NSString *cid = [rest substringToIndex:space.location], *payload = [rest substringFromIndex:space.location+1];
            resolvedCall = FindUnresolvedCall(messages, cid, &error); if (!resolvedCall) { fprintf(stderr, "tool result: %s\n", error.localizedDescription.UTF8String); continue; }
            pending = TextMessage(Q36_ROLE_TOOL, payload); pending.toolCallId = UTF8Data(cid); pending.toolName = UTF8Data(resolvedCall[@"name"]);
        } else {
            QMessage *user = TextMessage(Q36_ROLE_USER, input); user.image = pendingImage; pendingImage = nil;
            NSUInteger total = 0; for (QMessage *m in messages) total += m.image.rgb.length;
            if (user.image.rgb.length > RGB_LIMIT - total) { fprintf(stderr, "image: retained RGB8 transcript exceeds 64 MiB\n"); continue; }
            pending = user;
        }
        BOOL inputApplied = NO;
        __block BOOL wroteReasoning = NO, wroteFinal = NO;
        NSDictionary *run = RunCLIConversation(runtime, messages, pending, tools, &generation, &live, &inputApplied,
            ^(q36_stream_phase_t phase, NSData *bytes) {
                if (phase == Q36_STREAM_PHASE_FINAL && wroteReasoning && !wroteFinal) fputs("\n\n", stdout);
                fwrite(bytes.bytes, 1, bytes.length, stdout); fflush(stdout);
                if (phase == Q36_STREAM_PHASE_REASONING) wroteReasoning = YES;
                if (phase == Q36_STREAM_PHASE_FINAL) wroteFinal = YES;
            }, &error);
        fputc('\n', stdout);
        if (inputApplied) { if (resolvedCall) resolvedCall[@"resolved"] = @YES; [messages addObject:pending]; }
        if (!run) { fprintf(stderr, "q36-local: %s\n", error.localizedDescription.UTF8String); continue; }
        BOOL tokenLimit = [run[@"finish_reason"] isEqual:@"length"];
        BOOL noVisibleOutput = [run[@"utf8_bytes"] unsignedLongLongValue] == 0 && [run[@"tool_calls"] count] == 0;
        BOOL noFinalAnswer = [run[@"final_utf8_bytes"] unsignedLongLongValue] == 0 && [run[@"tool_calls"] count] == 0;
        fprintf(stderr, "turn: prefill_tokens=%s prefill_seconds=%s prefill_tok_s=%s generated_tokens=%s reasoning_tokens=%s final_answer_tokens=%s control_tokens=%s injected_transition_tokens=%s final_phase_entered=%s decode_seconds=%s decode_tok_s=%s decode_prompt_tokens=%s finish=%s utf8_bytes=%s reasoning_utf8_bytes=%s final_utf8_bytes=%s peak_footprint_bytes=%s swapouts_delta_pages=%s pageouts_delta_pages=%s throttled_delta_pages=%s%s\n",
            [MetricCount(run[@"prefill_tokens"]) UTF8String], [MetricSeconds(run[@"prefill_seconds"]) UTF8String],
            [MetricRate(run[@"prefill_tokens"], run[@"prefill_seconds"]) UTF8String],
            [MetricCount(run[@"completion_tokens"]) UTF8String], [MetricCount(run[@"reasoning_tokens"]) UTF8String],
            [MetricCount(run[@"final_answer_tokens"]) UTF8String], [MetricCount(run[@"control_tokens"]) UTF8String],
            [MetricCount(run[@"injected_transition_tokens"]) UTF8String], [run[@"final_phase_entered"] boolValue] ? "true" : "false",
            [MetricSeconds(run[@"decode_seconds"]) UTF8String],
            [MetricRate(run[@"completion_tokens"], run[@"decode_seconds"]) UTF8String],
            [MetricCount(run[@"decode_prompt_tokens"]) UTF8String], [run[@"q36_finish_reason"] UTF8String],
            [MetricCount(run[@"utf8_bytes"]) UTF8String], [MetricCount(run[@"reasoning_utf8_bytes"]) UTF8String], [MetricCount(run[@"final_utf8_bytes"]) UTF8String],
            [MetricCount(run[@"peak_footprint_bytes"]) UTF8String], [MetricCount(run[@"swapouts_delta_pages"]) UTF8String],
            [MetricCount(run[@"pageouts_delta_pages"]) UTF8String], [MetricCount(run[@"throttled_delta_pages"]) UTF8String],
            tokenLimit ? "; maximum total output token limit reached" : (noVisibleOutput ? "; model completed without visible UTF-8 output" : (noFinalAnswer ? "; model completed before producing a visible final answer" : "")));
        if ([run[@"finish_reason"] isEqual:@"cancelled"]) { [runtime reset]; live = NO; fprintf(stderr, "generation cancelled; sequence reset and reusable\n"); continue; }
        if (noVisibleOutput) { [runtime reset]; live = NO; continue; }
        if (!noFinalAnswer || [run[@"tool_calls"] count]) {
            QMessage *assistant = TextMessage(Q36_ROLE_ASSISTANT, run[@"text"]); assistant.toolCalls = run[@"tool_calls"]; [messages addObject:assistant];
        }
        for (NSDictionary *call in run[@"tool_calls"]) fprintf(stdout, "tool_call id=%s name=%s arguments=%s\n", [call[@"id"] UTF8String], [call[@"name"] UTF8String], [call[@"arguments"] UTF8String]);
    }
    free(line); dispatch_source_cancel(source); signalRuntime = nil; return 0;
}

@interface QHTTPContext : NSObject
@property(nonatomic, strong) QRuntime *runtime;
@property(nonatomic, strong) NSLock *lock;
@property(nonatomic) nw_connection_t connection;
@property(nonatomic) BOOL disconnected;
@property(nonatomic) uint64_t epoch;
@property(nonatomic) uint64_t requestID;
@property(nonatomic) BOOL ownsBusySlot;
- (BOOL)sendData:(NSData *)data final:(BOOL)final;
@end

@implementation QHTTPContext
- (instancetype)init { self = [super init]; if (self) _lock = [NSLock new]; return self; }
- (BOOL)sendData:(NSData *)data final:(BOOL)final {
    [_lock lock]; BOOL gone = _disconnected; [_lock unlock]; if (gone) return NO;
    void *copy = malloc(MAX(data.length, 1u)); if (!copy) return NO; if (data.length) memcpy(copy, data.bytes, data.length);
    dispatch_data_t payload = dispatch_data_create(copy, data.length, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0); __block nw_error_t sendError = NULL;
    nw_connection_send(_connection, payload, NW_CONNECTION_DEFAULT_MESSAGE_CONTEXT, final, ^(nw_error_t e) { sendError = e; dispatch_semaphore_signal(semaphore); });
    dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
    if (sendError) { [_lock lock]; _disconnected = YES; uint64_t epoch = _epoch; QRuntime *runtime = _runtime; [_lock unlock]; if (epoch) dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^{ [runtime cancelEpoch:epoch]; }); return NO; }
    return YES;
}
@end

static NSData *HTTPResponse(NSInteger status, NSString *contentType, NSData *body) {
    NSString *reason = status == 200 ? @"OK" : (status == 400 ? @"Bad Request" : (status == 404 ? @"Not Found" : (status == 429 ? @"Too Many Requests" : @"Internal Server Error")));
    NSString *header = [NSString stringWithFormat:@"HTTP/1.1 %ld %@\r\nContent-Type: %@\r\nContent-Length: %lu\r\nConnection: close\r\n\r\n",(long)status,reason,contentType,(unsigned long)body.length];
    NSMutableData *data = [UTF8Data(header) mutableCopy]; [data appendData:body]; return data;
}

static NSData *JSONErrorResponse(NSInteger status, NSString *message) {
    return HTTPResponse(status, @"application/json", JSONData(@{@"error":@{@"message":message ?: @"error",@"type":@"invalid_request_error"}}));
}

static NSData *SSEFrame(id object) { return UTF8Data([NSString stringWithFormat:@"data: %@\n\n", JSONString(object)]); }

static NSDictionary *ParseHTTPRequest(NSData *data, NSError **error) {
    const uint8_t marker[] = {'\r','\n','\r','\n'}; NSRange boundary = [data rangeOfData:[NSData dataWithBytes:marker length:4] options:0 range:NSMakeRange(0,data.length)];
    if (boundary.location == NSNotFound || boundary.location + 4 > HEADER_LIMIT) { if (error) *error = ProductError(600, @"invalid or oversized HTTP headers"); return nil; }
    NSData *headerData = [data subdataWithRange:NSMakeRange(0,boundary.location)]; NSString *headersText = [[NSString alloc] initWithData:headerData encoding:NSASCIIStringEncoding];
    NSArray<NSString *> *lines = [headersText componentsSeparatedByString:@"\r\n"]; if (!headersText || lines.count == 0 || [UTF8Data(lines[0]) length] > REQUEST_LINE_LIMIT) { if (error) *error = ProductError(601, @"invalid HTTP request line"); return nil; }
    NSArray *parts = [lines[0] componentsSeparatedByString:@" "]; if (parts.count != 3 || ![parts[2] isEqual:@"HTTP/1.1"]) { if (error) *error = ProductError(602, @"only HTTP/1.1 is supported"); return nil; }
    NSMutableDictionary *headers = [NSMutableDictionary dictionary];
    for (NSUInteger i = 1; i < lines.count; ++i) { NSRange colon = [lines[i] rangeOfString:@":"]; if (colon.location == NSNotFound) { if (error) *error = ProductError(603, @"malformed header"); return nil; }
        NSString *key = [[[lines[i] substringToIndex:colon.location] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] lowercaseString]; NSString *value = [[lines[i] substringFromIndex:colon.location+1] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        if (headers[key]) { if (error) *error = ProductError(604, @"duplicate headers are unsupported"); return nil; } headers[key] = value;
    }
    NSUInteger contentLength = 0; NSString *method = parts[0];
    if (headers[@"transfer-encoding"]) { if (error) *error = ProductError(609, @"HTTP transfer coding is unsupported"); return nil; }
    if ([method isEqual:@"POST"]) { uint64_t parsed; if (!headers[@"content-length"] || !ParseUIntString(headers[@"content-length"], BODY_LIMIT, &parsed)) { if (error) *error = ProductError(605, @"POST requires Content-Length <=24 MiB"); return nil; } contentLength = (NSUInteger)parsed;
        if (![[headers[@"content-type"] lowercaseString] hasPrefix:@"application/json"]) { if (error) *error = ProductError(606, @"POST requires application/json"); return nil; }
    } else if (![method isEqual:@"GET"]) { if (error) *error = ProductError(607, @"method not supported"); return nil; }
    NSUInteger bodyStart = boundary.location + 4; if (data.length != bodyStart + contentLength) { if (error) *error = ProductError(608, @"HTTP body length mismatch"); return nil; }
    return @{@"method":method,@"path":parts[1],@"headers":headers,@"body":[data subdataWithRange:NSMakeRange(bodyStart,contentLength)]};
}

@interface QServer : NSObject
@property(nonatomic, strong) QRuntime *runtime;
@property(nonatomic) nw_listener_t listener;
@property(nonatomic) dispatch_queue_t ioQueue;
@property(nonatomic) dispatch_queue_t workerQueue;
@property(nonatomic, strong) NSLock *busyLock;
@property(nonatomic, strong) NSDictionary *generationDefaults;
@property(nonatomic) BOOL busy;
@property(nonatomic) BOOL traceLifecycle;
@property(nonatomic) uint64_t nextRequestID;
- (void)accept:(nw_connection_t)connection;
- (void)process:(NSData *)request context:(QHTTPContext *)context;
- (void)releaseBusySlot:(QHTTPContext *)context;
- (void)completeContext:(QHTTPContext *)context response:(NSData *)response;
@end

static NSUInteger ExpectedRequestLength(NSData *data, BOOL *known, NSError **error) {
    *known = NO; const uint8_t marker[] = {'\r','\n','\r','\n'};
    NSRange boundary = [data rangeOfData:[NSData dataWithBytes:marker length:4] options:0 range:NSMakeRange(0,data.length)];
    if (boundary.location == NSNotFound) { if (data.length > HEADER_LIMIT) { if (error) *error = ProductError(610, @"HTTP headers exceed 32 KiB"); } return 0; }
    if (boundary.location + 4 > HEADER_LIMIT) { if (error) *error = ProductError(611, @"HTTP headers exceed 32 KiB"); return 0; }
    NSString *text = [[NSString alloc] initWithData:[data subdataWithRange:NSMakeRange(0,boundary.location)] encoding:NSASCIIStringEncoding];
    if (!text) { if (error) *error = ProductError(612, @"headers must be ASCII"); return 0; }
    NSArray *lines = [text componentsSeparatedByString:@"\r\n"]; if (lines.count == 0 || UTF8Data(lines[0]).length > REQUEST_LINE_LIMIT) { if (error) *error = ProductError(613, @"request line exceeds 8 KiB"); return 0; }
    BOOL post = [lines[0] hasPrefix:@"POST "]; NSUInteger length = 0; BOOL found = NO;
    for (NSUInteger i = 1; i < lines.count; ++i) { NSRange colon = [lines[i] rangeOfString:@":"]; if (colon.location == NSNotFound) continue;
        NSString *key = [[[lines[i] substringToIndex:colon.location] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet] lowercaseString];
        if ([key isEqual:@"content-length"]) { uint64_t value; NSString *v = [[lines[i] substringFromIndex:colon.location+1] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet]; if (found || !ParseUIntString(v,BODY_LIMIT,&value)) { if (error) *error = ProductError(614,@"invalid Content-Length"); return 0; } found=YES; length=(NSUInteger)value; }
    }
    if (post && !found) { if (error) *error = ProductError(615,@"POST requires Content-Length"); return 0; }
    if (length > NSUIntegerMax - boundary.location - 4u) { if (error) *error = ProductError(616,@"request length overflow"); return 0; }
    *known = YES; return boundary.location + 4u + length;
}

static void ReceiveRequest(QServer *server, QHTTPContext *context, NSMutableData *buffer) {
    nw_connection_receive(context.connection, 1, 64u*1024u, ^(dispatch_data_t content, nw_content_context_t messageContext, bool complete, nw_error_t receiveError) {
        (void)messageContext;
        if (content) { const void *bytes = NULL; size_t size = 0; dispatch_data_t mapped = dispatch_data_create_map(content, &bytes, &size); if (mapped && size) [buffer appendBytes:bytes length:size]; }
        NSError *error = nil; BOOL known = NO; NSUInteger expected = ExpectedRequestLength(buffer, &known, &error);
        if (error || buffer.length > HEADER_LIMIT + BODY_LIMIT) { [context sendData:JSONErrorResponse(400,error.localizedDescription ?: @"request too large") final:YES]; nw_connection_cancel(context.connection); return; }
        if (known && buffer.length >= expected) {
            if (buffer.length != expected) { [context sendData:JSONErrorResponse(400,@"exactly one request per connection is supported") final:YES]; nw_connection_cancel(context.connection); return; }
            [server.busyLock lock]; context.requestID=++server.nextRequestID; BOOL wasBusy = server.busy; if (!wasBusy) { server.busy = YES; context.ownsBusySlot=YES; } [server.busyLock unlock];
            if (wasBusy) { if(server.traceLifecycle)fprintf(stderr,"http_lifecycle request=%llu event=slot_rejected\n",context.requestID); [context sendData:JSONErrorResponse(429,@"one inference request is already active") final:YES]; nw_connection_cancel(context.connection); return; }
            if(server.traceLifecycle)fprintf(stderr,"http_lifecycle request=%llu event=slot_acquired\n",context.requestID);
            dispatch_async(server.workerQueue, ^{ [server process:[buffer copy] context:context]; }); return;
        }
        if (complete || receiveError) { [context sendData:JSONErrorResponse(400,@"incomplete HTTP request") final:YES]; nw_connection_cancel(context.connection); return; }
        ReceiveRequest(server, context, buffer);
    });
}

@implementation QServer
- (instancetype)init { self=[super init]; if (self) { _ioQueue=dispatch_queue_create("q36-local.io",DISPATCH_QUEUE_CONCURRENT); _workerQueue=dispatch_queue_create("q36-local.worker",DISPATCH_QUEUE_SERIAL); _busyLock=[NSLock new]; _traceLifecycle=[NSProcessInfo.processInfo.environment[@"Q36_HTTP_LIFECYCLE_TRACE"] boolValue]; } return self; }
- (void)releaseBusySlot:(QHTTPContext *)context {
    [context.lock lock]; context.epoch=0; [context.lock unlock];
    [self.busyLock lock]; BOOL owned=context.ownsBusySlot; if(owned){context.ownsBusySlot=NO;self.busy=NO;} [self.busyLock unlock];
    if(owned&&self.traceLifecycle)fprintf(stderr,"http_lifecycle request=%llu event=slot_released\n",context.requestID);
}
- (void)completeContext:(QHTTPContext *)context response:(NSData *)response {
    [self releaseBusySlot:context]; BOOL sent=[context sendData:response final:YES];
    if(self.traceLifecycle)fprintf(stderr,"http_lifecycle request=%llu event=response_final_sent success=%u\n",context.requestID,sent?1u:0u);
    nw_connection_cancel(context.connection);
}
- (void)accept:(nw_connection_t)connection {
    QHTTPContext *context=[QHTTPContext new]; context.connection=connection; context.runtime=_runtime;
    nw_connection_set_queue(connection,_ioQueue);
    nw_connection_set_state_changed_handler(connection,^(nw_connection_state_t state,nw_error_t error){ (void)error; if(state==nw_connection_state_failed||state==nw_connection_state_cancelled){ [context.lock lock]; context.disconnected=YES; uint64_t epoch=context.epoch; [context.lock unlock]; if(epoch) [context.runtime cancelEpoch:epoch]; }});
    nw_connection_start(connection); ReceiveRequest(self,context,[NSMutableData data]);
}
- (void)process:(NSData *)requestData context:(QHTTPContext *)context {
    @autoreleasepool {
        NSError *error=nil; NSDictionary *request=ParseHTTPRequest(requestData,&error);
        if(!request){ [self completeContext:context response:JSONErrorResponse(400,error.localizedDescription)]; return; }
        NSString *method=request[@"method"],*path=request[@"path"];
        if([method isEqual:@"GET"]&&[path isEqual:@"/v1/models"]){ NSDictionary *models=@{@"object":@"list",@"data":@[@{@"id":MODEL_ID,@"object":@"model",@"owned_by":@"local"}]}; [self completeContext:context response:HTTPResponse(200,@"application/json",JSONData(models))]; return; }
        if(![method isEqual:@"POST"]||![path isEqual:@"/v1/chat/completions"]){ [self completeContext:context response:JSONErrorResponse(404,@"endpoint not supported")]; return; }
        id json=[NSJSONSerialization JSONObjectWithData:request[@"body"] options:0 error:&error]; if(![json isKindOfClass:NSDictionary.class]){ [self completeContext:context response:JSONErrorResponse(400,error.localizedDescription?:@"JSON object required")]; return; }
        NSSet *allowed=[NSSet setWithArray:@[@"model",@"messages",@"tools",@"stream",@"max_tokens",@"max_completion_tokens",@"temperature",@"top_p",@"stop",@"top_k",@"seed",@"thinking",@"reasoning_effort",@"reasoning_budget",@"reasoning_budget_message",@"q36_stop_tokens"]];
        for(NSString *key in json) if(![allowed containsObject:key]){ [self completeContext:context response:JSONErrorResponse(400,[@"unsupported request field: " stringByAppendingString:key])]; return; }
        if(![json[@"model"] isEqual:MODEL_ID]){ [self completeContext:context response:JSONErrorResponse(400,@"unknown model")]; return; }
        BOOL stream=NO; if(json[@"stream"]){ if(CFGetTypeID((__bridge CFTypeRef)json[@"stream"])!=CFBooleanGetTypeID()){ [self completeContext:context response:JSONErrorResponse(400,@"stream must be boolean")]; return; } stream=[json[@"stream"] boolValue]; }
        NSArray *messages=ParseMessages(json[@"messages"],&error); NSArray *tools=messages?ParseTools(json[@"tools"],&error):nil; GenerationConfig generation;
        if(!messages||!tools||!ParseGeneration(_generationDefaults ?: @{},json,&generation,&error)){ [self completeContext:context response:JSONErrorResponse(400,error.localizedDescription)]; return; }
        if(generation.value.maximum_output_tokens>_runtime.plan.effective_context_tokens){ [self completeContext:context response:JSONErrorResponse(400,@"maximum output tokens exceed effective context capacity")]; return; }
        NSString *responseID=[@"chatcmpl-" stringByAppendingString:NSUUID.UUID.UUIDString];
        BOOL (^isDisconnected)(void)=^BOOL{ [context.lock lock]; BOOL value=context.disconnected; [context.lock unlock]; return value; };
        uint64_t (^publish)(uint64_t)=^uint64_t(uint64_t epoch){ [context.lock lock]; context.epoch=epoch; BOOL gone=context.disconnected; [context.lock unlock]; if(gone)[context.runtime cancelEpoch:epoch]; return epoch; };
        if(!stream){ NSDictionary *run=RunConversation(_runtime,messages,tools,&generation,nil,publish,isDisconnected,&error); if(self.traceLifecycle)fprintf(stderr,"http_lifecycle request=%llu event=inference_complete success=%u finish=%s\n",context.requestID,run?1u:0u,run?[run[@"q36_finish_reason"] UTF8String]:"none"); if(run)[self completeContext:context response:HTTPResponse(200,@"application/json",JSONData(OpenAIResponse(run)))]; else if(!isDisconnected())[self completeContext:context response:JSONErrorResponse(500,error.localizedDescription)]; else{[self releaseBusySlot:context];nw_connection_cancel(context.connection);} return; }
        NSData *header=UTF8Data(@"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"); if(![context sendData:header final:NO]){ [self releaseBusySlot:context]; nw_connection_cancel(context.connection); return; }
        NSDictionary *role=@{@"id":responseID,@"object":@"chat.completion.chunk",@"model":MODEL_ID,@"choices":@[@{@"index":@0,@"delta":@{@"role":@"assistant"},@"finish_reason":[NSNull null]}]}; [context sendData:SSEFrame(role) final:NO];
        NSDictionary *run=RunConversation(_runtime,messages,tools,&generation,^(q36_stream_phase_t phase, NSData *bytes){ NSString *piece=[[NSString alloc]initWithData:bytes encoding:NSUTF8StringEncoding]?:@""; NSString *field=phase==Q36_STREAM_PHASE_REASONING?@"reasoning_content":@"content"; NSDictionary *chunk=@{@"id":responseID,@"object":@"chat.completion.chunk",@"model":MODEL_ID,@"choices":@[@{@"index":@0,@"delta":@{field:piece},@"finish_reason":[NSNull null]}]}; (void)[context sendData:SSEFrame(chunk) final:NO]; },publish,isDisconnected,&error);
        if(self.traceLifecycle)fprintf(stderr,"http_lifecycle request=%llu event=inference_complete success=%u finish=%s\n",context.requestID,run?1u:0u,run?[run[@"q36_finish_reason"] UTF8String]:"none");
        [self releaseBusySlot:context];
        if(run&&!isDisconnected()){
            NSArray *calls=run[@"tool_calls"]; if(calls.count){ NSDictionary *chunk=@{@"id":responseID,@"object":@"chat.completion.chunk",@"model":MODEL_ID,@"choices":@[@{@"index":@0,@"delta":OpenAIToolCalls(calls, YES),@"finish_reason":[NSNull null]}]}; [context sendData:SSEFrame(chunk) final:NO]; }
            NSDictionary *terminal=@{@"id":responseID,@"object":@"chat.completion.chunk",@"model":MODEL_ID,@"choices":@[@{@"index":@0,@"delta":@{},@"finish_reason":run[@"finish_reason"]}],@"usage":OpenAIUsage(run)};
            [context sendData:SSEFrame(terminal) final:NO]; BOOL sent=[context sendData:UTF8Data(@"data: [DONE]\n\n") final:YES]; if(self.traceLifecycle)fprintf(stderr,"http_lifecycle request=%llu event=response_final_sent success=%u\n",context.requestID,sent?1u:0u);
        } else if(!isDisconnected()){ [context sendData:SSEFrame(@{@"error":@{@"message":error.localizedDescription?:@"generation failed"}}) final:NO]; [context sendData:UTF8Data(@"data: [DONE]\n\n") final:YES]; }
        nw_connection_cancel(context.connection);
    }
}
@end

static int RunServe(AppOptions *options) {
    NSError *error=nil; GenerationConfig startupGeneration;
    if(!ParseGeneration(@{},options.generation,&startupGeneration,&error)){fprintf(stderr,"q36-local: %s\n",error.localizedDescription.UTF8String);return 1;}
    QRuntime *runtime=[[QRuntime alloc]initWithRelease:options.releaseDir profile:options.profile advanced:options.advanced context:options.context error:&error]; if(!runtime){fprintf(stderr,"q36-local: %s\n",error.localizedDescription.UTF8String);return 1;} PrintPlan(runtime);
    if(startupGeneration.value.maximum_output_tokens>runtime.plan.effective_context_tokens){fprintf(stderr,"q36-local: maximum output tokens exceed effective context capacity\n");return 1;}
    QServer *server=[QServer new]; server.runtime=runtime; server.generationDefaults=options.generation; NSString *port=[NSString stringWithFormat:@"%u",options.port]; nw_parameters_t parameters=nw_parameters_create_secure_tcp(NW_PARAMETERS_DISABLE_PROTOCOL,NW_PARAMETERS_DEFAULT_CONFIGURATION); nw_endpoint_t endpoint=nw_endpoint_create_host(options.host.UTF8String,port.UTF8String); nw_parameters_set_local_endpoint(parameters,endpoint); server.listener=nw_listener_create(parameters); if(!server.listener){fprintf(stderr,"q36-local: cannot create listener\n");return 1;} nw_listener_set_queue(server.listener,server.ioQueue); nw_listener_set_new_connection_handler(server.listener,^(nw_connection_t c){ [server accept:c]; });
    nw_listener_set_state_changed_handler(server.listener,^(nw_listener_state_t state,nw_error_t listenerError){ if(state==nw_listener_state_ready)fprintf(stderr,"q36-local serving http://%s:%u\n",options.host.UTF8String,options.port); else if(state==nw_listener_state_failed){fprintf(stderr,"listener failed for %s:%u: %s\n",options.host.UTF8String,options.port,nw_error_get_error_domain(listenerError)==nw_error_domain_posix?strerror(nw_error_get_error_code(listenerError)):"network error");exit(1);} });
    nw_listener_start(server.listener);
    signal(SIGINT,SIG_IGN); dispatch_source_t source=dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL,SIGINT,0,server.ioQueue); dispatch_source_set_event_handler(source,^{ uint64_t epoch=runtime.activeEpoch;if(epoch)[runtime cancelEpoch:epoch];nw_listener_cancel(server.listener);dispatch_async(server.workerQueue,^{exit(0);});});dispatch_resume(source); dispatch_main(); return 0;
}

#if Q36_SELF_TEST
static BOOL CancellationBoundarySelfTest(void) {
    dispatch_semaphore_t atBoundary = dispatch_semaphore_create(0), allowEntry = dispatch_semaphore_create(0);
    dispatch_semaphore_t firstCancel = dispatch_semaphore_create(0), releaseFirstCancel = dispatch_semaphore_create(0);
    dispatch_semaphore_t cancellationDelivered = dispatch_semaphore_create(0), operationDone = dispatch_semaphore_create(0), cancelDone = dispatch_semaphore_create(0);
    __block atomic_bool operationActive; atomic_init(&operationActive, false);
    __block atomic_bool firstAttempt; atomic_init(&firstAttempt, true);
    QRuntime *runtime = [[QRuntime alloc] initForCancellationSelfTest:^q36_status_t{
        if (atomic_exchange(&firstAttempt, false)) {
            dispatch_semaphore_signal(firstCancel);
            dispatch_semaphore_wait(releaseFirstCancel, DISPATCH_TIME_FOREVER);
            return Q36_STATUS_INVALID_STATE;
        }
        if (!atomic_load(&operationActive)) return Q36_STATUS_INVALID_STATE;
        dispatch_semaphore_signal(cancellationDelivered); return Q36_STATUS_OK;
    }];
    uint64_t epoch = [runtime beginOperation]; __block q36_status_t operationStatus = Q36_STATUS_INTERNAL;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        operationStatus = [runtime performForEpoch:epoch operation:^q36_status_t{
            dispatch_semaphore_signal(atBoundary); dispatch_semaphore_wait(allowEntry, DISPATCH_TIME_FOREVER);
            atomic_store(&operationActive, true); dispatch_semaphore_wait(cancellationDelivered, DISPATCH_TIME_FOREVER);
            atomic_store(&operationActive, false); return Q36_STATUS_CANCELLED;
        }];
        dispatch_semaphore_signal(operationDone);
    });
    if (dispatch_semaphore_wait(atBoundary, dispatch_time(DISPATCH_TIME_NOW, 2*NSEC_PER_SEC)) != 0) return NO;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ [runtime cancelEpoch:epoch]; dispatch_semaphore_signal(cancelDone); });
    if (dispatch_semaphore_wait(firstCancel, dispatch_time(DISPATCH_TIME_NOW, 2*NSEC_PER_SEC)) != 0) return NO;
    dispatch_semaphore_signal(releaseFirstCancel); dispatch_semaphore_signal(allowEntry);
    if (dispatch_semaphore_wait(operationDone, dispatch_time(DISPATCH_TIME_NOW, 2*NSEC_PER_SEC)) != 0 ||
        dispatch_semaphore_wait(cancelDone, dispatch_time(DISPATCH_TIME_NOW, 2*NSEC_PER_SEC)) != 0 || operationStatus != Q36_STATUS_CANCELLED) return NO;
    uint64_t prestartEpoch = [runtime beginOperation]; [runtime cancelEpoch:prestartEpoch]; __block BOOL entered = NO;
    q36_status_t prestartStatus = [runtime performForEpoch:prestartEpoch operation:^{ entered = YES; return Q36_STATUS_OK; }];
    return prestartStatus == Q36_STATUS_CANCELLED && !entered;
}

static int SelfTest(void) {
    @autoreleasepool {
        q36_resource_plan_t insufficient = {.budget_bytes=UINT64_C(10000000000), .committed_budget_bytes=UINT64_C(9999869430), .host_available_bytes_at_admission=UINT64_C(8000000000), .requested_context_tokens=32768, .effective_context_tokens=32768};
        NSString *headroom = HostHeadroomWarning(&insufficient, @"shared-machine", nil);
        NSString *expected = @"warning: host headroom below committed budget: selection=profile(shared-machine) requested_context=32768 effective_context=32768 committed_bytes=9999869430 host_available_bytes=8000000000; continuing with the exact requested budget and context; macOS memory compression or swap may occur";
        if (!headroom || ![headroom isEqual:expected]) return 11;
        q36_resource_plan_t unavailable = insufficient; unavailable.host_available_bytes_at_admission = 0;
        if (HostHeadroomWarning(&unavailable, @"shared-machine", nil)) return 12;
        q36_resource_plan_t exact = insufficient; exact.host_available_bytes_at_admission = exact.committed_budget_bytes;
        if (HostHeadroomWarning(&exact, @"shared-machine", nil)) return 13;
        NSString *explicit = HostHeadroomWarning(&insufficient, @"shared-machine", @"10000000000");
        if (![explicit containsString:@"selection=explicit-budget(10000000000 bytes)"]) return 14;
        uint64_t value=0; if(StrictUnsigned(@YES,UINT32_MAX,&value)||!StrictUnsigned(@248320,UINT32_MAX,&value)||value!=248320)return 1;
        NSError *error=nil; GenerationConfig config; if(!ParseGeneration(@{},@{@"max_tokens":@1,@"top_k":@248320,@"stop":@"x"},&config,&error))return 2;
        if(ParseGeneration(@{},@{@"top_k":@248321},&config,&error))return 3;
        if(!ParseGeneration(@{},@{@"temperature":@0,@"top_k":@0},&config,&error))return 8;
        error=nil; if(!ParseGeneration(@{},@{},&config,&error) || config.value.maximum_output_tokens!=4096 || config.value.reasoning_budget_tokens!=2048)return 16;
        error=nil; if(!ParseGeneration(@{@"max_tokens":@512,@"reasoning_budget":@100},@{@"max_tokens":@256},&config,&error) || config.value.maximum_output_tokens!=256 || config.value.reasoning_budget_tokens!=100)return 17;
        error=nil; if(!ParseGeneration(@{@"reasoning_budget":@100},@{@"reasoning_effort":@"none"},&config,&error) || config.value.thinking_mode!=Q36_THINKING_DISABLED || config.value.reasoning_budget_tokens!=0)return 18;
        error=nil; if(!ParseGeneration(@{@"reasoning_effort":@"none"},@{@"thinking":@"enabled"},&config,&error) || config.value.thinking_mode!=Q36_THINKING_ENABLED)return 23;
        error=nil; if(ParseGeneration(@{},@{@"thinking":@"disabled",@"reasoning_budget":@1},&config,&error))return 19;
        error=nil; if(!ParseGeneration(@{},@{@"max_tokens":@64,@"reasoning_budget":@16,@"reasoning_budget_message":@"Now answer."},&config,&error) || config.retainedTransitionMessage.length!=11)return 20;
        error=nil; if(ParseGeneration(@{},@{@"reasoning_budget":@(-1),@"reasoning_budget_message":@"Now answer."},&config,&error))return 21;
        error=nil; if(ParseGeneration(@{},@{@"reasoning_budget":@1.5},&config,&error) || ParseGeneration(@{},@{@"reasoning_budget":@YES},&config,&error))return 22;
        QCollector *collector=[QCollector new]; collector.reasoningData=[NSMutableData data]; collector.finalData=[NSMutableData data];
        q36_stream_event_t reasoningEvent={.token=1,.utf8=QBytes(UTF8Data(@"why")),.phase=Q36_STREAM_PHASE_REASONING};
        q36_stream_event_t controlEvent={.token=2,.utf8=QBytes(UTF8Data(@"hidden")),.phase=Q36_STREAM_PHASE_CONTROL};
        q36_stream_event_t finalEvent={.token=3,.utf8=QBytes(UTF8Data(@"answer")),.phase=Q36_STREAM_PHASE_FINAL};
        StreamCallback(&reasoningEvent,(__bridge void *)collector); StreamCallback(&controlEvent,(__bridge void *)collector); StreamCallback(&finalEvent,(__bridge void *)collector);
        if(collector.tokenCount!=3||collector.reasoningTokens!=1||collector.finalTokens!=1||collector.controlTokens!=1||
            ![collector.reasoningData isEqual:UTF8Data(@"why")]||![collector.finalData isEqual:UTF8Data(@"answer")])return 24;
        NSData *request=UTF8Data(@"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"); if(!ParseHTTPRequest(request,&error))return 4;
        error=nil; NSArray *messages=ParseMessages(@[
            @{@"role":@"assistant",@"content":[NSNull null],@"tool_calls":@[@{@"id":@"call_test",@"type":@"function",@"function":@{@"name":@"lookup",@"arguments":@"{}"}}]},
            @{@"role":@"tool",@"tool_call_id":@"call_test",@"content":@"ok"}],&error);
        if(!messages||![StringFromQBytes(QBytes(((QMessage *)messages[1]).toolName)) isEqual:@"lookup"])return 5;
        error=nil;if(ParseMessages(@[@{@"role":@"user",@"content":@"x",@"unexpected":@1}],&error))return 6;
        NSMutableData *pixels=[NSMutableData dataWithLength:8]; uint8_t *p=pixels.mutableBytes; p[0]=255;p[3]=255;p[7]=255;
        CGColorSpaceRef color=CGColorSpaceCreateWithName(kCGColorSpaceSRGB); CGDataProviderRef provider=CGDataProviderCreateWithCFData((__bridge CFDataRef)pixels);
        CGImageRef source=CGImageCreate(2,1,8,32,8,color,(CGBitmapInfo)((uint32_t)kCGImageAlphaPremultipliedLast|(uint32_t)kCGBitmapByteOrder32Big),provider,NULL,false,kCGRenderingIntentDefault);
        NSMutableData *png=[NSMutableData data]; CGImageDestinationRef destination=CGImageDestinationCreateWithData((__bridge CFMutableDataRef)png,CFSTR("public.png"),1,NULL);
        CGImageDestinationAddImage(destination,source,NULL); BOOL finalized=CGImageDestinationFinalize(destination); CFRelease(destination);CGImageRelease(source);CGDataProviderRelease(provider);CGColorSpaceRelease(color);
        error=nil;QImage *decoded=finalized?DecodeImageData(png,@"image/png",&error):nil;if(!decoded||decoded.width!=2||decoded.height!=1||decoded.rgb.length!=6)return 7;
        if(!CancellationBoundarySelfTest())return 9;
        if(![MetricRate(@0,@1) isEqual:@"0.000"] || ![MetricRate(@1,@0) isEqual:@"n/a"] ||
            ![MetricRate(NSNull.null,@1) isEqual:@"n/a"])return 10;
        if(!IsIPv4Address(@"127.0.0.1") || !IsIPv4Address(@"0.0.0.0") || !IsIPv4Address(@"192.168.1.7") ||
            IsIPv4Address(@"localhost") || IsIPv4Address(@"256.1.1.1") || IsIPv4Address(@"::1"))return 15;
        fprintf(stdout,"host_headroom_admission=self_test insufficient_warned_and_continued=1 unavailable_silent=1 equal_silent=1 explicit_reported=1\n");
        fprintf(stdout,"cancellation_boundary=self_test prestart_skipped=1 invalid_state_retried=1\n");
        fprintf(stdout,"ipv4_host_validation=self_test loopback=1 wildcard=1 local_literal=1 invalid_rejected=1\n");
        fprintf(stdout,"reasoning_controls=self_test defaults=1 precedence=1 conflicts=1 transition=1 strict_types=1 phases=1 control_hidden=1\n");
        puts("self_test=ok"); return 0;
    }
}
#endif

int main(int argc,const char *argv[]){ @autoreleasepool {
#if Q36_SELF_TEST
    if(argc==2&&strcmp(argv[1],"--self-test")==0)return SelfTest();
#endif
    if(argc<2){PrintHelp();return 2;} NSString *command=@(argv[1]); if(![command isEqual:@"chat"]&&![command isEqual:@"serve"]){PrintHelp();return 2;} NSError *error=nil;AppOptions *options=[AppOptions new];if(!ParseOptions(argc,argv,options,&error)){fprintf(stderr,"q36-local: %s\n",error.localizedDescription.UTF8String);return 2;}
    if([command isEqual:@"serve"]&&(options.system||options.toolsPath)){fprintf(stderr,"q36-local: --system and --tools are chat-only\n");return 2;}
    return [command isEqual:@"chat"]?RunChat(options):RunServe(options); } }

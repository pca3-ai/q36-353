#include "q36.h"
#include "q36_internal.h"
#include "q36_sha256.h"
#include "q36_vision_internal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

#ifdef Q36_PRODUCTION
static int q36_discard_output(FILE *stream, const char *format, ...) {
    (void)stream; (void)format; return 0;
}
#define fprintf q36_discard_output
#endif

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/fcntl.h>
#include <mach/mach.h>
#include <pthread.h>
#include <unistd.h>

enum {
    Q36_EMBED = 2048,
    Q36_GDN_WIDTH = 4096,
    Q36_QKV_WIDTH = 8192,
    Q36_EXPERT_WIDTH = 512,
    Q36_EXPERTS = 256,
    Q36_EXPERTS_USED = 8,
    Q36_LAYERS = 40,
    Q36_KV_CACHE_BYTES_PER_TOKEN = 288,
    Q36_VOCAB = 248320
};

enum {
    Q36_TOKENIZER_WINDOW_BYTES = 65536U,
    Q36_TOKENIZER_LOOKAHEAD_BYTES = 128U,
    Q36_TOKENIZER_NODE_CAPACITY = Q36_TOKENIZER_WINDOW_BYTES + Q36_TOKENIZER_LOOKAHEAD_BYTES,
    Q36_TOKENIZER_ENCODED_TOKEN_BYTES = 512U
};

static const uint64_t Q36_OPAQUE_RUNTIME_RESERVE_BYTES = UINT64_C(536870912);
static const uint64_t Q36_LANGUAGE_NONROUTED_TENSOR_BYTES = UINT64_C(2289183232);
static const uint64_t Q36_LANGUAGE_GGUF_HOST_BYTES = UINT64_C(10586462);
static const uint64_t Q36_PROJECTOR_RESIDENT_BYTES = UINT64_C(614174528);
static const uint64_t Q36_VISION_WORKSPACE_BYTES = UINT64_C(111804416);
static const uint64_t Q36_VISION_HOST_BYTES = UINT64_C(71232);
static const uint32_t Q36_CONTEXT_ALIGNMENT_TOKENS = 256U;
static const uint32_t Q36_MIN_EXPERT_SLOTS = 256U;

enum q36_prefill_buffer {
    B_TOKEN, B_HIDDEN, B_NORM, B_ATTN, B_QKV, B_AUX, B_Z, B_VALUE, B_KEY, B_BETA, B_ALPHA,
    B_ROUTER, B_SELECTED, B_WEIGHTS, B_ROUTE_IDS, B_INVERSE, B_GATE, B_UP,
    B_ACTIVATION, B_DOWN, B_MOE, B_SCALAR, B_LOGITS, B_POSITION, B_COUNT
};

static const uint8_t q36_artifact_sha256[32] = {
    0x67U,0x1eU,0x47U,0xe0U,0xecU,0x53U,0xc6U,0x65U,0xd0U,0x48U,0xb9U,0x8cU,0x3eU,0xcbU,0xfdU,0x52U,
    0x36U,0xb5U,0xcaU,0x9cU,0x3eU,0x02U,0xedU,0x19U,0xfcU,0x8fU,0x81U,0xf7U,0xb8U,0x51U,0x40U,0xc7U
};

typedef struct q36_matvec_params {
    uint32_t input_count;
    uint32_t output_count;
    uint32_t row_bytes;
} q36_matvec_params;

typedef struct q36_expert_params {
    uint32_t input_count;
    uint32_t output_count;
    uint32_t row_bytes;
    uint32_t expert_bytes;
    uint32_t choice;
} q36_expert_params;

typedef struct q36_matmul_params {
    uint32_t input_count;
    uint32_t output_count;
    uint32_t token_count;
    uint32_t row_bytes;
} q36_matmul_params;

typedef struct q36_expert_matmul_params {
    uint32_t input_count, output_count, token_count, row_bytes, expert_bytes, route_input;
} q36_expert_matmul_params;

typedef struct q36_layer_view {
    const q36_tensor_info * attn_norm,*post_norm,*router,*expert_gate,*expert_up,*expert_down;
    const q36_tensor_info * shared_gate,*shared_up,*shared_down,*shared_input_gate;
    const q36_tensor_info * q,*k,*v,*q_norm,*k_norm,*attn_output;
    const q36_tensor_info * qkv,*attn_gate,*beta,*alpha,*conv,*dt,*a,*ssm_norm,*ssm_output;
} q36_layer_view;

enum { Q36_LOADER_THREADS=8,Q36_MAX_CACHE_SLOTS=Q36_LAYERS*Q36_EXPERTS };
typedef struct q36_load_job {
    uint32_t layer,expert,slot,generation,state,worker;
    q36_status prefix_status,down_status;
    bool prefix_ready,down_ready,prefix_taken,down_taken;
    bool prefix_gpu_done,down_gpu_done,prefix_gpu_ok,down_gpu_ok,published;
} q36_load_job;

typedef struct q36_gpu_cache_location { uint32_t slot,generation; } q36_gpu_cache_location;

typedef struct q36_loader_context { q36_model * model; uint32_t worker; } q36_loader_context;

typedef struct q36_bpe_node {
    uint32_t token, span, previous, next, rank, heap_position;
} q36_bpe_node;

typedef struct q36_codepoint_range {
    uint32_t first, end;
} q36_codepoint_range;

#include "q36_unicode_ranges.inc"

typedef struct q36_tokenizer {
    q36_gguf_index index;
    uint32_t *vocab_slots, *merge_slots;
    uint32_t slot_count;
    uint32_t byte_tokens[256];
    q36_bpe_node *nodes;
    uint32_t *heap;
    uint32_t heap_size;
} q36_tokenizer;

_Static_assert((uint64_t)Q36_TOKENIZER_NODE_CAPACITY *
    (sizeof(q36_bpe_node) + sizeof(uint32_t)) == Q36_MODEL_TOKENIZER_WORKSPACE_BYTES,
    "tokenizer workspace ledger constant must match its storage");

struct q36_model {
    q36_gguf_index index;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipelines[64];
    id<MTLBuffer> * resident;
    id<MTLBuffer> conv_state[Q36_LAYERS];
    id<MTLBuffer> gdn_state[Q36_LAYERS];
    id<MTLBuffer> key_cache[Q36_LAYERS];
    id<MTLBuffer> value_cache[Q36_LAYERS];
    id<MTLBuffer> scratch[22];
    id<MTLBuffer> prefill[B_COUNT];
    id<MTLBuffer> current_logits;
    uint32_t position;
    uint32_t rope_position;
    uint32_t requested_context_capacity;
    uint32_t context_capacity;
    uint64_t budget_bytes;
    uint64_t ledger_bytes;
    uint64_t ledger_limit;
    uint64_t baseline_footprint;
    const q36_tensor_info * embedding,*output_norm,*output;
    q36_layer_view layers[Q36_LAYERS];
    id<MTLHeap> expert_cache_heap;
    id<MTLBuffer> * expert_prefix_cache,* expert_down_cache;
    id<MTLBuffer> expert_cache_arguments;
    id<MTLArgumentEncoder> expert_cache_encoder;
    id<MTLBuffer> gpu_expert_locations,gpu_expert_generations;
    id<MTLBuffer> stream_route_slots,stream_route_generations,stream_route_misses;
    uint32_t * expert_tags;
    uint64_t * expert_ages;
    int32_t * expert_locations;
    uint32_t expert_capacity;
    uint32_t expert_used;
    uint64_t expert_clock;
    uint32_t * expert_pins,*expert_generations;
    uint32_t expert_layer_counts[Q36_LAYERS];
    pthread_t loader_threads[Q36_LOADER_THREADS];
    q36_loader_context loader_contexts[Q36_LOADER_THREADS];
    pthread_mutex_t loader_mutex;
    pthread_cond_t loader_work,loader_done;
    q36_load_job loader_jobs[Q36_EXPERTS];
    uint32_t loader_job_count,loader_remaining,loader_started,pending_publications;
    bool loader_stop,loader_cancel,loader_mutex_initialized,loader_work_initialized,loader_done_initialized;
    id<MTLBuffer> stream_shared[5];
    uint32_t * vocab_slots,*merge_slots;
    uint32_t tokenizer_slot_count;
    bool tokenizer_borrowed;
    atomic_bool cancelled;
    atomic_bool inference_active;
    atomic_bool stream_command_failed;
    uint64_t initial_swapins,initial_swapouts,initial_pageouts,initial_throttled;
    q36_execution_regime_t execution_regime;
    q36_resource_plan_t resource_plan;
};

enum { Q36_EXPERT_MATRIX_BYTES=589824U,Q36_EXPERT_TRIPLET_BYTES=1769472U };

static q36_status read_at(int descriptor,uint64_t offset,void * destination,size_t bytes);
static q36_status finish_command(id<MTLCommandBuffer> command,id<MTLComputeCommandEncoder> encoder);

static void bind_frozen_views(q36_model * model) {
    model->output=&model->index.tensors[0];model->output_norm=&model->index.tensors[1];model->embedding=&model->index.tensors[2];
    for(uint32_t layer=0U;layer<Q36_LAYERS;++layer){q36_layer_view * v=&model->layers[layer];
        const uint32_t within=layer%4U,base=3U+(layer/4U)*73U+(within<3U?within*19U:57U);
        const bool full=within==3U;
        v->attn_norm=&model->index.tensors[base+(full?2U:1U)];v->post_norm=&model->index.tensors[base+(full?15U:11U)];
        v->expert_down=&model->index.tensors[base+(full?7U:3U)];v->shared_down=&model->index.tensors[base+(full?8U:4U)];
        v->expert_gate=&model->index.tensors[base+(full?9U:5U)];v->router=&model->index.tensors[base+(full?10U:6U)];
        v->shared_input_gate=&model->index.tensors[base+(full?11U:7U)];v->shared_gate=&model->index.tensors[base+(full?12U:8U)];
        v->expert_up=&model->index.tensors[base+(full?13U:9U)];v->shared_up=&model->index.tensors[base+(full?14U:10U)];
        if(full){v->k=&model->index.tensors[base];v->k_norm=&model->index.tensors[base+1U];v->attn_output=&model->index.tensors[base+3U];
            v->q=&model->index.tensors[base+4U];v->q_norm=&model->index.tensors[base+5U];v->v=&model->index.tensors[base+6U];}
        else{v->attn_gate=&model->index.tensors[base];v->qkv=&model->index.tensors[base+2U];v->a=&model->index.tensors[base+12U];
            v->alpha=&model->index.tensors[base+13U];v->beta=&model->index.tensors[base+14U];v->conv=&model->index.tensors[base+15U];
            v->dt=&model->index.tensors[base+16U];v->ssm_norm=&model->index.tensors[base+17U];v->ssm_output=&model->index.tensors[base+18U];}
    }
}

static uint64_t text_hash(const char * text){uint64_t hash=UINT64_C(1469598103934665603);
    for(const unsigned char * p=(const unsigned char *)text;*p!='\0';++p){hash^=*p;hash*=UINT64_C(1099511628211);}return hash;}

static q36_status build_tokenizer_tables(const q36_gguf_index *index,
                                         uint32_t **vocab_slots,
                                         uint32_t **merge_slots,
                                         uint32_t *slot_count){
    if(index->tokenizer_token_count!=Q36_VOCAB||index->tokenizer_merge_count==0U)return Q36_ERR_FORMAT;
    uint32_t count=1U;while((uint64_t)count<index->tokenizer_token_count*2U)count*=2U;
    *vocab_slots=calloc(count,sizeof(**vocab_slots));*merge_slots=calloc(count,sizeof(**merge_slots));
    if(*vocab_slots==NULL||*merge_slots==NULL)return Q36_ERR_MEMORY;*slot_count=count;
    for(uint32_t i=0U;i<Q36_VOCAB;++i){uint32_t slot=(uint32_t)(text_hash(index->tokenizer_tokens[i])&(count-1U));
        while((*vocab_slots)[slot]!=0U)slot=(slot+1U)&(count-1U);(*vocab_slots)[slot]=i+1U;}
    for(uint32_t i=0U;(uint64_t)i<index->tokenizer_merge_count;++i){uint32_t slot=(uint32_t)(text_hash(index->tokenizer_merges[i])&(count-1U));
        while((*merge_slots)[slot]!=0U)slot=(slot+1U)&(count-1U);(*merge_slots)[slot]=i+1U;}
    return Q36_OK;
}

static q36_status build_tokenizer_index(q36_model *model){
    return build_tokenizer_tables(&model->index, &model->vocab_slots, &model->merge_slots,
                                  &model->tokenizer_slot_count);
}

static char * text_duplicate(const char * text){const size_t bytes=strlen(text)+1U;char * copy=malloc(bytes);
    if(copy!=NULL)memcpy(copy,text,bytes);return copy;}

static uint32_t table_lookup(char * const * strings,const uint32_t * slots,uint32_t count,const char * key){
    uint32_t slot=(uint32_t)(text_hash(key)&(count-1U));for(uint32_t probe=0U;probe<count;++probe){const uint32_t item=slots[slot];
        if(item==0U)return UINT32_MAX;if(strcmp(strings[item-1U],key)==0)return item-1U;slot=(slot+1U)&(count-1U);}return UINT32_MAX;
}

static uint32_t byte_codepoint(uint32_t byte){
    if((byte>=33U&&byte<=126U)||(byte>=161U&&byte<=172U)||(byte>=174U))return byte;
    uint32_t extra=0U;for(uint32_t value=0U;value<byte;++value)
        if(!((value>=33U&&value<=126U)||(value>=161U&&value<=172U)||(value>=174U)))++extra;
    return 256U+extra;
}

static uint32_t utf8_write(uint32_t cp,char out[5]){if(cp<128U){out[0]=(char)cp;out[1]='\0';return 1U;}
    if(cp<2048U){out[0]=(char)(0xc0U|(cp>>6));out[1]=(char)(0x80U|(cp&63U));out[2]='\0';return 2U;}
    out[0]=(char)(0xe0U|(cp>>12));out[1]=(char)(0x80U|((cp>>6)&63U));out[2]=(char)(0x80U|(cp&63U));out[3]='\0';return 3U;}

static uint32_t utf8_read(const char * text,uint32_t * cp){const unsigned char * p=(const unsigned char *)text;
    if(p[0]<128U){*cp=p[0];return 1U;}if((p[0]&0xe0U)==0xc0U&&(p[1]&0xc0U)==0x80U){*cp=((uint32_t)(p[0]&31U)<<6)|(p[1]&63U);return 2U;}
    if((p[0]&0xf0U)==0xe0U&&(p[1]&0xc0U)==0x80U&&(p[2]&0xc0U)==0x80U){*cp=((uint32_t)(p[0]&15U)<<12)|((uint32_t)(p[1]&63U)<<6)|(p[2]&63U);return 3U;}
    *cp=UINT32_MAX;return 1U;}

static uint64_t physical_footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&info,&count)==KERN_SUCCESS ? info.phys_footprint : UINT64_MAX;
}

static uint64_t peak_physical_footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count=TASK_VM_INFO_COUNT;
    if(task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&info,&count)!=KERN_SUCCESS)return UINT64_MAX;
    return info.ledger_phys_footprint_peak<0?UINT64_MAX:(uint64_t)info.ledger_phys_footprint_peak;
}

static bool vm_snapshot(vm_statistics64_data_t * statistics,uint32_t * page_size) {
    mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
    mach_port_t host=mach_host_self();vm_size_t size=0U;
    const kern_return_t size_status=host_page_size(host,&size);
    const kern_return_t status=host_statistics64(host,HOST_VM_INFO64,(host_info64_t)statistics,&count);
    mach_port_deallocate(mach_task_self(),host);
    if(size_status!=KERN_SUCCESS||status!=KERN_SUCCESS||size>UINT32_MAX)return false;
    *page_size=(uint32_t)size;return true;
}

static uint64_t host_available_memory(void) {
    vm_statistics64_data_t statistics = {0};
    uint32_t page_size = 0U;
    if (!vm_snapshot(&statistics, &page_size)) return 0U;
    uint64_t pages = (uint64_t)statistics.free_count + statistics.inactive_count +
        statistics.speculative_count + statistics.purgeable_count;
    return pages > UINT64_MAX / page_size ? UINT64_MAX : pages * page_size;
}

static bool begin_inference(q36_model * model) {
    bool expected=false;
    return atomic_compare_exchange_strong(&model->inference_active,&expected,true);
}

static void end_inference(q36_model * model) {atomic_store(&model->inference_active,false);}

static id<MTLBuffer> checked_buffer(q36_model * model, uint64_t bytes) {
    if(bytes==0U||bytes>NSUIntegerMax||model->ledger_bytes>model->ledger_limit||bytes>model->ledger_limit-model->ledger_bytes)return nil;
    id<MTLBuffer> result=[model->device newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
    if(result!=nil){const uint64_t returned=(uint64_t)[result length];
        if(returned>model->ledger_limit-model->ledger_bytes){[result release];return nil;}model->ledger_bytes+=returned;}
    return result;
}

static id<MTLHeap> checked_heap(q36_model * model,uint64_t bytes){
    if(bytes==0U||bytes>NSUIntegerMax||model->ledger_bytes>model->ledger_limit||bytes>model->ledger_limit-model->ledger_bytes)return nil;
    MTLHeapDescriptor * descriptor=[[MTLHeapDescriptor alloc] init];descriptor.size=(NSUInteger)bytes;
    descriptor.storageMode=MTLStorageModeShared;descriptor.hazardTrackingMode=MTLHazardTrackingModeTracked;
    id<MTLHeap> result=[model->device newHeapWithDescriptor:descriptor];[descriptor release];
    if(result!=nil){const uint64_t returned=(uint64_t)[result size];
        if(returned>model->ledger_limit-model->ledger_bytes){[result release];return nil;}model->ledger_bytes+=returned;}return result;
}

static bool ledger_add(q36_model *model, uint64_t bytes) {
    if (model->ledger_bytes > model->ledger_limit ||
        bytes > model->ledger_limit - model->ledger_bytes) return false;
    model->ledger_bytes += bytes;
    return true;
}

static uint64_t aligned_size(NSUInteger size,NSUInteger alignment){
    if(alignment==0U)return UINT64_MAX;const uint64_t value=(uint64_t)size,mask=(uint64_t)alignment-1U;
    if((alignment&(alignment-1U))!=0U||value>UINT64_MAX-mask)return UINT64_MAX;return (value+mask)&~mask;
}

static bool add_checked(uint64_t *total, uint64_t value) {
    if (*total > UINT64_MAX - value) return false;
    *total += value;
    return true;
}

static bool multiply_checked(uint64_t left, uint64_t right, uint64_t *result) {
    if (left != 0U && right > UINT64_MAX / left) return false;
    *result = left * right;
    return true;
}

static uint64_t text_workspace_bytes(bool constrained) {
    const uint64_t scratch = UINT64_C(1244484);
    const uint64_t prefill = UINT64_C(122279936);
    const uint64_t stream = constrained ? UINT64_C(7342080) : 0U;
    return scratch + prefill + stream;
}

static uint64_t language_fixed_bytes(void) {
    return Q36_LANGUAGE_NONROUTED_TENSOR_BYTES + Q36_LANGUAGE_GGUF_HOST_BYTES +
        2U * UINT64_C(524288) * sizeof(uint32_t) + sizeof(q36_model) + sizeof(q36_model_t) +
        sizeof(q36_tokenizer) +
        Q36_MODEL_TOKENIZER_WORKSPACE_BYTES +
        UINT64_C(733) * sizeof(id<MTLBuffer>);
}

static uint64_t sequence_state_bytes(void) {
    const uint64_t per_gdn_layer = 3U * UINT64_C(8192) * sizeof(float) +
        UINT64_C(32) * 128U * 128U * sizeof(float);
    return 30U * per_gdn_layer + sizeof(q36_sequence_t) +
        Q36_SEQUENCE_OPERATION_WORKSPACE_BYTES;
}

static uint64_t constrained_expert_fixed_metadata_bytes(void) {
    const uint64_t host_locations = UINT64_C(40) * 256U * sizeof(int32_t);
    const uint64_t gpu_locations = UINT64_C(40) * 256U * sizeof(q36_gpu_cache_location);
    const uint64_t route_buffers = 2U * 8U * sizeof(uint32_t) + 17U * sizeof(uint32_t);
    const uint64_t argument_buffer = UINT64_C(163840);
    return host_locations + gpu_locations + route_buffers + argument_buffer;
}

static uint64_t constrained_expert_per_slot_metadata_bytes(void) {
    return 4U * sizeof(uint32_t) + sizeof(uint64_t) + 2U * sizeof(id<MTLBuffer>);
}

static void diagnostic_clear(q36_diagnostic_t *diagnostic) {
    if (diagnostic != NULL) memset(diagnostic, 0, sizeof(*diagnostic));
}

static q36_status_t diagnostic_failure(q36_diagnostic_t *diagnostic,
                                       q36_status_t status,
                                       uint64_t required_bytes,
                                       uint64_t available_bytes,
                                       uint32_t requested_tokens,
                                       uint32_t effective_tokens,
                                       const char *message) {
    if (diagnostic != NULL) {
        memset(diagnostic, 0, sizeof(*diagnostic));
        diagnostic->status = status;
        diagnostic->stage = Q36_STAGE_RESOURCE_PLAN;
        diagnostic->required_bytes = required_bytes;
        diagnostic->available_bytes = available_bytes;
        diagnostic->requested_tokens = requested_tokens;
        diagnostic->effective_tokens = effective_tokens;
        (void)snprintf(diagnostic->message, sizeof(diagnostic->message), "%s", message);
    }
    return status;
}

const char *q36_status_name(q36_status_t status) {
    switch (status) {
        case Q36_STATUS_OK: return "ok";
        case Q36_STATUS_INVALID_ARGUMENT: return "invalid argument";
        case Q36_STATUS_INVALID_UTF8: return "invalid UTF-8";
        case Q36_STATUS_INVALID_STATE: return "invalid state";
        case Q36_STATUS_BUSY: return "busy";
        case Q36_STATUS_IO: return "I/O failure";
        case Q36_STATUS_ARTIFACT_MISMATCH: return "artifact mismatch";
        case Q36_STATUS_UNSUPPORTED_DEVICE: return "unsupported device";
        case Q36_STATUS_RESOURCE_LIMIT: return "resource limit";
        case Q36_STATUS_BUFFER_TOO_SMALL: return "buffer too small";
        case Q36_STATUS_OUT_OF_MEMORY: return "out of memory";
        case Q36_STATUS_CONTEXT_LIMIT: return "context limit";
        case Q36_STATUS_UNSUPPORTED_INPUT: return "unsupported input";
        case Q36_STATUS_CANCELLED: return "cancelled";
        case Q36_STATUS_INTERNAL: return "internal failure";
    }
    return "unknown";
}

q36_status_t q36_support_query(q36_support_report_t *report,
                               q36_diagnostic_t *diagnostic) {
    if (report == NULL)
        return diagnostic_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, 0U, 0U,
                                  0U, 0U, "support report is required");
    diagnostic_clear(diagnostic);
    memset(report, 0, sizeof(*report));
    report->required_capabilities = Q36_CAPABILITY_METAL_4 | Q36_CAPABILITY_METAL_TENSOR |
        Q36_CAPABILITY_ARGUMENT_BUFFERS | Q36_CAPABILITY_SHARED_STORAGE;
    NSOperatingSystemVersion version = [[NSProcessInfo processInfo] operatingSystemVersion];
    report->macos_major = version.majorVersion > UINT32_MAX ? UINT32_MAX : (uint32_t)version.majorVersion;
    report->macos_minor = version.minorVersion > UINT32_MAX ? UINT32_MAX : (uint32_t)version.minorVersion;
    report->macos_patch = version.patchVersion > UINT32_MAX ? UINT32_MAX : (uint32_t)version.patchVersion;
    report->physical_memory_bytes = (uint64_t)[[NSProcessInfo processInfo] physicalMemory];
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) return Q36_STATUS_OK;
    report->maximum_buffer_bytes = (uint64_t)[device maxBufferLength];
    report->maximum_threadgroup_memory_bytes = (uint64_t)[device maxThreadgroupMemoryLength];
    const char *name = [[device name] UTF8String];
    if (name != NULL) (void)snprintf(report->device_name, sizeof(report->device_name), "%s", name);
    report->available_capabilities |= Q36_CAPABILITY_SHARED_STORAGE;
    if ([device argumentBuffersSupport] == MTLArgumentBuffersTier2)
        report->available_capabilities |= Q36_CAPABILITY_ARGUMENT_BUFFERS;
    if (@available(macOS 26.0, *)) {
        if ([device supportsFamily:MTLGPUFamilyMetal4])
            report->available_capabilities |= Q36_CAPABILITY_METAL_4 | Q36_CAPABILITY_METAL_TENSOR;
    }
    report->supported = report->macos_major >= 26U &&
        (report->available_capabilities & report->required_capabilities) == report->required_capabilities;
    [device release];
    return Q36_STATUS_OK;
}

static q36_status_t resource_plan_build(id<MTLDevice> device,
                                        uint64_t budget_bytes,
                                        uint32_t requested_context,
                                        q36_vision_mode_t vision_mode,
                                        q36_resource_plan_t *plan,
                                        q36_diagnostic_t *diagnostic) {
    if (device == nil || plan == NULL || budget_bytes == 0U ||
        (vision_mode != Q36_VISION_DISABLED && vision_mode != Q36_VISION_ENABLED)) {
        return diagnostic_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, 0U, budget_bytes,
                                  requested_context, 0U, "invalid resource-plan request");
    }
    uint32_t effective_context = requested_context;
    if (effective_context == 0U) effective_context = Q36_CONTEXT_DEFAULT_TOKENS;
    if (effective_context < Q36_CONTEXT_MIN_TOKENS || effective_context > Q36_CONTEXT_MAX_TOKENS) {
        return diagnostic_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, 0U, budget_bytes,
                                  requested_context, 0U, "context capacity is outside V1 bounds");
    }
    const uint32_t remainder = effective_context % Q36_CONTEXT_ALIGNMENT_TOKENS;
    if (remainder != 0U) {
        const uint32_t increment = Q36_CONTEXT_ALIGNMENT_TOKENS - remainder;
        if (effective_context > Q36_CONTEXT_MAX_TOKENS - increment) {
            return diagnostic_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, 0U, budget_bytes,
                                      requested_context, 0U, "aligned context exceeds V1 maximum");
        }
        effective_context += increment;
    }

    uint64_t q4_kv = 0U;
    uint64_t attention = 0U;
    if (!multiply_checked(effective_context, UINT64_C(5760), &q4_kv) ||
        !multiply_checked(effective_context, UINT64_C(64), &attention) ||
        (uint64_t)effective_context * Q36_KV_CACHE_BYTES_PER_TOKEN > [device maxBufferLength] ||
        attention > [device maxBufferLength]) {
        return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, 0U, budget_bytes,
                                  requested_context, effective_context,
                                  "context buffers exceed device limits");
    }

    const MTLResourceOptions options = MTLResourceStorageModeShared;
    const MTLSizeAndAlign prefix = [device heapBufferSizeAndAlignWithLength:
        2U * Q36_EXPERT_MATRIX_BYTES options:options];
    const MTLSizeAndAlign down = [device heapBufferSizeAndAlignWithLength:
        Q36_EXPERT_MATRIX_BYTES options:options];
    const uint64_t prefix_bytes = aligned_size(prefix.size, prefix.align);
    const uint64_t down_bytes = aligned_size(down.size, down.align);
    uint64_t slot_bytes = prefix_bytes;
    if (prefix_bytes == UINT64_MAX || down_bytes == UINT64_MAX ||
        !add_checked(&slot_bytes, down_bytes)) {
        return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, 0U, budget_bytes,
                                  requested_context, effective_context,
                                  "expert heap layout is unsupported");
    }

    q36_resource_plan_t candidate = {0};
    candidate.budget_bytes = budget_bytes;
    candidate.opaque_runtime_reserve_bytes = Q36_OPAQUE_RUNTIME_RESERVE_BYTES;
    candidate.language_fixed_bytes = language_fixed_bytes();
    candidate.sequence_state_bytes = sequence_state_bytes();
    if (vision_mode == Q36_VISION_ENABLED &&
        !add_checked(&candidate.sequence_state_bytes, Q36_VISION_HOST_BYTES)) {
        return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                  budget_bytes, requested_context, effective_context,
                                  "vision host-accounting arithmetic overflow");
    }
    candidate.q4_kv_bytes = q4_kv;
    candidate.attention_scratch_bytes = attention;
    candidate.projector_resident_bytes = vision_mode == Q36_VISION_ENABLED ?
        Q36_PROJECTOR_RESIDENT_BYTES : 0U;
    candidate.vision_workspace_bytes = vision_mode == Q36_VISION_ENABLED ?
        Q36_VISION_WORKSPACE_BYTES : 0U;
    candidate.expert_slot_bytes = slot_bytes;
    candidate.host_available_bytes_at_admission = host_available_memory();
    candidate.requested_context_tokens = requested_context;
    candidate.effective_context_tokens = effective_context;
    candidate.maximum_routed_expert_slots = Q36_LAYERS * Q36_EXPERTS;
    candidate.maximum_visual_tokens_per_image = vision_mode == Q36_VISION_ENABLED ?
        Q36_IMAGE_MAX_VISUAL_TOKENS : 0U;

    uint64_t common = candidate.language_fixed_bytes;
    if (!add_checked(&common, candidate.sequence_state_bytes) ||
        !add_checked(&common, candidate.q4_kv_bytes) ||
        !add_checked(&common, candidate.attention_scratch_bytes) ||
        !add_checked(&common, candidate.projector_resident_bytes) ||
        !add_checked(&common, candidate.vision_workspace_bytes)) {
        return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                  budget_bytes, requested_context, effective_context,
                                  "resource-plan arithmetic overflow");
    }

    uint64_t resident_accounted = common;
    uint64_t resident_experts = 0U;
    if (!multiply_checked(Q36_EXPERT_TRIPLET_BYTES, Q36_LAYERS * Q36_EXPERTS,
                          &resident_experts) ||
        !add_checked(&resident_accounted, text_workspace_bytes(false)) ||
        !add_checked(&resident_accounted, resident_experts)) {
        return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                  budget_bytes, requested_context, effective_context,
                                  "resident-plan arithmetic overflow");
    }
    uint64_t resident_committed = resident_accounted;
    if (!add_checked(&resident_committed, Q36_OPAQUE_RUNTIME_RESERVE_BYTES)) {
        return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                  budget_bytes, requested_context, effective_context,
                                  "resident-plan arithmetic overflow");
    }

    if (resident_committed <= budget_bytes) {
        candidate.text_workspace_bytes = text_workspace_bytes(false);
        candidate.routed_expert_bytes = resident_experts;
        candidate.routed_expert_slots = Q36_LAYERS * Q36_EXPERTS;
        candidate.execution_regime = Q36_EXECUTION_RESIDENT;
        candidate.accounted_allocation_bytes = resident_accounted;
    } else {
        candidate.text_workspace_bytes = text_workspace_bytes(true);
        const uint64_t fixed_metadata = constrained_expert_fixed_metadata_bytes();
        const uint64_t per_slot_metadata = constrained_expert_per_slot_metadata_bytes();
        uint64_t constrained_base = common;
        if (!add_checked(&constrained_base, candidate.text_workspace_bytes) ||
            !add_checked(&constrained_base, fixed_metadata)) {
            return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                      budget_bytes, requested_context, effective_context,
                                      "constrained-plan arithmetic overflow");
        }
        uint64_t per_slot = slot_bytes;
        if (!add_checked(&per_slot, per_slot_metadata)) {
            return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                      budget_bytes, requested_context, effective_context,
                                      "expert-slot arithmetic overflow");
        }
        uint64_t minimum = constrained_base;
        uint64_t minimum_slots = 0U;
        if (!multiply_checked(Q36_MIN_EXPERT_SLOTS, per_slot, &minimum_slots) ||
            !add_checked(&minimum, minimum_slots) ||
            !add_checked(&minimum, Q36_OPAQUE_RUNTIME_RESERVE_BYTES) || budget_bytes < minimum) {
            return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, minimum,
                                      budget_bytes, requested_context, effective_context,
                                      "budget cannot admit the minimum routed-expert cache");
        }
        const uint64_t available_for_slots = budget_bytes - Q36_OPAQUE_RUNTIME_RESERVE_BYTES -
            constrained_base;
        uint64_t slots = available_for_slots / per_slot;
        if (slots >= Q36_LAYERS * Q36_EXPERTS) slots = Q36_LAYERS * Q36_EXPERTS - 1U;
        candidate.routed_expert_slots = (uint32_t)slots;
        candidate.execution_regime = Q36_EXECUTION_CONSTRAINED;
        if (!multiply_checked(slots, per_slot_metadata, &candidate.expert_metadata_bytes) ||
            !add_checked(&candidate.expert_metadata_bytes, fixed_metadata) ||
            !multiply_checked(slots, slot_bytes, &candidate.routed_expert_bytes)) {
            return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                      budget_bytes, requested_context, effective_context,
                                      "constrained-plan arithmetic overflow");
        }
        candidate.accounted_allocation_bytes = common;
        if (!add_checked(&candidate.accounted_allocation_bytes, candidate.text_workspace_bytes) ||
            !add_checked(&candidate.accounted_allocation_bytes, candidate.expert_metadata_bytes) ||
            !add_checked(&candidate.accounted_allocation_bytes, candidate.routed_expert_bytes)) {
            return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                      budget_bytes, requested_context, effective_context,
                                      "constrained-plan arithmetic overflow");
        }
    }
    candidate.committed_budget_bytes = candidate.accounted_allocation_bytes;
    if (!add_checked(&candidate.committed_budget_bytes, Q36_OPAQUE_RUNTIME_RESERVE_BYTES)) {
        return diagnostic_failure(diagnostic, Q36_STATUS_RESOURCE_LIMIT, UINT64_MAX,
                                  budget_bytes, requested_context, effective_context,
                                  "committed-budget arithmetic overflow");
    }
    candidate.unused_budget_bytes = budget_bytes - candidate.committed_budget_bytes;
    *plan = candidate;
    diagnostic_clear(diagnostic);
    return Q36_STATUS_OK;
}

q36_status_t q36_resource_plan(const q36_plan_request_t *request,
                               q36_resource_plan_t *plan,
                               q36_diagnostic_t *diagnostic) {
    if (request == NULL || request->model == NULL || request->sequence == NULL ||
        request->model->release_directory == NULL || plan == NULL) {
        return diagnostic_failure(diagnostic, Q36_STATUS_INVALID_ARGUMENT, 0U, 0U,
                                  0U, 0U, "resource-plan arguments are required");
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil)
        return diagnostic_failure(diagnostic, Q36_STATUS_UNSUPPORTED_DEVICE, 0U,
                                  request->model->memory_budget_bytes,
                                  request->sequence->context_capacity_tokens, 0U,
                                  "Metal device is unavailable");
    q36_support_report_t support = {0};
    q36_status_t status = q36_support_query(&support, diagnostic);
    if (status == Q36_STATUS_OK && !support.supported) {
        status = diagnostic_failure(diagnostic, Q36_STATUS_UNSUPPORTED_DEVICE, 0U,
                                    request->model->memory_budget_bytes,
                                    request->sequence->context_capacity_tokens, 0U,
                                    "required macOS/Metal capabilities are unavailable");
    }
    if (status == Q36_STATUS_OK) {
        status = resource_plan_build(device, request->model->memory_budget_bytes,
                                     request->sequence->context_capacity_tokens,
                                     request->sequence->vision_mode, plan, diagnostic);
    }
    [device release];
    return status;
}

static void * expert_loader_main(void * context){const q36_loader_context * loader=(const q36_loader_context *)context;
    q36_model * model=loader->model;const uint32_t worker=loader->worker;
    for(;;){pthread_mutex_lock(&model->loader_mutex);q36_load_job * job=NULL;
        while(job==NULL&&!model->loader_stop){if(!model->loader_cancel)
            for(uint32_t i=0U;i<model->loader_job_count;++i)if(model->loader_jobs[i].state==0U){job=&model->loader_jobs[i];job->state=1U;
                job->worker=worker;break;}
            if(job==NULL)pthread_cond_wait(&model->loader_work,&model->loader_mutex);}
        if(model->loader_stop){pthread_mutex_unlock(&model->loader_mutex);break;}
        const uint32_t layer=job->layer,expert=job->expert,slot=job->slot,generation=job->generation;
        pthread_mutex_unlock(&model->loader_mutex);q36_status status=Q36_OK;
        const q36_layer_view * view=&model->layers[layer];const q36_tensor_info * tensors[3]={view->expert_gate,view->expert_up,view->expert_down};
        uint8_t * prefix=(uint8_t *)[model->expert_prefix_cache[slot] contents];
        uint8_t * down=(uint8_t *)[model->expert_down_cache[slot] contents];
#ifdef Q36_STREAM_TESTING
        if(getenv("Q36_TEST_SLOW_READ")!=NULL)(void)usleep(50000U);
#endif
        for(uint32_t matrix=0U;matrix<2U&&status==Q36_OK;++matrix){const q36_tensor_info * tensor=tensors[matrix];
            const uint64_t stride=tensor==NULL?0U:tensor->byte_count/Q36_EXPERTS;if(stride!=Q36_EXPERT_MATRIX_BYTES){status=Q36_ERR_FORMAT;break;}
#ifdef Q36_STREAM_TESTING
            if(matrix==1U&&getenv("Q36_TEST_PARTIAL_READ_FAIL")!=NULL){status=Q36_ERR_IO;break;}
#endif
            status=read_at(model->index.descriptor,model->index.data_offset+tensor->relative_offset+(uint64_t)expert*stride,
                prefix+(uint64_t)matrix*Q36_EXPERT_MATRIX_BYTES,(size_t)stride);}
        pthread_mutex_lock(&model->loader_mutex);
        if(model->expert_generations[slot]!=generation)status=Q36_ERR_IO;
        job->prefix_status=status;job->prefix_ready=true;
        if(status!=Q36_OK){job->down_status=status;job->down_ready=true;job->state=2U;--model->loader_remaining;}
        pthread_cond_broadcast(&model->loader_done);pthread_mutex_unlock(&model->loader_mutex);
        if(status==Q36_OK){const q36_tensor_info * tensor=tensors[2];
            const uint64_t stride=tensor==NULL?0U:tensor->byte_count/Q36_EXPERTS;
            if(stride!=Q36_EXPERT_MATRIX_BYTES)status=Q36_ERR_FORMAT;
            if(status==Q36_OK)status=read_at(model->index.descriptor,
                model->index.data_offset+tensor->relative_offset+(uint64_t)expert*stride,down,(size_t)stride);
            pthread_mutex_lock(&model->loader_mutex);
            if(model->expert_generations[slot]!=generation)status=Q36_ERR_IO;
            job->down_status=status;job->down_ready=true;job->state=2U;--model->loader_remaining;
            pthread_cond_broadcast(&model->loader_done);pthread_mutex_unlock(&model->loader_mutex);}
    }return NULL;}

static q36_status start_expert_loads(q36_model * model,uint32_t layer,const uint32_t * experts,uint32_t count,
                                     uint32_t * slots,bool * ready,uint32_t * submitted){
    pthread_mutex_lock(&model->loader_mutex);if(model->loader_cancel){pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_CANCELLED;}
    if(model->loader_remaining!=0U){pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_BUSY;}
    model->loader_job_count=0U;*submitted=0U;const uint32_t original_used=model->expert_used;
    uint32_t old_tags[Q36_EXPERTS]={0U},planned_evictions[Q36_LAYERS]={0U};bool pinned[Q36_EXPERTS]={false};
    const uint32_t layer_floor=model->expert_capacity>Q36_EXPERTS?(model->expert_capacity-Q36_EXPERTS)/Q36_LAYERS:0U;
    /* Pin every existing hit before selecting any eviction victim.  A miss that
       appears earlier in the routed list must not evict a later hit. */
    for(uint32_t item=0U;item<count;++item){const uint32_t key=layer*Q36_EXPERTS+experts[item];
        const uint32_t slot=model->expert_locations[key]<0?UINT32_MAX:(uint32_t)model->expert_locations[key];
        if(slot!=UINT32_MAX){ready[item]=true;slots[item]=slot;pinned[item]=true;++model->expert_pins[slot];}
        else ready[item]=false;}
    for(uint32_t item=0U;item<count;++item){
#ifdef Q36_STREAM_TESTING
        if(item==3U&&getenv("Q36_TEST_RESERVATION_FAIL")!=NULL){for(uint32_t undo=0U;undo<count;++undo)if(pinned[undo])--model->expert_pins[slots[undo]];
            model->expert_used=original_used;pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_MEMORY;}
#endif
        if(ready[item])continue;uint32_t slot=UINT32_MAX;uint64_t oldest=UINT64_MAX;
        if(model->expert_used<model->expert_capacity)slot=model->expert_used++;
        else {for(uint32_t i=0U;i<model->expert_capacity;++i)if(model->expert_pins[i]==0U&&model->expert_tags[i]!=0U){
                const uint32_t old_layer=(model->expert_tags[i]-1U)/Q36_EXPERTS;
                if(model->expert_layer_counts[old_layer]>layer_floor+planned_evictions[old_layer]&&model->expert_ages[i]<oldest){
                    oldest=model->expert_ages[i];slot=i;}}
            if(slot==UINT32_MAX)for(uint32_t i=0U;i<model->expert_capacity;++i)if(model->expert_pins[i]==0U&&model->expert_ages[i]<oldest){
                oldest=model->expert_ages[i];slot=i;}}
        if(slot==UINT32_MAX){for(uint32_t undo=0U;undo<count;++undo)if(pinned[undo])--model->expert_pins[slots[undo]];
            model->expert_used=original_used;pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_MEMORY;}
        old_tags[item]=model->expert_tags[slot];if(old_tags[item]!=0U)++planned_evictions[(old_tags[item]-1U)/Q36_EXPERTS];
        slots[item]=slot;pinned[item]=true;++model->expert_pins[slot];
    }
    for(uint32_t item=0U;item<count;++item){const uint32_t expert=experts[item],slot=slots[item];
        model->expert_ages[slot]=++model->expert_clock;if(ready[item])continue;
        if(old_tags[item]!=0U){const uint32_t old_layer=(old_tags[item]-1U)/Q36_EXPERTS;
            model->expert_locations[old_tags[item]-1U]=-1;model->expert_tags[slot]=0U;
            if(model->gpu_expert_locations!=nil){q36_gpu_cache_location * gpu=(q36_gpu_cache_location *)[model->gpu_expert_locations contents];
                gpu[old_tags[item]-1U].slot=UINT32_MAX;gpu[old_tags[item]-1U].generation=0U;}
            if(model->expert_layer_counts[old_layer]!=0U)--model->expert_layer_counts[old_layer];}
        const uint32_t generation=++model->expert_generations[slot];
        if(model->gpu_expert_generations!=nil)((uint32_t *)[model->gpu_expert_generations contents])[slot]=generation;
        q36_load_job * job=&model->loader_jobs[model->loader_job_count++];
        *job=(q36_load_job){.layer=layer,.expert=expert,.slot=slot,.generation=generation,
            .state=0U,.worker=UINT32_MAX,.prefix_status=Q36_OK,.down_status=Q36_OK};}
    model->loader_remaining=model->loader_job_count;*submitted=model->loader_job_count;
    pthread_cond_broadcast(&model->loader_work);pthread_mutex_unlock(&model->loader_mutex);return Q36_OK;
}

static q36_status start_resolved_expert_loads(q36_model * model,uint32_t layer,const uint32_t * experts,
                                               const uint32_t * resolved_slots,const uint32_t * resolved_generations,
                                               const uint32_t * misses,uint32_t * slots,bool * ready,uint32_t * submitted){
    pthread_mutex_lock(&model->loader_mutex);if(model->loader_cancel){pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_CANCELLED;}
    if(model->loader_remaining!=0U){pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_BUSY;}
    model->loader_job_count=0U;*submitted=0U;const uint32_t original_used=model->expert_used;
    uint32_t old_tags[Q36_EXPERTS_USED]={0U},planned_evictions[Q36_LAYERS]={0U};bool pinned[Q36_EXPERTS_USED]={false};
    const uint32_t layer_floor=model->expert_capacity>Q36_EXPERTS?(model->expert_capacity-Q36_EXPERTS)/Q36_LAYERS:0U;
    uint32_t gpu_misses=0U;
    for(uint32_t item=0U;item<Q36_EXPERTS_USED;++item){const uint32_t slot=resolved_slots[item],key=layer*Q36_EXPERTS+experts[item];
#ifdef Q36_STREAM_TESTING
        if(item==3U&&getenv("Q36_TEST_RESERVATION_FAIL")!=NULL){for(uint32_t undo=0U;undo<item;++undo)if(pinned[undo])--model->expert_pins[slots[undo]];
            pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_MEMORY;}
#endif
        uint32_t current=slot;
        /* The GPU route snapshot can precede a completion-handler publication.
           Reconcile its misses after draining publications instead of loading a
           duplicate copy into a second slot. */
        if(slot==UINT32_MAX){++gpu_misses;
            current=model->expert_locations[key]<0?UINT32_MAX:(uint32_t)model->expert_locations[key];}
        if(current==UINT32_MAX){ready[item]=false;continue;}
        if(current>=model->expert_capacity||model->expert_tags[current]!=key+1U||model->expert_locations[key]!=(int32_t)current||
           (slot!=UINT32_MAX&&model->expert_generations[current]!=resolved_generations[item])){
            for(uint32_t undo=0U;undo<item;++undo)if(pinned[undo])--model->expert_pins[slots[undo]];
            pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_IO;}
        ready[item]=true;slots[item]=current;pinned[item]=true;++model->expert_pins[current];model->expert_ages[current]=++model->expert_clock;}
    if(misses[0]!=gpu_misses){for(uint32_t item=0U;item<Q36_EXPERTS_USED;++item)if(pinned[item])--model->expert_pins[slots[item]];
        pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_IO;}
    for(uint32_t miss=0U;miss<gpu_misses;++miss){const uint32_t choice=misses[1U+2U*miss],expert=misses[2U+2U*miss];
        if(choice>=Q36_EXPERTS_USED||expert!=experts[choice]||resolved_slots[choice]!=UINT32_MAX){
            for(uint32_t item=0U;item<Q36_EXPERTS_USED;++item)if(pinned[item])--model->expert_pins[slots[item]];
            pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_IO;}}
    for(uint32_t item=0U;item<Q36_EXPERTS_USED;++item)if(!ready[item]){uint32_t slot=UINT32_MAX;uint64_t oldest=UINT64_MAX;
        if(model->expert_used<model->expert_capacity)slot=model->expert_used++;
        else{for(uint32_t i=0U;i<model->expert_capacity;++i)if(model->expert_pins[i]==0U&&model->expert_tags[i]!=0U){
                const uint32_t old_layer=(model->expert_tags[i]-1U)/Q36_EXPERTS;
                if(model->expert_layer_counts[old_layer]>layer_floor+planned_evictions[old_layer]&&model->expert_ages[i]<oldest){oldest=model->expert_ages[i];slot=i;}}
            if(slot==UINT32_MAX)for(uint32_t i=0U;i<model->expert_capacity;++i)if(model->expert_pins[i]==0U&&model->expert_ages[i]<oldest){oldest=model->expert_ages[i];slot=i;}}
        if(slot==UINT32_MAX){for(uint32_t undo=0U;undo<Q36_EXPERTS_USED;++undo)if(pinned[undo])--model->expert_pins[slots[undo]];
            model->expert_used=original_used;pthread_mutex_unlock(&model->loader_mutex);return Q36_ERR_MEMORY;}
        old_tags[item]=model->expert_tags[slot];if(old_tags[item]!=0U)++planned_evictions[(old_tags[item]-1U)/Q36_EXPERTS];
        slots[item]=slot;pinned[item]=true;++model->expert_pins[slot];model->expert_ages[slot]=++model->expert_clock;}
    for(uint32_t item=0U;item<Q36_EXPERTS_USED;++item)if(!ready[item]){const uint32_t slot=slots[item];
        if(old_tags[item]!=0U){const uint32_t old_key=old_tags[item]-1U,old_layer=old_key/Q36_EXPERTS;
            model->expert_locations[old_key]=-1;model->expert_tags[slot]=0U;q36_gpu_cache_location * gpu=(q36_gpu_cache_location *)[model->gpu_expert_locations contents];
            gpu[old_key].slot=UINT32_MAX;gpu[old_key].generation=0U;if(model->expert_layer_counts[old_layer]!=0U)--model->expert_layer_counts[old_layer];}
        const uint32_t generation=++model->expert_generations[slot];((uint32_t *)[model->gpu_expert_generations contents])[slot]=generation;
        q36_load_job * job=&model->loader_jobs[model->loader_job_count++];
        *job=(q36_load_job){.layer=layer,.expert=experts[item],.slot=slot,.generation=generation,
            .state=0U,.worker=UINT32_MAX,.prefix_status=Q36_OK,.down_status=Q36_OK};}
    model->loader_remaining=model->loader_job_count;*submitted=model->loader_job_count;
    pthread_cond_broadcast(&model->loader_work);pthread_mutex_unlock(&model->loader_mutex);return Q36_OK;
}

enum { Q36_PHASE_PREFIX=1U,Q36_PHASE_DOWN=2U,Q36_PHASE_COMBINED=3U };

static void complete_loaded_phase(q36_model * model,uint32_t job_index,uint32_t phase,bool succeeded){
    pthread_mutex_lock(&model->loader_mutex);q36_load_job * job=&model->loader_jobs[job_index];
    if((phase&Q36_PHASE_PREFIX)!=0U){job->prefix_gpu_done=true;job->prefix_gpu_ok=succeeded;}
    if((phase&Q36_PHASE_DOWN)!=0U){job->down_gpu_done=true;job->down_gpu_ok=succeeded;}
    const uint32_t key=job->layer*Q36_EXPERTS+job->expert;
    if(!job->published&&job->prefix_gpu_done&&job->down_gpu_done){
        if(job->prefix_gpu_ok&&job->down_gpu_ok&&job->prefix_status==Q36_OK&&job->down_status==Q36_OK&&
           model->expert_generations[job->slot]==job->generation&&!atomic_load(&model->cancelled)){
            job->published=true;model->expert_tags[job->slot]=key+1U;model->expert_locations[key]=(int32_t)job->slot;
            ++model->expert_layer_counts[job->layer];
            q36_gpu_cache_location * gpu=(q36_gpu_cache_location *)[model->gpu_expert_locations contents];
            gpu[key].generation=job->generation;gpu[key].slot=job->slot;
        }else{model->expert_tags[job->slot]=0U;model->expert_locations[key]=-1;
            q36_gpu_cache_location * gpu=(q36_gpu_cache_location *)[model->gpu_expert_locations contents];
            gpu[key].slot=UINT32_MAX;gpu[key].generation=0U;}}
    if(!succeeded)atomic_store(&model->stream_command_failed,true);
    if(model->pending_publications!=0U)--model->pending_publications;
    pthread_cond_broadcast(&model->loader_work);pthread_cond_broadcast(&model->loader_done);
    pthread_mutex_unlock(&model->loader_mutex);
}

static q36_status begin_loaded_phase_command(q36_model * model,uint32_t job_index,uint32_t phase,
                                              id<MTLCommandBuffer> * command,id<MTLComputeCommandEncoder> * encoder){
    if(job_index>=model->loader_job_count)return Q36_ERR_IO;const q36_load_job * job=&model->loader_jobs[job_index];
    if(job->worker>=Q36_LOADER_THREADS)return Q36_ERR_IO;
    *command=[model->queue commandBuffer];if(*command==nil)return Q36_ERR_MEMORY;
#ifdef Q36_STREAM_TESTING
    if(getenv("Q36_TEST_PHASE_SETUP_FAIL")!=NULL)return Q36_ERR_MEMORY;
#endif
    *encoder=[*command computeCommandEncoder];if(*encoder==nil)return Q36_ERR_MEMORY;
    pthread_mutex_lock(&model->loader_mutex);++model->pending_publications;pthread_mutex_unlock(&model->loader_mutex);
    [*command addCompletedHandler:^(id<MTLCommandBuffer> completed){
#ifdef Q36_STREAM_TESTING
        if(getenv("Q36_TEST_SLOW_COMPLETION")!=NULL)(void)usleep(50000U);
#endif
        bool succeeded=[completed status]==MTLCommandBufferStatusCompleted;
#ifdef Q36_STREAM_TESTING
        if(getenv("Q36_TEST_COMMAND_FAIL")!=NULL)succeeded=false;
#endif
        complete_loaded_phase(model,job_index,phase,succeeded);}];
    return Q36_OK;
}

static void release_loaded_phase(q36_model * model,uint32_t job_index,uint32_t phase){
    (void)model;(void)job_index;(void)phase;
}

static q36_status wait_loaded_phase(q36_model * model,bool allow_split,uint32_t * job_index,uint32_t * phase){
    pthread_mutex_lock(&model->loader_mutex);
    for(;;){for(uint32_t i=0U;i<model->loader_job_count;++i){q36_load_job * job=&model->loader_jobs[i];
            if(job->prefix_ready&&!job->prefix_taken&&(allow_split||job->down_ready)){job->prefix_taken=true;*job_index=i;
                if(job->down_ready&&!job->down_taken){job->down_taken=true;*phase=Q36_PHASE_COMBINED;
                    const q36_status status=job->prefix_status==Q36_OK?job->down_status:job->prefix_status;
                    pthread_mutex_unlock(&model->loader_mutex);return status;}
                *phase=Q36_PHASE_PREFIX;const q36_status status=job->prefix_status;
                pthread_mutex_unlock(&model->loader_mutex);return status;}
            if(job->down_ready&&job->prefix_taken&&!job->down_taken){job->down_taken=true;*job_index=i;*phase=Q36_PHASE_DOWN;
                const q36_status status=job->down_status;
                pthread_mutex_unlock(&model->loader_mutex);return status;}}
        pthread_cond_wait(&model->loader_done,&model->loader_mutex);}
}

static void unpin_experts(q36_model * model,const uint32_t * slots,uint32_t count){pthread_mutex_lock(&model->loader_mutex);
    while(model->pending_publications!=0U)pthread_cond_wait(&model->loader_done,&model->loader_mutex);
    for(uint32_t i=0U;i<count;++i)if(model->expert_pins[slots[i]]!=0U)--model->expert_pins[slots[i]];pthread_mutex_unlock(&model->loader_mutex);}

typedef struct q36_block_q4_k {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} q36_block_q4_k;

typedef struct q36_block_q8_0 { uint16_t d; int8_t qs[32]; } q36_block_q8_0;
typedef struct q36_block_q6_k { uint8_t ql[128],qh[64];int8_t scales[16];uint16_t d; } q36_block_q6_k;

static float half_to_float(uint16_t value) {
    const uint32_t sign = (uint32_t) (value & 0x8000U) << 16;
    uint32_t exponent = (value >> 10) & 0x1fU;
    uint32_t mantissa = value & 0x3ffU;
    uint32_t bits;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            exponent = 127U - 15U + 1U;
            while ((mantissa & 0x400U) == 0U) {
                mantissa <<= 1;
                exponent -= 1U;
            }
            mantissa &= 0x3ffU;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31U) {
        bits = sign | 0x7f800000U | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112U) << 23) | (mantissa << 13);
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static void q4_scale_min(uint32_t group, const uint8_t * scales, uint8_t * scale, uint8_t * minimum) {
    if (group < 4U) {
        *scale = scales[group] & 63U;
        *minimum = scales[group + 4U] & 63U;
    } else {
        *scale = (uint8_t) ((uint32_t) (scales[group + 4U] & 15U) |
                           ((uint32_t) (scales[group - 4U] >> 6) << 4));
        *minimum = (uint8_t) ((uint32_t) (scales[group + 4U] >> 4) |
                             ((uint32_t) (scales[group] >> 6) << 4));
    }
}

static void dequantize_q4_row(const q36_block_q4_k * blocks, float * output, uint32_t count) {
    const uint32_t block_count = count / 256U;
    for (uint32_t block_index = 0U; block_index < block_count; ++block_index) {
        const q36_block_q4_k * block = &blocks[block_index];
        const float d = half_to_float(block->d);
        const float dmin = half_to_float(block->dmin);
        for (uint32_t local = 0U; local < 256U; ++local) {
            const uint32_t half_block = local / 64U;
            const uint32_t within = local % 64U;
            const uint32_t group = half_block * 2U + within / 32U;
            uint8_t scale = 0U;
            uint8_t minimum = 0U;
            q4_scale_min(group, block->scales, &scale, &minimum);
            const uint8_t packed = block->qs[half_block * 32U + within % 32U];
            const uint8_t quant = within < 32U ? packed & 15U : packed >> 4;
            output[block_index * 256U + local] = d * scale * quant - dmin * minimum;
        }
    }
}

static float scalar_dot_row(const q36_tensor_info * tensor,const uint8_t * row,const float * input){
    const uint32_t count=(uint32_t)tensor->dimensions[0];float sum=0.0F;
    if(tensor->type==8U){const q36_block_q8_0 * blocks=(const q36_block_q8_0 *)row;
        for(uint32_t b=0U;b<count/32U;++b){const float d=half_to_float(blocks[b].d);
            for(uint32_t i=0U;i<32U;++i)sum+=d*(float)blocks[b].qs[i]*input[b*32U+i];}}
    else if(tensor->type==12U){const q36_block_q4_k * blocks=(const q36_block_q4_k *)row;float values[256];
        for(uint32_t b=0U;b<count/256U;++b){dequantize_q4_row(&blocks[b],values,256U);
            for(uint32_t i=0U;i<256U;++i)sum+=values[i]*input[b*256U+i];}}
    else if(tensor->type==14U){const q36_block_q6_k * blocks=(const q36_block_q6_k *)row;
        for(uint32_t b=0U;b<count/256U;++b){const q36_block_q6_k * x=&blocks[b];const float d=half_to_float(x->d);
            for(uint32_t n=0U;n<256U;n+=128U)for(uint32_t l=0U;l<32U;++l){const uint32_t is=l/16U;
                const int32_t q1=(int32_t)((x->ql[n/2U+l]&15U)|(((x->qh[n/4U+l]>>0)&3U)<<4))-32;
                const int32_t q2=(int32_t)((x->ql[n/2U+l+32U]&15U)|(((x->qh[n/4U+l]>>2)&3U)<<4))-32;
                const int32_t q3=(int32_t)((x->ql[n/2U+l]>>4)|(((x->qh[n/4U+l]>>4)&3U)<<4))-32;
                const int32_t q4=(int32_t)((x->ql[n/2U+l+32U]>>4)|(((x->qh[n/4U+l]>>6)&3U)<<4))-32;
                const uint32_t scale=n/16U+is;
                sum+=d*((float)x->scales[scale]*(float)q1*input[b*256U+n+l]+(float)x->scales[scale+2U]*(float)q2*input[b*256U+n+l+32U]+
                    (float)x->scales[scale+4U]*(float)q3*input[b*256U+n+l+64U]+(float)x->scales[scale+6U]*(float)q4*input[b*256U+n+l+96U]);}}}
    return sum;
}

static q36_status read_at(int descriptor, uint64_t offset, void * destination, size_t bytes) {
    size_t complete = 0U;
    while (complete < bytes) {
        const ssize_t count = pread(descriptor, (uint8_t *) destination + complete, bytes - complete,
                                    (off_t) (offset + complete));
        if (count < 0) {
            if (errno == EINTR) continue;
            (void)fprintf(stderr,"q36: artifact tensor read failed at %llu: %s\n",
                          (unsigned long long)(offset+complete),strerror(errno));
            return Q36_ERR_IO;
        }
        if (count == 0) {(void)fprintf(stderr,"q36: unexpected artifact EOF at %llu\n",
                                      (unsigned long long)(offset+complete));return Q36_ERR_IO;}
        complete += (size_t) count;
    }
    return Q36_OK;
}

static const q36_tensor_info * require_tensor(q36_model * model, const char * name) {
    const q36_tensor_info * tensor = q36_gguf_find(&model->index, name);
    if (tensor == NULL) {
        (void) fprintf(stderr, "q36: required tensor missing: %s\n", name);
    }
    return tensor;
}

static uint32_t row_bytes_for(uint32_t type, uint32_t input_count) {
    switch (type) {
        case 0U: return input_count * 4U;
        case 8U: return input_count / 32U * 34U;
        case 12U: return input_count / 256U * 144U;
        case 14U: return input_count / 256U * 210U;
        default: return 0U;
    }
}

static int pipeline_slot(uint32_t type) {
    switch (type) {
        case 0U: return 0;
        case 8U: return 8;
        case 12U: return 12;
        case 14U: return 14;
        default: return -1;
    }
}

static int matmul_pipeline_slot(uint32_t type) {
    switch (type) {
        case 0U: return 36;
        case 8U: return 37;
        case 12U: return 38;
        case 14U: return 39;
        default: return -1;
    }
}

static q36_status matvec_view(q36_model * model, const q36_tensor_info * tensor,
                              uint64_t view_offset, uint32_t input_count, uint32_t output_count,
                              const float * input, float * output) {
    const uint32_t row_bytes = row_bytes_for(tensor->type, input_count);
    const int slot = pipeline_slot(tensor->type);
    const uint64_t weight_bytes_64 = (uint64_t) row_bytes * output_count;
    if (row_bytes == 0U || slot < 0 || weight_bytes_64 > SIZE_MAX) return Q36_ERR_FORMAT;
    const size_t weight_bytes = (size_t) weight_bytes_64;
    const uint64_t tensor_index = (uint64_t) (tensor - model->index.tensors);
    const bool is_resident = model->resident != NULL && model->resident[tensor_index] != nil;
    id<MTLBuffer> weights = is_resident ? model->resident[tensor_index]
        : [model->device newBufferWithLength:weight_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> inputs = [model->device newBufferWithBytes:input length:(size_t) input_count * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> outputs = [model->device newBufferWithLength:(size_t) output_count * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
    if (weights == nil || inputs == nil || outputs == nil) {
        if (!is_resident) [weights release];
        [inputs release]; [outputs release];
        return Q36_ERR_MEMORY;
    }
    q36_status status = is_resident ? Q36_OK
        : read_at(model->index.descriptor, model->index.data_offset + tensor->relative_offset + view_offset,
                  [weights contents], weight_bytes);
    if (status == Q36_OK) {
        id<MTLCommandBuffer> command = [model->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        q36_matvec_params parameters = { input_count, output_count, row_bytes };
        [encoder setComputePipelineState:model->pipelines[slot]];
        [encoder setBuffer:weights offset:is_resident ? (NSUInteger) view_offset : 0U atIndex:0];
        [encoder setBuffer:inputs offset:0 atIndex:1];
        [encoder setBuffer:outputs offset:0 atIndex:2];
        [encoder setBytes:&parameters length:sizeof(parameters) atIndex:3];
        const bool packed_q4 = tensor->type == 12U;
        const bool packed_q8 = tensor->type == 8U;
        const bool packed_q6 = tensor->type == 14U;
        if (packed_q8) [encoder setThreadgroupMemoryLength:2U * 32U * sizeof(float) atIndex:0];
        const uint32_t groups = packed_q4 ? (output_count + 3U) / 4U :
                                packed_q8 ? (output_count + 1U) / 2U :
                                packed_q6 ? (output_count + 3U) / 4U : output_count;
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1U, 1U)
                  threadsPerThreadgroup:MTLSizeMake(packed_q8 ? 128U : (packed_q4 || packed_q6) ? 64U : 32U, 1U, 1U)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if ([command status] != MTLCommandBufferStatusCompleted) {
            status = Q36_ERR_IO;
        } else {
            memcpy(output, [outputs contents], (size_t) output_count * sizeof(float));
        }
    }
    if (!is_resident) [weights release];
    [inputs release]; [outputs release];
    return status;
}

static q36_status matvec(q36_model * model, const char * name, const float * input, float * output) {
    const q36_tensor_info * tensor = require_tensor(model, name);
    if (tensor == NULL || (tensor->dimension_count != 1U && tensor->dimension_count != 2U) ||
        tensor->dimensions[0] > UINT32_MAX ||
        (tensor->dimension_count == 2U && tensor->dimensions[1] > UINT32_MAX)) {
        (void) fprintf(stderr, "q36: invalid matrix contract: %s\n", name);
        return Q36_ERR_FORMAT;
    }
    const uint32_t outputs = tensor->dimension_count == 1U ? 1U : (uint32_t) tensor->dimensions[1];
    const q36_status status = matvec_view(model, tensor, 0U, (uint32_t) tensor->dimensions[0],
                                          outputs, input, output);
    if (status != Q36_OK) (void) fprintf(stderr, "q36: matvec failed: %s (%s)\n", name, q36_status_string(status));
    return status;
}

static q36_status expert_matvec(q36_model * model, const char * name, uint32_t expert,
                                const float * input, float * output) {
    const q36_tensor_info * tensor = require_tensor(model, name);
    if (tensor == NULL || tensor->dimension_count != 3U || tensor->dimensions[2] != Q36_EXPERTS ||
        tensor->dimensions[0] > UINT32_MAX || tensor->dimensions[1] > UINT32_MAX) return Q36_ERR_FORMAT;
    const uint64_t stride = tensor->byte_count / Q36_EXPERTS;
    return matvec_view(model, tensor, stride * expert, (uint32_t) tensor->dimensions[0],
                       (uint32_t) tensor->dimensions[1], input, output);
}

static q36_status read_f32(q36_model * model, const char * name, float * output, size_t count) {
    const q36_tensor_info * tensor = require_tensor(model, name);
    if (tensor == NULL || tensor->type != 0U || tensor->byte_count != count * sizeof(float)) {
        (void) fprintf(stderr, "q36: invalid f32 contract: %s expected=%zu actual=%llu\n", name,
                       count * sizeof(float), (unsigned long long) (tensor == NULL ? 0U : tensor->byte_count));
        return Q36_ERR_FORMAT;
    }
    return read_at(model->index.descriptor, model->index.data_offset + tensor->relative_offset,
                   output, count * sizeof(float));
}

static q36_status encode_matvec_tensor(q36_model * model, id<MTLComputeCommandEncoder> encoder,
                                       const q36_tensor_info * tensor,id<MTLBuffer> input,id<MTLBuffer> output) {
    if (tensor == NULL || tensor->dimension_count < 1U || tensor->dimension_count > 2U ||
        tensor->dimensions[0] > UINT32_MAX ||
        (tensor->dimension_count == 2U && tensor->dimensions[1] > UINT32_MAX)) return Q36_ERR_FORMAT;
    const uint32_t input_count = (uint32_t) tensor->dimensions[0];
    const uint32_t output_count = tensor->dimension_count == 1U ? 1U : (uint32_t) tensor->dimensions[1];
    const uint32_t row_bytes = row_bytes_for(tensor->type, input_count);
    const int slot = pipeline_slot(tensor->type);
    const uint64_t item = (uint64_t) (tensor - model->index.tensors);
    if (row_bytes == 0U || slot < 0 || model->resident[item] == nil) return Q36_ERR_FORMAT;
    q36_matvec_params parameters = { input_count, output_count, row_bytes };
    [encoder setComputePipelineState:model->pipelines[slot]];
    [encoder setBuffer:model->resident[item] offset:0 atIndex:0];
    [encoder setBuffer:input offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:3];
    const bool packed_q4 = tensor->type == 12U;
    const bool packed_q8 = tensor->type == 8U;
    const bool packed_q6 = tensor->type == 14U;
    if (packed_q8) [encoder setThreadgroupMemoryLength:2U * 32U * sizeof(float) atIndex:0];
    const uint32_t groups = packed_q4 ? (output_count + 3U) / 4U :
                            packed_q8 ? (output_count + 1U) / 2U :
                            packed_q6 ? (output_count + 3U) / 4U : output_count;
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1U, 1U)
              threadsPerThreadgroup:MTLSizeMake(packed_q8 ? 128U : (packed_q4 || packed_q6) ? 64U : 32U, 1U, 1U)];
    return Q36_OK;
}

static q36_status encode_matmul_view(q36_model * model, id<MTLComputeCommandEncoder> encoder,
                                     const q36_tensor_info * tensor, uint64_t view_offset,
                                     uint32_t input_count, uint32_t output_count, uint32_t token_count,
                                     id<MTLBuffer> input, uint64_t input_offset,
                                     id<MTLBuffer> output, uint64_t output_offset) {
    const uint32_t row_bytes = row_bytes_for(tensor->type, input_count);
    const int slot = matmul_pipeline_slot(tensor->type);
    const uint64_t item = (uint64_t) (tensor - model->index.tensors);
    if (row_bytes == 0U || slot < 0 || token_count == 0U || model->resident[item] == nil) return Q36_ERR_FORMAT;
    q36_matmul_params parameters = { input_count, output_count, token_count, row_bytes };
    [encoder setComputePipelineState:model->pipelines[slot]];
    [encoder setBuffer:model->resident[item] offset:(NSUInteger) view_offset atIndex:0];
    [encoder setBuffer:input offset:(NSUInteger) input_offset atIndex:1];
    [encoder setBuffer:output offset:(NSUInteger) output_offset atIndex:2];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:3];
    [encoder setThreadgroupMemoryLength:4096U atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake((token_count + 127U) / 128U, (output_count + 63U) / 64U, 1U)
              threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
    return Q36_OK;
}

static q36_status encode_matmul_tensor(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                       const q36_tensor_info * tensor,uint32_t token_count,
                                       id<MTLBuffer> input,id<MTLBuffer> output){
    if(tensor==NULL||tensor->dimension_count<1U||tensor->dimension_count>2U||tensor->dimensions[0]>UINT32_MAX||
       (tensor->dimension_count==2U&&tensor->dimensions[1]>UINT32_MAX))return Q36_ERR_FORMAT;
    return encode_matmul_view(model,encoder,tensor,0U,(uint32_t)tensor->dimensions[0],
        tensor->dimension_count==1U?1U:(uint32_t)tensor->dimensions[1],token_count,input,0U,output,0U);
}

static q36_status encode_expert_tensor(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                       const q36_tensor_info * tensor,bool batched_input,id<MTLBuffer> selected,
                                       id<MTLBuffer> input,id<MTLBuffer> output) {
    if (tensor == NULL || tensor->type != 12U || tensor->dimension_count != 3U ||
        tensor->dimensions[2] != Q36_EXPERTS || tensor->dimensions[0] > UINT32_MAX ||
        tensor->dimensions[1] > UINT32_MAX) return Q36_ERR_FORMAT;
    const uint64_t item = (uint64_t) (tensor - model->index.tensors);
    const uint64_t expert_bytes = tensor->byte_count / Q36_EXPERTS;
    if (model->resident[item] == nil || expert_bytes > UINT32_MAX) return Q36_ERR_FORMAT;
    q36_expert_params parameters = {
        (uint32_t) tensor->dimensions[0], (uint32_t) tensor->dimensions[1],
        row_bytes_for(tensor->type, (uint32_t) tensor->dimensions[0]), (uint32_t) expert_bytes,
        batched_input ? 1U : 0U
    };
    [encoder setComputePipelineState:model->pipelines[23]];
    [encoder setBuffer:model->resident[item] offset:0 atIndex:0];
    [encoder setBuffer:input offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    [encoder setBuffer:selected offset:0 atIndex:3];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:4];
    [encoder dispatchThreadgroups:MTLSizeMake((parameters.output_count + 3U) / 4U, Q36_EXPERTS_USED, 1U)
              threadsPerThreadgroup:MTLSizeMake(64U, 1U, 1U)];
    return Q36_OK;
}

static q36_status encode_cached_matvec(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                       const q36_tensor_info * tensor,uint32_t slot,uint32_t matrix,
                                       id<MTLBuffer> input,uint64_t input_offset,id<MTLBuffer> output,uint64_t output_offset){
    if(tensor==NULL||tensor->type!=12U||tensor->dimension_count!=3U)return Q36_ERR_FORMAT;
    q36_matvec_params p={(uint32_t)tensor->dimensions[0],(uint32_t)tensor->dimensions[1],
                         row_bytes_for(12U,(uint32_t)tensor->dimensions[0])};
    if(slot>=model->expert_capacity||matrix>2U)return Q36_ERR_RANGE;
    id<MTLBuffer> weights=matrix<2U?model->expert_prefix_cache[slot]:model->expert_down_cache[slot];
    const NSUInteger offset=matrix<2U?(NSUInteger)((uint64_t)matrix*Q36_EXPERT_MATRIX_BYTES):0U;
    [encoder setComputePipelineState:model->pipelines[12]];[encoder setBuffer:weights offset:offset atIndex:0];
    [encoder setBuffer:input offset:(NSUInteger)input_offset atIndex:1];[encoder setBuffer:output offset:(NSUInteger)output_offset atIndex:2];
    [encoder setBytes:&p length:sizeof(p) atIndex:3];[encoder dispatchThreadgroups:MTLSizeMake((p.output_count+3U)/4U,1U,1U)
        threadsPerThreadgroup:MTLSizeMake(64U,1U,1U)];return Q36_OK;
}

static void encode_resolve_cached_routes(q36_model * model,id<MTLComputeCommandEncoder> encoder,uint32_t layer,
                                          id<MTLBuffer> selected){
    uint32_t shape[2]={layer,model->expert_capacity};[encoder setComputePipelineState:model->pipelines[59]];
    [encoder setBuffer:selected offset:0 atIndex:0];[encoder setBuffer:model->gpu_expert_locations offset:0 atIndex:1];
    [encoder setBuffer:model->gpu_expert_generations offset:0 atIndex:2];[encoder setBuffer:model->stream_route_slots offset:0 atIndex:3];
    [encoder setBuffer:model->stream_route_generations offset:0 atIndex:4];[encoder setBuffer:model->stream_route_misses offset:0 atIndex:5];
    [encoder setBytes:shape length:sizeof(shape) atIndex:6];[encoder dispatchThreads:MTLSizeMake(1U,1U,1U) threadsPerThreadgroup:MTLSizeMake(1U,1U,1U)];
}

static q36_status encode_gpu_cached_selected(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                              const q36_tensor_info * tensor,uint32_t matrix,bool batched_input,
                                              id<MTLBuffer> input,id<MTLBuffer> output){
    if(tensor==NULL||tensor->type!=12U||tensor->dimension_count!=3U||tensor->dimensions[2]!=Q36_EXPERTS||
       tensor->dimensions[0]>UINT32_MAX||tensor->dimensions[1]>UINT32_MAX)return Q36_ERR_FORMAT;
    q36_expert_params p={(uint32_t)tensor->dimensions[0],(uint32_t)tensor->dimensions[1],
        row_bytes_for(12U,(uint32_t)tensor->dimensions[0]),Q36_EXPERT_TRIPLET_BYTES,batched_input?1U:0U};
    if(model->expert_cache_arguments==nil||model->expert_cache_heap==nil)return Q36_ERR_MEMORY;
    uint32_t shape[2]={matrix,model->expert_capacity};[encoder useHeap:model->expert_cache_heap];
    [encoder setComputePipelineState:model->pipelines[60]];
    [encoder setBuffer:model->expert_cache_arguments offset:0 atIndex:0];[encoder setBuffer:input offset:0 atIndex:1];[encoder setBuffer:output offset:0 atIndex:2];
    [encoder setBuffer:model->stream_route_slots offset:0 atIndex:3];[encoder setBuffer:model->stream_route_generations offset:0 atIndex:4];
    [encoder setBytes:&p length:sizeof(p) atIndex:6];
    [encoder setBytes:shape length:sizeof(shape) atIndex:7];
    [encoder dispatchThreadgroups:MTLSizeMake((p.output_count+3U)/4U,Q36_EXPERTS_USED,1U) threadsPerThreadgroup:MTLSizeMake(64U,1U,1U)];return Q36_OK;
}

static q36_status encode_gpu_hit_command(q36_model * model,id<MTLComputeCommandEncoder> encoder,const q36_layer_view * view,
                                          id<MTLBuffer> normalized,id<MTLBuffer> gate,id<MTLBuffer> up,
                                          id<MTLBuffer> activation,id<MTLBuffer> down){
    q36_status status=encode_gpu_cached_selected(model,encoder,view->expert_gate,0U,false,normalized,gate);
    if(status==Q36_OK)status=encode_gpu_cached_selected(model,encoder,view->expert_up,1U,false,normalized,up);
    if(status==Q36_OK){[encoder setComputePipelineState:model->pipelines[24]];[encoder setBuffer:gate offset:0 atIndex:0];
        [encoder setBuffer:up offset:0 atIndex:1];[encoder setBuffer:activation offset:0 atIndex:2];uint32_t count=Q36_EXPERTS_USED*Q36_EXPERT_WIDTH;
        [encoder setBytes:&count length:sizeof(count) atIndex:3];[encoder dispatchThreads:MTLSizeMake(count,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
        status=encode_gpu_cached_selected(model,encoder,view->expert_down,2U,true,activation,down);}
    return status;
}

#ifdef Q36_DIRECT_CACHE_DIAGNOSTIC
q36_status q36_direct_cache_self_test(q36_model * model){
    if(model==NULL||model->execution_regime==Q36_EXECUTION_RESIDENT||model->expert_capacity==0U)return Q36_ERR_ARGUMENT;
    const uint32_t targets[3]={0U,model->expert_capacity/2U,model->expert_capacity-1U};
    const q36_tensor_info * gate_tensor=model->layers[0].expert_gate,*down_tensor=model->layers[0].expert_down;
    if(gate_tensor==NULL||down_tensor==NULL)return Q36_ERR_FORMAT;
    float * input=(float *)[model->scratch[1] contents],*activation=(float *)[model->scratch[17] contents];
    for(uint32_t i=0U;i<Q36_EMBED;++i)input[i]=((float)(i%31U)-15.0F)/64.0F;
    for(uint32_t i=0U;i<Q36_EXPERTS_USED*Q36_EXPERT_WIDTH;++i)activation[i]=((float)(i%23U)-11.0F)/32.0F;
    const size_t gate_bytes=Q36_EXPERTS_USED*Q36_EXPERT_WIDTH*sizeof(float);
    const size_t down_bytes=Q36_EXPERTS_USED*Q36_EMBED*sizeof(float);
    uint8_t * gate_reference=malloc(gate_bytes),*down_reference=malloc(down_bytes);
    if(gate_reference==NULL||down_reference==NULL){free(gate_reference);free(down_reference);return Q36_ERR_MEMORY;}
    q36_status status=Q36_OK;
    for(uint32_t test=0U;test<3U&&status==Q36_OK;++test){const uint32_t slot=targets[test];
        status=read_at(model->index.descriptor,model->index.data_offset+gate_tensor->relative_offset,
            [model->expert_prefix_cache[slot] contents],Q36_EXPERT_MATRIX_BYTES);
        if(status==Q36_OK)status=read_at(model->index.descriptor,model->index.data_offset+down_tensor->relative_offset,
            [model->expert_down_cache[slot] contents],Q36_EXPERT_MATRIX_BYTES);
        uint32_t * slots=(uint32_t *)[model->stream_route_slots contents];
        uint32_t * generations=(uint32_t *)[model->stream_route_generations contents];
        for(uint32_t choice=0U;choice<Q36_EXPERTS_USED;++choice){slots[choice]=slot;generations[choice]=test+1U;}
        ((uint32_t *)[model->gpu_expert_generations contents])[slot]=test+1U;
        id<MTLCommandBuffer> command=[model->queue commandBuffer];id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
        if(status==Q36_OK)status=encode_gpu_cached_selected(model,encoder,gate_tensor,0U,false,model->scratch[1],model->scratch[15]);
        if(status==Q36_OK)status=encode_gpu_cached_selected(model,encoder,down_tensor,2U,true,model->scratch[17],model->scratch[18]);
        if(status==Q36_OK)status=finish_command(command,encoder);else [encoder endEncoding];
        if(status==Q36_OK&&test==0U){memcpy(gate_reference,[model->scratch[15] contents],gate_bytes);memcpy(down_reference,[model->scratch[18] contents],down_bytes);}
        else if(status==Q36_OK&&(memcmp(gate_reference,[model->scratch[15] contents],gate_bytes)!=0||
            memcmp(down_reference,[model->scratch[18] contents],down_bytes)!=0))status=Q36_ERR_FORMAT;
    }
    free(gate_reference);free(down_reference);return status;
}
#endif

static q36_status encode_cached_expert_id(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                          const q36_tensor_info * tensor,uint32_t slot,uint32_t matrix,uint32_t token_count,
                                          bool route_input,id<MTLBuffer> input,id<MTLBuffer> counts,uint64_t counts_offset,
                                          id<MTLBuffer> ids,uint64_t ids_offset,id<MTLBuffer> output){
    if(tensor==NULL||tensor->type!=12U||tensor->dimension_count!=3U)return Q36_ERR_FORMAT;
    q36_expert_matmul_params p={(uint32_t)tensor->dimensions[0],(uint32_t)tensor->dimensions[1],token_count,
        row_bytes_for(12U,(uint32_t)tensor->dimensions[0]),Q36_EXPERT_MATRIX_BYTES,route_input?1U:0U};
    if(slot>=model->expert_capacity||matrix>2U)return Q36_ERR_RANGE;
    id<MTLBuffer> weights=matrix<2U?model->expert_prefix_cache[slot]:model->expert_down_cache[slot];
    const NSUInteger offset=matrix<2U?(NSUInteger)((uint64_t)matrix*Q36_EXPERT_MATRIX_BYTES):0U;
    [encoder setComputePipelineState:model->pipelines[56]];[encoder setBuffer:weights offset:offset atIndex:0];
    [encoder setBuffer:input offset:0 atIndex:1];[encoder setBuffer:counts offset:(NSUInteger)counts_offset atIndex:2];
    [encoder setBuffer:ids offset:(NSUInteger)ids_offset atIndex:3];[encoder setBuffer:output offset:0 atIndex:4];
    [encoder setBytes:&p length:sizeof(p) atIndex:5];[encoder setThreadgroupMemoryLength:8192U atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake((token_count+31U)/32U,(p.output_count+63U)/64U,1U)
        threadsPerThreadgroup:MTLSizeMake(128U,1U,1U)];return Q36_OK;
}

static void encode_vector(q36_model * model, id<MTLComputeCommandEncoder> encoder, int slot,
                          uint32_t count, uint32_t argument_index) {
    [encoder setComputePipelineState:model->pipelines[slot]];
    [encoder setBytes:&count length:sizeof(count) atIndex:argument_index];
    [encoder dispatchThreads:MTLSizeMake(count, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
}

static q36_status encode_streamed_decode_prefix(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                                 const q36_layer_view * view,uint32_t slot,uint32_t choice,
                                                 id<MTLBuffer> normalized,id<MTLBuffer> gate,id<MTLBuffer> up,
                                                 id<MTLBuffer> activation){
    const uint64_t hidden_offset=(uint64_t)choice*Q36_EXPERT_WIDTH*sizeof(float);
    q36_status status=encode_cached_matvec(model,encoder,view->expert_gate,slot,0U,normalized,0U,gate,hidden_offset);
    if(status==Q36_OK)status=encode_cached_matvec(model,encoder,view->expert_up,slot,1U,normalized,0U,up,hidden_offset);
    if(status==Q36_OK){[encoder setComputePipelineState:model->pipelines[24]];
        [encoder setBuffer:gate offset:(NSUInteger)hidden_offset atIndex:0];[encoder setBuffer:up offset:(NSUInteger)hidden_offset atIndex:1];
        [encoder setBuffer:activation offset:(NSUInteger)hidden_offset atIndex:2];uint32_t count=Q36_EXPERT_WIDTH;
        [encoder setBytes:&count length:sizeof(count) atIndex:3];[encoder dispatchThreads:MTLSizeMake(count,1U,1U)
            threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];}
    return status;
}

static q36_status encode_streamed_decode_down(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                               const q36_layer_view * view,uint32_t slot,uint32_t choice,
                                               id<MTLBuffer> activation,id<MTLBuffer> down){
    const uint64_t hidden_offset=(uint64_t)choice*Q36_EXPERT_WIDTH*sizeof(float);
    return encode_cached_matvec(model,encoder,view->expert_down,slot,2U,activation,hidden_offset,down,
        (uint64_t)choice*Q36_EMBED*sizeof(float));
}

static q36_status encode_streamed_prefill_expert(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                                  const q36_layer_view * view,uint32_t slot,uint32_t expert,
                                                  uint32_t token_count,id<MTLBuffer> normalized,id<MTLBuffer> counts,
                                                  id<MTLBuffer> ids,id<MTLBuffer> gate,id<MTLBuffer> up,
                                                  id<MTLBuffer> activation,id<MTLBuffer> down){
    const uint64_t count_offset=(uint64_t)expert*sizeof(uint32_t),ids_offset=(uint64_t)expert*token_count*sizeof(uint32_t);
    q36_status status=encode_cached_expert_id(model,encoder,view->expert_gate,slot,0U,token_count,false,normalized,counts,count_offset,ids,ids_offset,gate);
    if(status==Q36_OK)status=encode_cached_expert_id(model,encoder,view->expert_up,slot,1U,token_count,false,normalized,counts,count_offset,ids,ids_offset,up);
    if(status==Q36_OK){[encoder setComputePipelineState:model->pipelines[58]];[encoder setBuffer:gate offset:0 atIndex:0];
        [encoder setBuffer:up offset:0 atIndex:1];[encoder setBuffer:activation offset:0 atIndex:2];
        [encoder setBuffer:counts offset:(NSUInteger)count_offset atIndex:3];[encoder setBuffer:ids offset:(NSUInteger)ids_offset atIndex:4];
        uint32_t width=Q36_EXPERT_WIDTH;[encoder setBytes:&width length:sizeof(width) atIndex:5];
        [encoder dispatchThreads:MTLSizeMake((uint64_t)token_count*width,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
        status=encode_cached_expert_id(model,encoder,view->expert_down,slot,2U,token_count,true,activation,counts,count_offset,ids,ids_offset,down);}
    return status;
}

static q36_status encode_streamed_shared(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                          const q36_layer_view * view,uint32_t token_count,id<MTLBuffer> normalized){
    id<MTLBuffer> gate=model->stream_shared[0],up=model->stream_shared[1],activation=model->stream_shared[2];
    id<MTLBuffer> down=model->stream_shared[3],scalar=model->stream_shared[4];q36_status status=Q36_OK;
    if(token_count==1U){status=encode_matvec_tensor(model,encoder,view->shared_gate,normalized,gate);
        if(status==Q36_OK)status=encode_matvec_tensor(model,encoder,view->shared_up,normalized,up);
        if(status==Q36_OK){[encoder setBuffer:gate offset:0 atIndex:0];[encoder setBuffer:up offset:0 atIndex:1];[encoder setBuffer:activation offset:0 atIndex:2];
            encode_vector(model,encoder,24,Q36_EXPERT_WIDTH,3U);status=encode_matvec_tensor(model,encoder,view->shared_down,activation,down);}
        if(status==Q36_OK)status=encode_matvec_tensor(model,encoder,view->shared_input_gate,normalized,scalar);
    }else{status=encode_matmul_tensor(model,encoder,view->shared_gate,token_count,normalized,gate);
        if(status==Q36_OK)status=encode_matmul_tensor(model,encoder,view->shared_up,token_count,normalized,up);
        if(status==Q36_OK){uint32_t count=token_count*Q36_EXPERT_WIDTH;[encoder setComputePipelineState:model->pipelines[52]];
            [encoder setBuffer:gate offset:0 atIndex:0];[encoder setBuffer:up offset:0 atIndex:1];[encoder setBuffer:activation offset:0 atIndex:2];
            [encoder setBytes:&count length:sizeof(count) atIndex:3];[encoder dispatchThreads:MTLSizeMake(count,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
            status=encode_matmul_tensor(model,encoder,view->shared_down,token_count,activation,down);}
        if(status==Q36_OK)status=encode_matmul_tensor(model,encoder,view->shared_input_gate,token_count,normalized,scalar);}
    return status;
}

static q36_status forward_resident_depth0(q36_model * model, uint32_t token, uint32_t * next_token) {
    id<MTLBuffer> hidden = model->scratch[0];
    id<MTLBuffer> normalized = model->scratch[1];
    id<MTLBuffer> attention = model->scratch[2];
    id<MTLBuffer> qkv = model->scratch[3];
    id<MTLBuffer> aux = model->scratch[4];
    id<MTLBuffer> z = model->scratch[5];
    id<MTLBuffer> value = model->scratch[6];
    id<MTLBuffer> key = model->scratch[7];
    id<MTLBuffer> query = model->scratch[8];
    id<MTLBuffer> attention_scores = model->scratch[9];
    id<MTLBuffer> beta = model->scratch[10];
    id<MTLBuffer> alpha = model->scratch[11];
    id<MTLBuffer> logits_router = model->scratch[12];
    id<MTLBuffer> selected = model->scratch[13];
    id<MTLBuffer> expert_weights = model->scratch[14];
    id<MTLBuffer> gate = model->scratch[15];
    id<MTLBuffer> up = model->scratch[16];
    id<MTLBuffer> activation = model->scratch[17];
    id<MTLBuffer> down = model->scratch[18];
    id<MTLBuffer> moe = model->scratch[19];
    id<MTLBuffer> scalar = model->scratch[20];
    id<MTLBuffer> logits = model->scratch[21];
    id<MTLBuffer> buffers[] = { hidden, normalized, attention, qkv, aux, z, value, key, query, attention_scores,
        beta, alpha, logits_router,
        selected, expert_weights, gate, up, activation, down, moe, scalar, logits };
    for (size_t i = 0U; i < sizeof(buffers) / sizeof(buffers[0]); ++i) if (buffers[i] == nil) return Q36_ERR_MEMORY;
    id<MTLCommandBuffer> command = [model->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    q36_status status = Q36_OK;
    if(model->execution_regime==Q36_EXECUTION_CONSTRAINED)atomic_store(&model->stream_command_failed,false);
    uint32_t prior_pins[Q36_EXPERTS_USED]={0U},prior_pin_count=0U;
    const q36_tensor_info * embedding_tensor = model->embedding;
    if (embedding_tensor == NULL) status = Q36_ERR_FORMAT;
    if (status == Q36_OK) {
        const uint64_t item = (uint64_t) (embedding_tensor - model->index.tensors);
        [encoder setComputePipelineState:model->pipelines[15]];
        [encoder setBuffer:model->resident[item] offset:0 atIndex:0];
        [encoder setBuffer:hidden offset:0 atIndex:1];
        [encoder setBytes:&token length:sizeof(token) atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(Q36_EMBED, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
    }
    for (uint32_t layer = 0U; status == Q36_OK && layer < Q36_LAYERS; ++layer) {
        const q36_layer_view * view=&model->layers[layer];
        const q36_tensor_info * norm = view->attn_norm;
        if (norm == NULL) { status = Q36_ERR_FORMAT; break; }
        uint32_t count = Q36_EMBED;
        if (layer == 0U) {
            const uint64_t norm_item = (uint64_t) (norm - model->index.tensors);
            [encoder setComputePipelineState:model->pipelines[16]];
            [encoder setBuffer:hidden offset:0 atIndex:0];
            [encoder setBuffer:model->resident[norm_item] offset:0 atIndex:1];
            [encoder setBuffer:normalized offset:0 atIndex:2];
            [encoder setBytes:&count length:sizeof(count) atIndex:3];
            [encoder setThreadgroupMemoryLength:256U * sizeof(float) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(1U, 1U, 1U)
                    threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
        }
        if ((layer + 1U) % 4U == 0U) {
            status = encode_matvec_tensor(model, encoder, view->q, normalized, qkv);
            if (status == Q36_OK) status = encode_matvec_tensor(model, encoder, view->v, normalized, value);
            if (status == Q36_OK) status = encode_matvec_tensor(model, encoder, view->k, normalized, key);
            const q36_tensor_info * k_norm = view->k_norm;
            const q36_tensor_info * q_norm = view->q_norm;
            if (k_norm == NULL || q_norm == NULL) { status = Q36_ERR_FORMAT; break; }
            const uint64_t k_norm_item = (uint64_t) (k_norm - model->index.tensors);
            const uint64_t q_norm_item = (uint64_t) (q_norm - model->index.tensors);
            const uint32_t attention_range[4] = { model->position, model->context_capacity, model->rope_position, 0U };
            [encoder setComputePipelineState:model->pipelines[28]];
            [encoder setBuffer:key offset:0 atIndex:0]; [encoder setBuffer:value offset:0 atIndex:1];
            [encoder setBuffer:model->resident[k_norm_item] offset:0 atIndex:2];
            [encoder setBuffer:model->key_cache[layer] offset:0 atIndex:3]; [encoder setBuffer:model->value_cache[layer] offset:0 atIndex:4];
            [encoder setBytes:attention_range length:sizeof(attention_range) atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake(2U, 1U, 1U)
                      threadsPerThreadgroup:MTLSizeMake(32U, 1U, 1U)];
            [encoder setComputePipelineState:model->pipelines[29]];
            [encoder setBuffer:qkv offset:0 atIndex:0]; [encoder setBuffer:model->resident[q_norm_item] offset:0 atIndex:1];
            [encoder setBuffer:query offset:0 atIndex:2]; [encoder setBytes:&model->rope_position length:sizeof(model->rope_position) atIndex:3];
            [encoder setThreadgroupMemoryLength:8U * sizeof(float) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(16U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
            [encoder setComputePipelineState:model->pipelines[30]];
            [encoder setBuffer:query offset:0 atIndex:0]; [encoder setBuffer:model->key_cache[layer] offset:0 atIndex:1];
            [encoder setBuffer:attention_scores offset:0 atIndex:2];
            [encoder setBytes:attention_range length:sizeof(attention_range) atIndex:3];
            [encoder setThreadgroupMemoryLength:8U * sizeof(float) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(model->position + 1U, 16U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
            [encoder setComputePipelineState:model->pipelines[31]];
            [encoder setBuffer:attention_scores offset:0 atIndex:0];
            [encoder setBytes:attention_range length:sizeof(attention_range) atIndex:1];
            [encoder setThreadgroupMemoryLength:8U * sizeof(float) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(16U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
            /* Make in-place softmax writes visible before value accumulation reads them. */
            [encoder endEncoding];
            encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:model->pipelines[32]];
            [encoder setBuffer:qkv offset:0 atIndex:0]; [encoder setBuffer:model->value_cache[layer] offset:0 atIndex:1];
            [encoder setBuffer:attention_scores offset:0 atIndex:2]; [encoder setBuffer:z offset:0 atIndex:3];
            [encoder setBytes:attention_range length:sizeof(attention_range) atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(16U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
            if (status == Q36_OK) status = encode_matvec_tensor(model, encoder, view->attn_output, z, attention);
        } else {
            status = encode_matvec_tensor(model, encoder, view->qkv, normalized, qkv);
            if (status == Q36_OK) status = encode_matvec_tensor(model, encoder, view->attn_gate, normalized, z);
            if (status == Q36_OK) status = encode_matvec_tensor(model, encoder, view->beta, normalized, beta);
            if (status == Q36_OK) status = encode_matvec_tensor(model, encoder, view->alpha, normalized, alpha);
            const q36_tensor_info * conv = view->conv;
            if (conv == NULL) { status = Q36_ERR_FORMAT; break; }
            const uint64_t conv_item = (uint64_t) (conv - model->index.tensors);
            [encoder setComputePipelineState:model->pipelines[19]];
            [encoder setBuffer:qkv offset:0 atIndex:0]; [encoder setBuffer:model->resident[conv_item] offset:0 atIndex:1];
            [encoder setBuffer:aux offset:0 atIndex:2]; [encoder setBuffer:model->conv_state[layer] offset:0 atIndex:3];
            [encoder dispatchThreads:MTLSizeMake(Q36_QKV_WIDTH, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
            const q36_tensor_info * dt = view->dt;
            const q36_tensor_info * a = view->a;
            if (dt == NULL || a == NULL) { status = Q36_ERR_FORMAT; break; }
            const uint64_t dt_item = (uint64_t) (dt - model->index.tensors);
            const uint64_t a_item = (uint64_t) (a - model->index.tensors);
            [encoder setComputePipelineState:model->pipelines[20]];
            [encoder setBuffer:aux offset:0 atIndex:0]; [encoder setBuffer:beta offset:0 atIndex:1];
            [encoder setBuffer:alpha offset:0 atIndex:2]; [encoder setBuffer:model->resident[dt_item] offset:0 atIndex:3];
            [encoder setBuffer:model->resident[a_item] offset:0 atIndex:4]; [encoder setBuffer:model->gdn_state[layer] offset:0 atIndex:5];
            [encoder setBuffer:attention offset:0 atIndex:6];
            [encoder setBytes:&model->position length:sizeof(model->position) atIndex:7];
            [encoder dispatchThreadgroups:MTLSizeMake(32U, 32U, 1U) threadsPerThreadgroup:MTLSizeMake(32U, 4U, 1U)];
            const q36_tensor_info * ssm_norm = view->ssm_norm;
            if (ssm_norm == NULL) { status = Q36_ERR_FORMAT; break; }
            const uint64_t ssm_item = (uint64_t) (ssm_norm - model->index.tensors);
            [encoder setComputePipelineState:model->pipelines[21]];
            [encoder setBuffer:attention offset:0 atIndex:0]; [encoder setBuffer:model->resident[ssm_item] offset:0 atIndex:1];
            [encoder setBuffer:z offset:0 atIndex:2]; [encoder setBuffer:aux offset:0 atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(32U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(32U, 1U, 1U)];
            if (status == Q36_OK) status = encode_matvec_tensor(model, encoder, view->ssm_output, aux, attention);
        }
        [encoder setBuffer:hidden offset:0 atIndex:0]; [encoder setBuffer:attention offset:0 atIndex:1];
        encode_vector(model, encoder, 17, Q36_EMBED, 2U);
        norm = view->post_norm;
        if (norm == NULL) { status = Q36_ERR_FORMAT; break; }
        const uint64_t post_item = (uint64_t) (norm - model->index.tensors);
        [encoder setComputePipelineState:model->pipelines[16]];
        [encoder setBuffer:hidden offset:0 atIndex:0]; [encoder setBuffer:model->resident[post_item] offset:0 atIndex:1];
        [encoder setBuffer:normalized offset:0 atIndex:2]; [encoder setBytes:&count length:sizeof(count) atIndex:3];
        [encoder setThreadgroupMemoryLength:256U * sizeof(float) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
        status = encode_matvec_tensor(model, encoder, view->router, normalized, logits_router);
        [encoder setComputePipelineState:model->pipelines[22]];
        [encoder setBuffer:logits_router offset:0 atIndex:0]; [encoder setBuffer:selected offset:0 atIndex:1];
        [encoder setBuffer:expert_weights offset:0 atIndex:2];
        [encoder setThreadgroupMemoryLength:Q36_EXPERTS * sizeof(uint32_t) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(1U, 1U, 1U)
                    threadsPerThreadgroup:MTLSizeMake(Q36_EXPERTS, 1U, 1U)];
        if(model->execution_regime==Q36_EXECUTION_CONSTRAINED)encode_resolve_cached_routes(model,encoder,layer,selected);
        if(model->execution_regime==Q36_EXECUTION_RESIDENT){
            status=encode_expert_tensor(model,encoder,view->expert_gate,false,selected,normalized,gate);
            if(status==Q36_OK)status=encode_expert_tensor(model,encoder,view->expert_up,false,selected,normalized,up);
            [encoder setBuffer:gate offset:0 atIndex:0];[encoder setBuffer:up offset:0 atIndex:1];[encoder setBuffer:activation offset:0 atIndex:2];
            encode_vector(model,encoder,24,Q36_EXPERTS_USED*Q36_EXPERT_WIDTH,3U);
            if(status==Q36_OK)status=encode_expert_tensor(model,encoder,view->expert_down,true,selected,activation,down);
            if(status==Q36_OK)status=encode_matvec_tensor(model,encoder,view->shared_gate,normalized,gate);
            if(status==Q36_OK)status=encode_matvec_tensor(model,encoder,view->shared_up,normalized,up);
            [encoder setBuffer:gate offset:0 atIndex:0];[encoder setBuffer:up offset:0 atIndex:1];
            [encoder setBuffer:activation offset:0 atIndex:2];
            encode_vector(model,encoder,24,Q36_EXPERT_WIDTH,3U);
            if(status==Q36_OK)status=encode_matvec_tensor(model,encoder,view->shared_down,activation,moe);
            if(status==Q36_OK)status=encode_matvec_tensor(model,encoder,view->shared_input_gate,normalized,scalar);
        }else{
            [encoder endEncoding];[command commit];id<MTLCommandBuffer> route_command=command;
            command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
            status=encode_gpu_hit_command(model,encoder,view,normalized,gate,up,activation,down);
            if(status==Q36_OK)status=encode_streamed_shared(model,encoder,view,1U,normalized);
            [encoder endEncoding];[command addCompletedHandler:^(id<MTLCommandBuffer> completed){
                if([completed status]!=MTLCommandBufferStatusCompleted)atomic_store(&model->stream_command_failed,true);}];
            [command commit];command=nil;encoder=nil;
            [route_command waitUntilCompleted];
            if([route_command status]!=MTLCommandBufferStatusCompleted||atomic_load(&model->stream_command_failed))status=Q36_ERR_IO;
            if(prior_pin_count!=0U){unpin_experts(model,prior_pins,prior_pin_count);prior_pin_count=0U;}
            const uint32_t * choices=(const uint32_t *)[selected contents];uint32_t slots[Q36_EXPERTS_USED]={0U};bool ready[Q36_EXPERTS_USED]={false};
            const uint32_t * resolved_slots=(const uint32_t *)[model->stream_route_slots contents];
            const uint32_t * resolved_generations=(const uint32_t *)[model->stream_route_generations contents];
            const uint32_t * misses=(const uint32_t *)[model->stream_route_misses contents];
            uint32_t submitted=0U;if(status==Q36_OK)status=start_resolved_expert_loads(model,layer,choices,resolved_slots,resolved_generations,misses,
                slots,ready,&submitted);
            if(status==Q36_OK){memcpy(prior_pins,slots,sizeof(slots));prior_pin_count=Q36_EXPERTS_USED;
                for(uint32_t choice=0U;choice<Q36_EXPERTS_USED;++choice)if(ready[choice]&&slots[choice]!=resolved_slots[choice])status=Q36_ERR_IO;}
            uint32_t completed_misses=0U;while(completed_misses<submitted){uint32_t job_index=UINT32_MAX,phase=0U;
                const q36_status loaded_status=wait_loaded_phase(model,true,&job_index,&phase);
                const q36_load_job * loaded=job_index<model->loader_job_count?&model->loader_jobs[job_index]:NULL;uint32_t choice=0U;
                while(loaded!=NULL&&choice<Q36_EXPERTS_USED&&choices[choice]!=loaded->expert)++choice;
                if(phase==Q36_PHASE_COMBINED||phase==Q36_PHASE_DOWN)++completed_misses;
                if(status==Q36_OK&&atomic_load(&model->cancelled))status=Q36_ERR_CANCELLED;
                if(status==Q36_OK&&loaded_status!=Q36_OK)status=loaded_status;
                if(status==Q36_OK&&(loaded==NULL||choice==Q36_EXPERTS_USED))status=Q36_ERR_FORMAT;
                if(status==Q36_OK){status=begin_loaded_phase_command(model,job_index,phase,&command,&encoder);
                    if(status==Q36_OK){if((phase&Q36_PHASE_PREFIX)!=0U)
                            status=encode_streamed_decode_prefix(model,encoder,view,loaded->slot,choice,normalized,gate,up,activation);
                        if(status==Q36_OK&&(phase&Q36_PHASE_DOWN)!=0U)
                            status=encode_streamed_decode_down(model,encoder,view,loaded->slot,choice,activation,down);
                        [encoder endEncoding];[command commit];command=nil;encoder=nil;}
                    else release_loaded_phase(model,job_index,phase);}
                else if(loaded!=NULL)release_loaded_phase(model,job_index,phase);}
            if(status!=Q36_OK){command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
                (void)finish_command(command,encoder);unpin_experts(model,prior_pins,prior_pin_count);prior_pin_count=0U;return status;}
            if(status==Q36_OK){command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
                const q36_tensor_info * next_norm=layer+1U<Q36_LAYERS?
                    model->layers[layer+1U].attn_norm:model->output_norm;
                if(next_norm==NULL)status=Q36_ERR_FORMAT;
                if(status==Q36_OK){const uint64_t next_item=(uint64_t)(next_norm-model->index.tensors);
                    [encoder setComputePipelineState:model->pipelines[61]];
                    [encoder setBuffer:hidden offset:0 atIndex:0];[encoder setBuffer:down offset:0 atIndex:1];
                    [encoder setBuffer:expert_weights offset:0 atIndex:2];
                    [encoder setBuffer:model->stream_shared[3] offset:0 atIndex:3];
                    [encoder setBuffer:model->stream_shared[4] offset:0 atIndex:4];
                    [encoder setBuffer:model->resident[next_item] offset:0 atIndex:5];
                    [encoder setBuffer:normalized offset:0 atIndex:6];
                    [encoder setThreadgroupMemoryLength:256U*sizeof(float) atIndex:0];
                    [encoder dispatchThreadgroups:MTLSizeMake(1U,1U,1U)
                            threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];}}
        }
        if(model->execution_regime==Q36_EXECUTION_RESIDENT){
            [encoder endEncoding];
            encoder=[command computeCommandEncoder];
            const q36_tensor_info * next_norm=layer+1U<Q36_LAYERS?
                model->layers[layer+1U].attn_norm:model->output_norm;
            if(next_norm==NULL)status=Q36_ERR_FORMAT;
            if(status==Q36_OK){const uint64_t next_item=(uint64_t)(next_norm-model->index.tensors);
                [encoder setComputePipelineState:model->pipelines[61]];
                [encoder setBuffer:hidden offset:0 atIndex:0];[encoder setBuffer:down offset:0 atIndex:1];
                [encoder setBuffer:expert_weights offset:0 atIndex:2];
                [encoder setBuffer:moe offset:0 atIndex:3];
                [encoder setBuffer:scalar offset:0 atIndex:4];
                [encoder setBuffer:model->resident[next_item] offset:0 atIndex:5];
                [encoder setBuffer:normalized offset:0 atIndex:6];
                [encoder setThreadgroupMemoryLength:256U*sizeof(float) atIndex:0];
                [encoder dispatchThreadgroups:MTLSizeMake(1U,1U,1U)
                        threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];}}
        if(model->execution_regime==Q36_EXECUTION_CONSTRAINED&&atomic_load(&model->cancelled)){status=finish_command(command,encoder);command=nil;encoder=nil;
            if(prior_pin_count!=0U)unpin_experts(model,prior_pins,prior_pin_count);return status==Q36_OK?Q36_ERR_CANCELLED:status;}
    }
    const q36_tensor_info * final_norm = model->output_norm;
    if (status == Q36_OK && final_norm != NULL) {
        status = encode_matvec_tensor(model, encoder, model->output, normalized, logits);
    }
    [encoder endEncoding];
    if (status == Q36_OK) {
        [command commit]; [command waitUntilCompleted];
        if ([command status] != MTLCommandBufferStatusCompleted||atomic_load(&model->stream_command_failed)) status = Q36_ERR_IO;
    }
    if(prior_pin_count!=0U)unpin_experts(model,prior_pins,prior_pin_count);
    if (status == Q36_OK) {
        if (next_token != NULL) {
            const float * values = [logits contents];
            uint32_t best = 0U;
            for (uint32_t i = 1U; i < Q36_VOCAB; ++i) if (values[i] > values[best]) best = i;
            *next_token = best;
        }
        model->position += 1U;
        model->rope_position += 1U;
        model->current_logits = logits;
    }
    return status;
}

static void rms_norm(const float * input, const float * weight, float * output, uint32_t count) {
    double sum = 0.0;
    for (uint32_t i = 0U; i < count; ++i) sum += (double) input[i] * input[i];
    const float scale = 1.0f / sqrtf((float) (sum / count) + 1.0e-6f);
    for (uint32_t i = 0U; i < count; ++i) output[i] = input[i] * scale * weight[i];
}

static float sigmoidf_stable(float value) {
    if (value >= 0.0f) return 1.0f / (1.0f + expf(-value));
    const float exponential = expf(value);
    return exponential / (1.0f + exponential);
}

static float siluf(float value) {
    return value * sigmoidf_stable(value);
}

static void top8_softmax(const float * logits, uint32_t * indices, float * weights) {
    float maximum = logits[0];
    for (uint32_t i = 1U; i < Q36_EXPERTS; ++i) if (logits[i] > maximum) maximum = logits[i];
    float probability[Q36_EXPERTS];
    float total = 0.0f;
    for (uint32_t i = 0U; i < Q36_EXPERTS; ++i) {
        probability[i] = expf(logits[i] - maximum);
        total += probability[i];
    }
    for (uint32_t k = 0U; k < Q36_EXPERTS_USED; ++k) {
        uint32_t best = 0U;
        for (uint32_t i = 1U; i < Q36_EXPERTS; ++i) if (probability[i] > probability[best]) best = i;
        indices[k] = best;
        weights[k] = probability[best] / total;
        probability[best] = -1.0f;
    }
    float selected_total = 0.0f;
    for (uint32_t k = 0U; k < Q36_EXPERTS_USED; ++k) selected_total += weights[k];
    for (uint32_t k = 0U; k < Q36_EXPERTS_USED; ++k) weights[k] /= selected_total;
}

static q36_status embedding(q36_model * model, uint32_t token, float * output) {
    const q36_tensor_info * tensor = require_tensor(model, "token_embd.weight");
    if (tensor == NULL || tensor->type != 12U || token >= Q36_VOCAB) return Q36_ERR_ARGUMENT;
    const size_t row_bytes = Q36_EMBED / 256U * sizeof(q36_block_q4_k);
    q36_block_q4_k blocks[Q36_EMBED / 256U];
    q36_status status = read_at(model->index.descriptor,
                                model->index.data_offset + tensor->relative_offset + (uint64_t) token * row_bytes,
                                blocks, row_bytes);
    if (status == Q36_OK) dequantize_q4_row(blocks, output, Q36_EMBED);
    return status;
}

static q36_status layer_attention_depth0(q36_model * model, uint32_t layer, const float * input, float * output) {
    char name[96];
    float *q = (float *)[model->prefill[B_QKV] contents];
    float *k = (float *)[model->prefill[B_KEY] contents];
    float *v = (float *)[model->prefill[B_VALUE] contents];
    float *combined = (float *)[model->prefill[B_AUX] contents];
    (void) snprintf(name, sizeof(name), "blk.%u.attn_q.weight", layer);
    q36_status status = matvec(model, name, input, q);
    (void) snprintf(name, sizeof(name), "blk.%u.attn_k.weight", layer);
    if (status == Q36_OK) status = matvec(model, name, input, k);
    (void) snprintf(name, sizeof(name), "blk.%u.attn_v.weight", layer);
    if (status == Q36_OK) status = matvec(model, name, input, v);
    if (status == Q36_OK) {
        for (uint32_t head = 0U; head < 16U; ++head) {
            const uint32_t kv_head = head / 8U;
            for (uint32_t element = 0U; element < 256U; ++element) {
                combined[head * 256U + element] = v[kv_head * 256U + element]
                    * sigmoidf_stable(q[head * 512U + 256U + element]);
            }
        }
        (void) snprintf(name, sizeof(name), "blk.%u.attn_output.weight", layer);
        status = matvec(model, name, combined, output);
    }
    return status;
}

static q36_status layer_gdn_depth0(q36_model * model, uint32_t layer, const float * input, float * output) {
    char name[96];
    float *qkv = (float *)[model->prefill[B_QKV] contents];
    float *z = (float *)[model->prefill[B_Z] contents];
    float *conv = (float *)[model->prefill[B_AUX] contents];
    float *attention = (float *)[model->prefill[B_ATTN] contents];
    float *normalized = (float *)[model->prefill[B_NORM] contents];
    float beta[32];
    float alpha[32];
    float conv_weights[4U * Q36_QKV_WIDTH];
    float norm_weight[128];
    (void) snprintf(name, sizeof(name), "blk.%u.attn_qkv.weight", layer);
    q36_status status = matvec(model, name, input, qkv);
    (void) snprintf(name, sizeof(name), "blk.%u.attn_gate.weight", layer);
    if (status == Q36_OK) status = matvec(model, name, input, z);
    (void) snprintf(name, sizeof(name), "blk.%u.ssm_beta.weight", layer);
    if (status == Q36_OK) status = matvec(model, name, input, beta);
    (void) snprintf(name, sizeof(name), "blk.%u.ssm_alpha.weight", layer);
    if (status == Q36_OK) status = matvec(model, name, input, alpha);
    (void) snprintf(name, sizeof(name), "blk.%u.ssm_conv1d.weight", layer);
    if (status == Q36_OK) status = read_f32(model, name, conv_weights, 4U * Q36_QKV_WIDTH);
    if (status == Q36_OK) {
        for (uint32_t i = 0U; i < Q36_QKV_WIDTH; ++i) conv[i] = siluf(qkv[i] * conv_weights[i * 4U + 3U]);
        for (uint32_t head = 0U; head < 16U; ++head) {
            double qsum = 0.0;
            double ksum = 0.0;
            for (uint32_t i = 0U; i < 128U; ++i) {
                qsum += (double) conv[head * 128U + i] * conv[head * 128U + i];
                ksum += (double) conv[2048U + head * 128U + i] * conv[2048U + head * 128U + i];
            }
            const float qscale = 1.0f / sqrtf((float) qsum + 1.0e-6f);
            const float kscale = 1.0f / sqrtf((float) ksum + 1.0e-6f);
            for (uint32_t i = 0U; i < 128U; ++i) {
                conv[head * 128U + i] *= qscale;
                conv[2048U + head * 128U + i] *= kscale;
            }
        }
        for (uint32_t head = 0U; head < 32U; ++head) {
            const uint32_t key_head = head % 16U;
            float dot = 0.0f;
            for (uint32_t i = 0U; i < 128U; ++i) dot += conv[key_head * 128U + i] * conv[2048U + key_head * 128U + i];
            const float factor = sigmoidf_stable(beta[head]) * dot / sqrtf(128.0f);
            for (uint32_t i = 0U; i < 128U; ++i) attention[head * 128U + i] = conv[4096U + head * 128U + i] * factor;
        }
        (void) snprintf(name, sizeof(name), "blk.%u.ssm_norm.weight", layer);
        status = read_f32(model, name, norm_weight, 128U);
    }
    if (status == Q36_OK) {
        for (uint32_t head = 0U; head < 32U; ++head) {
            rms_norm(attention + head * 128U, norm_weight, normalized + head * 128U, 128U);
            for (uint32_t i = 0U; i < 128U; ++i) normalized[head * 128U + i] *= siluf(z[head * 128U + i]);
        }
        (void) snprintf(name, sizeof(name), "blk.%u.ssm_out.weight", layer);
        status = matvec(model, name, normalized, output);
    }
    return status;
}

static q36_status layer_moe(q36_model * model, uint32_t layer, const float * input, float * output) {
    char name[96];
    float logits[Q36_EXPERTS];
    uint32_t selected[Q36_EXPERTS_USED];
    float weights[Q36_EXPERTS_USED];
    float gate[Q36_EXPERT_WIDTH];
    float up[Q36_EXPERT_WIDTH];
    float activation[Q36_EXPERT_WIDTH];
    float down[Q36_EMBED];
    float shared_gate[1];
    float shared[Q36_EMBED];
    (void) memset(output, 0, Q36_EMBED * sizeof(float));
    (void) snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp.weight", layer);
    q36_status status = matvec(model, name, input, logits);
    if (status != Q36_OK) return status;
    top8_softmax(logits, selected, weights);
    for (uint32_t choice = 0U; choice < Q36_EXPERTS_USED; ++choice) {
        (void) snprintf(name, sizeof(name), "blk.%u.ffn_gate_exps.weight", layer);
        status = expert_matvec(model, name, selected[choice], input, gate);
        (void) snprintf(name, sizeof(name), "blk.%u.ffn_up_exps.weight", layer);
        if (status == Q36_OK) status = expert_matvec(model, name, selected[choice], input, up);
        for (uint32_t i = 0U; status == Q36_OK && i < Q36_EXPERT_WIDTH; ++i) activation[i] = siluf(gate[i]) * up[i];
        (void) snprintf(name, sizeof(name), "blk.%u.ffn_down_exps.weight", layer);
        if (status == Q36_OK) status = expert_matvec(model, name, selected[choice], activation, down);
        if (status != Q36_OK) return status;
        for (uint32_t i = 0U; i < Q36_EMBED; ++i) output[i] += weights[choice] * down[i];
    }
    (void) snprintf(name, sizeof(name), "blk.%u.ffn_gate_shexp.weight", layer);
    status = matvec(model, name, input, gate);
    (void) snprintf(name, sizeof(name), "blk.%u.ffn_up_shexp.weight", layer);
    if (status == Q36_OK) status = matvec(model, name, input, up);
    for (uint32_t i = 0U; status == Q36_OK && i < Q36_EXPERT_WIDTH; ++i) activation[i] = siluf(gate[i]) * up[i];
    (void) snprintf(name, sizeof(name), "blk.%u.ffn_down_shexp.weight", layer);
    if (status == Q36_OK) status = matvec(model, name, activation, shared);
    (void) snprintf(name, sizeof(name), "blk.%u.ffn_gate_inp_shexp.weight", layer);
    if (status == Q36_OK) status = matvec(model, name, input, shared_gate);
    if (status == Q36_OK) {
        const float multiplier = sigmoidf_stable(shared_gate[0]);
        for (uint32_t i = 0U; i < Q36_EMBED; ++i) output[i] += multiplier * shared[i];
    }
    return status;
}

static q36_status finish_command(id<MTLCommandBuffer> command, id<MTLComputeCommandEncoder> encoder) {
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if([command status]!=MTLCommandBufferStatusCompleted){
        NSError * error=[command error];
        (void)fprintf(stderr,"q36: Metal command failed: %s\n",error==nil?"unknown":[[error description] UTF8String]);
        return Q36_ERR_IO;
    }
    return Q36_OK;
}

static q36_status encode_batch_rms_tensor(q36_model * model,id<MTLComputeCommandEncoder> encoder,
                                          const q36_tensor_info * tensor,uint32_t token_count,uint32_t width,
                                          id<MTLBuffer> input,id<MTLBuffer> output){
    if(tensor==NULL||tensor->type!=0U||tensor->byte_count!=(uint64_t)width*sizeof(float))return Q36_ERR_FORMAT;
    const uint64_t item=(uint64_t)(tensor-model->index.tensors);
    [encoder setComputePipelineState:model->pipelines[41]];[encoder setBuffer:input offset:0 atIndex:0];
    [encoder setBuffer:model->resident[item] offset:0 atIndex:1];[encoder setBuffer:output offset:0 atIndex:2];
    [encoder setBytes:&width length:sizeof(width) atIndex:3];[encoder setThreadgroupMemoryLength:8U*sizeof(float) atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(token_count,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];return Q36_OK;
}

static q36_status validate_expert_matrix(const q36_tensor_info * tensor){
    return tensor!=NULL&&tensor->type==12U&&tensor->dimension_count==3U&&tensor->dimensions[2]==Q36_EXPERTS&&
        tensor->dimensions[0]<=UINT32_MAX&&tensor->dimensions[1]<=UINT32_MAX&&tensor->byte_count%Q36_EXPERTS==0U
        ?Q36_OK:Q36_ERR_FORMAT;
}

static q36_status encode_expert_matmul_id(q36_model * model, id<MTLComputeCommandEncoder> encoder,
                                          const q36_tensor_info * tensor, uint32_t token_count, bool route_input,
                                          id<MTLBuffer> input, id<MTLBuffer> counts, id<MTLBuffer> ids,
                                          id<MTLBuffer> output) {
    const uint64_t item=(uint64_t)(tensor-model->index.tensors), stride=tensor->byte_count/Q36_EXPERTS;
    if(tensor->type!=12U||tensor->dimension_count!=3U||stride>UINT32_MAX||tensor->dimensions[0]>UINT32_MAX||tensor->dimensions[1]>UINT32_MAX)return Q36_ERR_FORMAT;
    q36_expert_matmul_params p={(uint32_t)tensor->dimensions[0],(uint32_t)tensor->dimensions[1],token_count,
        row_bytes_for(tensor->type,(uint32_t)tensor->dimensions[0]),(uint32_t)stride,route_input?1U:0U};
    [encoder setComputePipelineState:model->pipelines[56]];[encoder setBuffer:model->resident[item] offset:0 atIndex:0];
    [encoder setBuffer:input offset:0 atIndex:1];[encoder setBuffer:counts offset:0 atIndex:2];[encoder setBuffer:ids offset:0 atIndex:3];
    [encoder setBuffer:output offset:0 atIndex:4];[encoder setBytes:&p length:sizeof(p) atIndex:5];[encoder setThreadgroupMemoryLength:8192U atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake((token_count+31U)/32U,(p.output_count+63U)/64U,Q36_EXPERTS)
              threadsPerThreadgroup:MTLSizeMake(128U,1U,1U)];return Q36_OK;
}

static q36_status q36_model_open_impl(const char *path, const char *metal_source_path,
                                      bool artifact_is_trusted, uint64_t budget_bytes,
                                      uint32_t context_capacity, q36_vision_mode_t vision_mode,
                                      q36_model **result) {
    if (path == NULL || result == NULL) {
        return Q36_ERR_ARGUMENT;
    }
    *result = NULL;
    q36_model * model = calloc(1U, sizeof(*model));
    if (model == NULL) return Q36_ERR_MEMORY;
    vm_statistics64_data_t initial_vm={0};uint32_t initial_page_size=0U;
    if(vm_snapshot(&initial_vm,&initial_page_size)){
        model->initial_swapins=initial_vm.swapins;model->initial_swapouts=initial_vm.swapouts;
        model->initial_pageouts=initial_vm.pageouts;model->initial_throttled=initial_vm.throttled_count;
    }
    model->index.descriptor = -1;
    model->device = MTLCreateSystemDefaultDevice();
    if (model->device == nil) { q36_model_close(model); return Q36_ERR_IO; }
    q36_diagnostic_t diagnostic = {0};
    const q36_status_t plan_status = resource_plan_build(model->device, budget_bytes,
        context_capacity, vision_mode, &model->resource_plan, &diagnostic);
    if (plan_status != Q36_STATUS_OK) {
        q36_model_close(model);
        return plan_status == Q36_STATUS_INVALID_ARGUMENT ? Q36_ERR_ARGUMENT : Q36_ERR_MEMORY;
    }
    model->budget_bytes = budget_bytes;
    model->requested_context_capacity = context_capacity;
    model->context_capacity = model->resource_plan.effective_context_tokens;
    model->execution_regime = model->resource_plan.execution_regime;
    model->expert_capacity = model->resource_plan.routed_expert_slots;
    model->ledger_limit = budget_bytes - Q36_OPAQUE_RUNTIME_RESERVE_BYTES;
    model->ledger_bytes = sizeof(*model) + sizeof(q36_model_t) + sizeof(q36_sequence_t) +
        sizeof(q36_tokenizer) + (uint64_t)Q36_TOKENIZER_NODE_CAPACITY *
            (sizeof(q36_bpe_node) + sizeof(uint32_t)) +
        Q36_SEQUENCE_OPERATION_WORKSPACE_BYTES;
    if (vision_mode == Q36_VISION_ENABLED &&
        (!ledger_add(model, Q36_VISION_HOST_BYTES) ||
         !ledger_add(model, Q36_PROJECTOR_RESIDENT_BYTES) ||
         !ledger_add(model, Q36_VISION_WORKSPACE_BYTES))) {
        q36_model_close(model); return Q36_ERR_MEMORY;
    }
    q36_status status = q36_gguf_open(path, &model->index);
    if (status != Q36_OK || model->index.file_size != 20419565568ULL || model->index.tensor_count != 733U) {
        q36_model_close(model); return status == Q36_OK ? Q36_ERR_FORMAT : status;
    }
    model->queue = [model->device newCommandQueue];
    if (model->queue == nil) {
        (void)fprintf(stderr,"q36: Metal device or command queue unavailable\n");
        q36_model_close(model); return Q36_ERR_IO;
    }
    if (!ledger_add(model, Q36_LANGUAGE_GGUF_HOST_BYTES)) {
        q36_model_close(model); return Q36_ERR_MEMORY;
    }
    if (!artifact_is_trusted) {
        uint8_t digest[32];
        status = q36_sha256_fd(model->index.descriptor, digest);
        if (status != Q36_OK || memcmp(digest, q36_artifact_sha256, sizeof(digest)) != 0) {
            q36_model_close(model); return status == Q36_OK ? Q36_ERR_FORMAT : status;
        }
    }
    bind_frozen_views(model);
    status=build_tokenizer_index(model);if(status!=Q36_OK){q36_model_close(model);return status;}
    if (!ledger_add(model, 2U * UINT64_C(524288) * sizeof(uint32_t))) {
        q36_model_close(model); return Q36_ERR_MEMORY;
    }
    (void) fcntl(model->index.descriptor, F_NOCACHE, 1);
    model->baseline_footprint=physical_footprint();
    NSString * source_path = metal_source_path == NULL ? @"kernels/q36_decode.metal" :
        [NSString stringWithUTF8String:metal_source_path];
    NSError * error = nil;
    if (metal_source_path != NULL) {
        const int source_descriptor = open(metal_source_path, O_RDONLY | O_CLOEXEC);
        if (source_descriptor < 0 || lseek(source_descriptor, 0, SEEK_SET) < 0) {
            if (source_descriptor >= 0) (void)close(source_descriptor);
            q36_model_close(model); return Q36_ERR_IO;
        }
        (void)close(source_descriptor);
    }
    NSString * source = [NSString stringWithContentsOfFile:source_path encoding:NSUTF8StringEncoding error:&error];
    id<MTLLibrary> library = source == nil ? nil : [model->device newLibraryWithSource:source options:nil error:&error];
    const char * names[] = { "q36_matvec_f32", NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                             "q36_matvec_q8_0", NULL, NULL, NULL, "q36_matvec_q4_k", NULL,
                             "q36_matvec_q6_k", "q36_embedding_q4", "q36_rms_norm", "q36_add_inplace",
                             "q36_full_attention_depth0", "q36_conv_silu_depth0", "q36_gdn_depth0",
                             "q36_gdn_norm_gate", "q36_top8", "q36_expert_matvec_q4", "q36_silu_mul",
                             "q36_zero", "q36_accumulate_expert", "q36_add_shared", "q36_kv_prepare",
                             "q36_query_prepare", "q36_attention_scores", "q36_attention_softmax",
                             "q36_attention_output", NULL, NULL, NULL,
                             "q36_matmul_f32", "q36_matmul_q8_0", "q36_matmul_q4_k", "q36_matmul_q6_k",
                             "q36_embedding_batch", "q36_rms_norm_batch", "q36_add_batch", "q36_conv_silu_batch",
                             "q36_gdn_normalize_batch", "q36_gdn_batch", "q36_gdn_norm_gate_batch",
                             "q36_kv_prepare_batch", "q36_attention_batch", "q36_top8_batch", "q36_gather_routes",
                             "q36_scatter_routes", "q36_silu_mul_batch", "q36_add_shared_batch",
                             "q36_matmul_q4_expert", "q36_route_map", "q36_matmul_q4_id", "q36_weight_routes",
                             "q36_silu_mul_ids", "q36_resolve_cached_routes", "q36_cached_selected_matvec_q4",
                             "q36_finalize_norm", "q36_kv_prepare_batch_mrope", "q36_attention_batch_mrope" };
    for (int slot = 0; library != nil && slot < 64; ++slot) {
        if (names[slot] == NULL) continue;
        id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:names[slot]]];
        if(slot==60&&function!=nil)model->expert_cache_encoder=[function newArgumentEncoderWithBufferIndex:0];
        model->pipelines[slot] = [model->device newComputePipelineStateWithFunction:function error:&error];
        [function release];
        if (model->pipelines[slot] == nil) break;
    }
    [library release];
    if (model->pipelines[0] == nil || model->pipelines[8] == nil ||
        model->pipelines[12] == nil || model->pipelines[14] == nil ||
        model->pipelines[36] == nil || model->pipelines[37] == nil ||
        model->pipelines[38] == nil || model->pipelines[39] == nil ||
        model->pipelines[40] == nil || model->pipelines[53] == nil || model->pipelines[54] == nil ||
        model->pipelines[55] == nil || model->pipelines[56] == nil || model->pipelines[57] == nil ||
        model->pipelines[58] == nil || model->pipelines[59] == nil || model->pipelines[60] == nil ||
        model->pipelines[61] == nil || model->pipelines[62] == nil || model->pipelines[63] == nil ||
        (model->execution_regime==Q36_EXECUTION_CONSTRAINED&&model->expert_cache_encoder==nil)) {
        if (error != nil) (void) fprintf(stderr, "q36: Metal compile: %s\n", [[error description] UTF8String]);
        q36_model_close(model); return Q36_ERR_FORMAT;
    }
    {
        model->resident = calloc((size_t) model->index.tensor_count, sizeof(*model->resident));
        if (model->resident == NULL ||
            !ledger_add(model, model->index.tensor_count * sizeof(*model->resident))) {
            q36_model_close(model); return Q36_ERR_MEMORY;
        }
        for (uint64_t item = 0U; item < model->index.tensor_count; ++item) {
            const q36_tensor_info * tensor = &model->index.tensors[item];
            const bool routed=tensor->dimension_count==3U&&tensor->dimensions[2]==Q36_EXPERTS;
            if(model->execution_regime==Q36_EXECUTION_CONSTRAINED&&routed)continue;
            if (tensor->byte_count > SIZE_MAX) { q36_model_close(model); return Q36_ERR_RANGE; }
            model->resident[item] = checked_buffer(model,tensor->byte_count);
            if (model->resident[item] == nil) { q36_model_close(model); return Q36_ERR_MEMORY; }
            status = read_at(model->index.descriptor, model->index.data_offset + tensor->relative_offset,
                             [model->resident[item] contents], (size_t) tensor->byte_count);
            if (status != Q36_OK) { q36_model_close(model); return status; }
        }
        for (uint32_t layer = 0U; layer < Q36_LAYERS; ++layer) {
            if ((layer + 1U) % 4U == 0U) {
                if ((uint64_t) model->context_capacity > UINT64_MAX / Q36_KV_CACHE_BYTES_PER_TOKEN) {
                    q36_model_close(model); return Q36_ERR_RANGE;
                }
                const uint64_t cache_bytes =
                    (uint64_t) model->context_capacity * Q36_KV_CACHE_BYTES_PER_TOKEN;
                model->key_cache[layer] = checked_buffer(model,cache_bytes);
                model->value_cache[layer] = checked_buffer(model,cache_bytes);
                if (model->key_cache[layer] == nil || model->value_cache[layer] == nil) {
                    q36_model_close(model); return Q36_ERR_MEMORY;
                }
            } else {
                model->conv_state[layer] = checked_buffer(model,3U * Q36_QKV_WIDTH * sizeof(float));
                model->gdn_state[layer] = checked_buffer(model,32U * 128U * 128U * sizeof(float));
                if (model->conv_state[layer] == nil || model->gdn_state[layer] == nil) {
                    q36_model_close(model); return Q36_ERR_MEMORY;
                }
                memset([model->conv_state[layer] contents], 0, 3U * Q36_QKV_WIDTH * sizeof(float));
                memset([model->gdn_state[layer] contents], 0, 32U * 128U * 128U * sizeof(float));
            }
        }
        const uint64_t scratch_sizes[] = {
            Q36_EMBED * sizeof(float), Q36_EMBED * sizeof(float), Q36_EMBED * sizeof(float),
            Q36_QKV_WIDTH * sizeof(float), Q36_QKV_WIDTH * sizeof(float), Q36_GDN_WIDTH * sizeof(float),
            512U * sizeof(float), 512U * sizeof(float), Q36_GDN_WIDTH * sizeof(float),
            (uint64_t) 16U * model->context_capacity * sizeof(float), 32U * sizeof(float), 32U * sizeof(float),
            Q36_EXPERTS * sizeof(float), Q36_EXPERTS_USED * sizeof(uint32_t), Q36_EXPERTS_USED * sizeof(float),
            Q36_EXPERTS_USED * Q36_EXPERT_WIDTH * sizeof(float),
            Q36_EXPERTS_USED * Q36_EXPERT_WIDTH * sizeof(float),
            Q36_EXPERTS_USED * Q36_EXPERT_WIDTH * sizeof(float),
            Q36_EXPERTS_USED * Q36_EMBED * sizeof(float), Q36_EMBED * sizeof(float),
            sizeof(float), Q36_VOCAB * sizeof(float)
        };
        for (size_t item = 0U; item < sizeof(scratch_sizes) / sizeof(scratch_sizes[0]); ++item) {
            model->scratch[item] = checked_buffer(model,scratch_sizes[item]);
            if (model->scratch[item] == nil) { q36_model_close(model); return Q36_ERR_MEMORY; }
        }
        const uint64_t prefill_sizes[B_COUNT]={
            512U*sizeof(uint32_t),512U*Q36_EMBED*sizeof(float),512U*Q36_EMBED*sizeof(float),512U*Q36_EMBED*sizeof(float),
            512U*Q36_QKV_WIDTH*sizeof(float),512U*Q36_QKV_WIDTH*sizeof(float),512U*Q36_GDN_WIDTH*sizeof(float),
            512U*512U*sizeof(float),512U*512U*sizeof(float),512U*32U*sizeof(float),512U*32U*sizeof(float),
            512U*Q36_EXPERTS*sizeof(float),512U*Q36_EXPERTS_USED*sizeof(uint32_t),512U*Q36_EXPERTS_USED*sizeof(float),
            512U*Q36_EXPERTS*sizeof(uint32_t),512U*Q36_EXPERTS*sizeof(uint32_t),
            512U*Q36_EXPERTS_USED*Q36_EXPERT_WIDTH*sizeof(float),
            512U*Q36_EXPERTS_USED*Q36_EXPERT_WIDTH*sizeof(float),512U*Q36_EXPERTS_USED*Q36_EXPERT_WIDTH*sizeof(float),
            512U*Q36_EXPERTS_USED*Q36_EMBED*sizeof(float),512U*Q36_EMBED*sizeof(float),512U*sizeof(float),
            Q36_VOCAB*sizeof(float),4U*512U*sizeof(uint32_t)
        };
        for(uint32_t item=0U;item<B_COUNT;++item){model->prefill[item]=checked_buffer(model,prefill_sizes[item]);
            if(model->prefill[item]==nil){q36_model_close(model);return Q36_ERR_MEMORY;}}
        if(model->execution_regime==Q36_EXECUTION_CONSTRAINED){
            model->gpu_expert_locations=checked_buffer(model,Q36_LAYERS*Q36_EXPERTS*sizeof(q36_gpu_cache_location));
            model->stream_route_slots=checked_buffer(model,Q36_EXPERTS_USED*sizeof(uint32_t));
            model->stream_route_generations=checked_buffer(model,Q36_EXPERTS_USED*sizeof(uint32_t));
            model->stream_route_misses=checked_buffer(model,(1U+2U*Q36_EXPERTS_USED)*sizeof(uint32_t));
            if(model->gpu_expert_locations==nil||model->stream_route_slots==nil||model->stream_route_generations==nil||model->stream_route_misses==nil){
                q36_model_close(model);return Q36_ERR_MEMORY;}
            q36_gpu_cache_location * gpu_locations=(q36_gpu_cache_location *)[model->gpu_expert_locations contents];
            for(uint32_t i=0U;i<Q36_LAYERS*Q36_EXPERTS;++i){gpu_locations[i].slot=UINT32_MAX;gpu_locations[i].generation=0U;}
            const MTLResourceOptions cache_options=MTLResourceStorageModeShared;
            const MTLSizeAndAlign prefix_layout=[model->device heapBufferSizeAndAlignWithLength:2U*Q36_EXPERT_MATRIX_BYTES options:cache_options];
            const MTLSizeAndAlign down_layout=[model->device heapBufferSizeAndAlignWithLength:Q36_EXPERT_MATRIX_BYTES options:cache_options];
            const uint64_t prefix_bytes=aligned_size(prefix_layout.size,prefix_layout.align);
            const uint64_t down_bytes=aligned_size(down_layout.size,down_layout.align);
            if(prefix_bytes==UINT64_MAX||down_bytes==UINT64_MAX||prefix_bytes>UINT64_MAX-down_bytes){q36_model_close(model);return Q36_ERR_MEMORY;}
            const uint64_t slot_bytes=prefix_bytes+down_bytes;
            if(slot_bytes!=model->resource_plan.expert_slot_bytes||
               [model->expert_cache_encoder encodedLength]!=163840U){q36_model_close(model);return Q36_ERR_FORMAT;}
            model->expert_tags=calloc(model->expert_capacity,sizeof(*model->expert_tags));
            model->expert_ages=calloc(model->expert_capacity,sizeof(*model->expert_ages));
            model->expert_pins=calloc(model->expert_capacity,sizeof(*model->expert_pins));
            model->expert_generations=calloc(model->expert_capacity,sizeof(*model->expert_generations));
            model->expert_locations=malloc(Q36_LAYERS*Q36_EXPERTS*sizeof(*model->expert_locations));
            model->expert_prefix_cache=calloc(model->expert_capacity,sizeof(*model->expert_prefix_cache));
            model->expert_down_cache=calloc(model->expert_capacity,sizeof(*model->expert_down_cache));
            const uint64_t host_cache_bytes=(uint64_t)model->expert_capacity*
                (3U*sizeof(uint32_t)+sizeof(uint64_t)+2U*sizeof(id<MTLBuffer>))+
                (uint64_t)Q36_LAYERS*Q36_EXPERTS*sizeof(*model->expert_locations);
            if(!ledger_add(model,host_cache_bytes)){q36_model_close(model);return Q36_ERR_MEMORY;}
            if(model->expert_locations!=NULL)for(uint32_t i=0U;i<Q36_LAYERS*Q36_EXPERTS;++i)model->expert_locations[i]=-1;
            model->expert_cache_heap=checked_heap(model,(uint64_t)model->expert_capacity*slot_bytes);
            if(model->expert_cache_heap!=nil&&model->expert_prefix_cache!=NULL&&model->expert_down_cache!=NULL)
                for(uint32_t slot=0U;slot<model->expert_capacity;++slot){
                    model->expert_prefix_cache[slot]=[model->expert_cache_heap newBufferWithLength:2U*Q36_EXPERT_MATRIX_BYTES options:cache_options];
                    model->expert_down_cache[slot]=[model->expert_cache_heap newBufferWithLength:Q36_EXPERT_MATRIX_BYTES options:cache_options];
                    if(model->expert_prefix_cache[slot]==nil||model->expert_down_cache[slot]==nil)break;}
            const bool cache_resources_ready=model->expert_capacity!=0U&&model->expert_prefix_cache!=NULL&&model->expert_down_cache!=NULL&&
                model->expert_cache_heap!=nil&&model->expert_prefix_cache[model->expert_capacity-1U]!=nil&&
                model->expert_down_cache[model->expert_capacity-1U]!=nil;
            if(model->expert_cache_encoder!=nil&&cache_resources_ready){model->expert_cache_arguments=checked_buffer(model,[model->expert_cache_encoder encodedLength]);
                if(model->expert_cache_arguments!=nil){[model->expert_cache_encoder setArgumentBuffer:model->expert_cache_arguments offset:0U];
                    for(uint32_t slot=0U;slot<model->expert_capacity;++slot){
                        [model->expert_cache_encoder setBuffer:model->expert_prefix_cache[slot] offset:0U atIndex:slot];
                        [model->expert_cache_encoder setBuffer:model->expert_down_cache[slot] offset:0U atIndex:Q36_MAX_CACHE_SLOTS+slot];}}}
#ifdef Q36_DIRECT_CACHE_DIAGNOSTIC
            if(model->expert_cache_heap!=nil)(void)fprintf(stderr,
                "direct_cache budget_bytes=%llu capacity=%u prefix_size=%lu prefix_align=%lu down_size=%lu down_align=%lu slot_alloc=%llu heap_size=%lu heap_used=%lu heap_max=%lu argument_bytes=%lu ledger=%llu footprint=%llu\n",
                (unsigned long long)model->budget_bytes,model->expert_capacity,(unsigned long)prefix_layout.size,(unsigned long)prefix_layout.align,
                (unsigned long)down_layout.size,(unsigned long)down_layout.align,(unsigned long long)slot_bytes,
                (unsigned long)[model->expert_cache_heap size],(unsigned long)[model->expert_cache_heap usedSize],
                (unsigned long)[model->expert_cache_heap maxAvailableSizeWithAlignment:MAX(prefix_layout.align,down_layout.align)],
                (unsigned long)[model->expert_cache_encoder encodedLength],(unsigned long long)model->ledger_bytes,
                (unsigned long long)physical_footprint());
#endif
            model->gpu_expert_generations=checked_buffer(model,(uint64_t)model->expert_capacity*sizeof(uint32_t));
            const uint64_t stream_sizes[5]={512ULL*Q36_EXPERT_WIDTH*sizeof(float),512ULL*Q36_EXPERT_WIDTH*sizeof(float),
                512ULL*Q36_EXPERT_WIDTH*sizeof(float),512ULL*Q36_EMBED*sizeof(float),512ULL*sizeof(float)};
            for(uint32_t i=0U;i<5U;++i)model->stream_shared[i]=checked_buffer(model,stream_sizes[i]);
            if(model->expert_capacity==0U||model->expert_tags==NULL||model->expert_ages==NULL||model->expert_pins==NULL||model->expert_generations==NULL||
               model->expert_locations==NULL||model->expert_prefix_cache==NULL||model->expert_down_cache==NULL||model->expert_cache_heap==nil||
               model->expert_cache_arguments==nil||model->expert_prefix_cache[model->expert_capacity-1U]==nil||
               model->expert_down_cache[model->expert_capacity-1U]==nil||model->gpu_expert_generations==nil||model->stream_shared[0]==nil||model->stream_shared[1]==nil||
               model->stream_shared[2]==nil||model->stream_shared[3]==nil||model->stream_shared[4]==nil){
                q36_model_close(model);return Q36_ERR_MEMORY;}
            if(pthread_mutex_init(&model->loader_mutex,NULL)!=0){q36_model_close(model);return Q36_ERR_MEMORY;}
            model->loader_mutex_initialized=true;
            if(pthread_cond_init(&model->loader_work,NULL)!=0){q36_model_close(model);return Q36_ERR_MEMORY;}
            model->loader_work_initialized=true;
            if(pthread_cond_init(&model->loader_done,NULL)!=0){q36_model_close(model);return Q36_ERR_MEMORY;}
            model->loader_done_initialized=true;
            for(uint32_t i=0U;i<Q36_LOADER_THREADS;++i){model->loader_contexts[i]=(q36_loader_context){model,i};
                if(pthread_create(&model->loader_threads[i],NULL,expert_loader_main,&model->loader_contexts[i])!=0){
                    q36_model_close(model);return Q36_ERR_MEMORY;}++model->loader_started;}
        }
    }
    if(model->ledger_bytes!=model->resource_plan.accounted_allocation_bytes){
        (void)fprintf(stderr,"q36: allocation ledger mismatch planned=%llu actual=%llu\n",
            (unsigned long long)model->resource_plan.accounted_allocation_bytes,
            (unsigned long long)model->ledger_bytes);
        q36_model_close(model);return Q36_ERR_FORMAT;
    }
    *result = model;
    return Q36_OK;
}

q36_status q36_model_open_bytes_internal(const char *path, uint64_t budget_bytes,
                                         uint32_t context_capacity, q36_vision_mode_t vision_mode,
                                         q36_model **result) {
    return q36_model_open_impl(path, NULL, false, budget_bytes, context_capacity,
                               vision_mode, result);
}

q36_status q36_model_open_bytes_trusted_internal(const char *path,
                                                 const char *metal_source_path,
                                                 uint64_t budget_bytes,
                                                 uint32_t context_capacity,
                                                 q36_vision_mode_t vision_mode,
                                                 q36_model **result) {
    if (metal_source_path == NULL) return Q36_ERR_ARGUMENT;
    return q36_model_open_impl(path, metal_source_path, true, budget_bytes,
                               context_capacity, vision_mode, result);
}

q36_status q36_model_open(const char * path, uint32_t memory_gb, q36_model ** result) {
    if(memory_gb<6U||memory_gb>28U)return Q36_ERR_ARGUMENT;
    return q36_model_open_bytes_internal(path, (uint64_t)memory_gb*UINT64_C(1000000000),
                                         Q36_CONTEXT_DEFAULT_TOKENS, Q36_VISION_DISABLED, result);
}

static q36_status prefill_inputs_impl(q36_model * model, const uint32_t * tokens,
                                      const float * embeddings, const uint32_t * positions,
                                      uint32_t token_count, uint32_t rope_advance, uint32_t * next_token) {
    if (model == NULL || (tokens == NULL) == (embeddings == NULL) ||
        (positions != NULL && embeddings == NULL) || token_count == 0U || token_count > 512U ||
        rope_advance == 0U || model->rope_position > UINT32_MAX - rope_advance ||
        model->resident == NULL || model->position > model->context_capacity ||
        token_count > model->context_capacity - model->position) {
        return Q36_ERR_ARGUMENT;
    }
    if(atomic_load(&model->cancelled))return Q36_ERR_CANCELLED;
    if (tokens != NULL) for (uint32_t i = 0U; i < token_count; ++i) if (tokens[i] >= Q36_VOCAB) return Q36_ERR_ARGUMENT;
    id<MTLBuffer> * buffer=model->prefill;
    const uint64_t routes = (uint64_t) token_count * Q36_EXPERTS_USED;
    q36_status status = Q36_OK;
    if(model->execution_regime==Q36_EXECUTION_CONSTRAINED)atomic_store(&model->stream_command_failed,false);
    uint32_t prior_pins[Q36_EXPERTS]={0U},prior_pin_count=0U;
    if (tokens != NULL) memcpy([buffer[B_TOKEN] contents], tokens, (size_t) token_count * sizeof(uint32_t));
    else memcpy([buffer[B_HIDDEN] contents], embeddings, (size_t) token_count * Q36_EMBED * sizeof(float));
    if (positions != NULL) memcpy([buffer[B_POSITION] contents], positions, (size_t) token_count * 4U * sizeof(uint32_t));
    id<MTLCommandBuffer> command = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    if (status == Q36_OK) {
        command = [model->queue commandBuffer]; encoder = [command computeCommandEncoder];
        const q36_tensor_info * embedding = model->embedding;
        if (tokens != NULL && embedding == NULL) status = Q36_ERR_FORMAT;
        else if (tokens != NULL) {
            const uint64_t item = (uint64_t) (embedding - model->index.tensors);
            [encoder setComputePipelineState:model->pipelines[40]];
            [encoder setBuffer:model->resident[item] offset:0 atIndex:0]; [encoder setBuffer:buffer[B_TOKEN] offset:0 atIndex:1];
            [encoder setBuffer:buffer[B_HIDDEN] offset:0 atIndex:2]; [encoder setBytes:&token_count length:sizeof(token_count) atIndex:3];
            [encoder dispatchThreads:MTLSizeMake(Q36_EMBED, token_count, 1U) threadsPerThreadgroup:MTLSizeMake(256U, 1U, 1U)];
        }
    }
    for (uint32_t layer = 0U; status == Q36_OK && layer < Q36_LAYERS; ++layer) {
        const q36_layer_view * view=&model->layers[layer];
        status = encode_batch_rms_tensor(model, encoder, view->attn_norm, token_count, Q36_EMBED, buffer[B_HIDDEN], buffer[B_NORM]);
        if ((layer + 1U) % 4U == 0U) {
            if (status == Q36_OK) status = encode_matmul_tensor(model, encoder, view->q, token_count, buffer[B_NORM], buffer[B_QKV]);
            if (status == Q36_OK) status = encode_matmul_tensor(model, encoder, view->v, token_count, buffer[B_NORM], buffer[B_VALUE]);
            if (status == Q36_OK) status = encode_matmul_tensor(model, encoder, view->k, token_count, buffer[B_NORM], buffer[B_KEY]);
            const q36_tensor_info * kn = view->k_norm;
            const q36_tensor_info * qn = view->q_norm;
            if (kn == NULL || qn == NULL) status = Q36_ERR_FORMAT;
            if (status == Q36_OK) {
                const uint64_t ki = (uint64_t) (kn - model->index.tensors), qi = (uint64_t) (qn - model->index.tensors);
                uint32_t range[4] = { model->position, token_count, model->context_capacity, model->rope_position };
                [encoder setComputePipelineState:model->pipelines[positions == NULL ? 47 : 62]];
                [encoder setBuffer:buffer[B_KEY] offset:0 atIndex:0]; [encoder setBuffer:buffer[B_VALUE] offset:0 atIndex:1];
                [encoder setBuffer:model->resident[ki] offset:0 atIndex:2]; [encoder setBuffer:model->key_cache[layer] offset:0 atIndex:3];
                [encoder setBuffer:model->value_cache[layer] offset:0 atIndex:4]; [encoder setBytes:range length:sizeof(range) atIndex:5];
                if (positions != NULL) [encoder setBuffer:buffer[B_POSITION] offset:0 atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(2U, token_count, 1U) threadsPerThreadgroup:MTLSizeMake(32U,1U,1U)];
                [encoder setComputePipelineState:model->pipelines[positions == NULL ? 48 : 63]];
                [encoder setBuffer:buffer[B_QKV] offset:0 atIndex:0]; [encoder setBuffer:model->resident[qi] offset:0 atIndex:1];
                [encoder setBuffer:model->key_cache[layer] offset:0 atIndex:2]; [encoder setBuffer:model->value_cache[layer] offset:0 atIndex:3];
                [encoder setBuffer:buffer[B_Z] offset:0 atIndex:4]; [encoder setBytes:range length:sizeof(range) atIndex:5];
                if (positions != NULL) [encoder setBuffer:buffer[B_POSITION] offset:0 atIndex:6];
                [encoder dispatchThreadgroups:MTLSizeMake(16U, token_count, 1U) threadsPerThreadgroup:MTLSizeMake(32U,1U,1U)];
                status = encode_matmul_tensor(model, encoder, view->attn_output, token_count, buffer[B_Z], buffer[B_ATTN]);
            }
        } else {
            if (status == Q36_OK) status = encode_matmul_tensor(model, encoder, view->qkv, token_count, buffer[B_NORM], buffer[B_QKV]);
            if (status == Q36_OK) status = encode_matmul_tensor(model, encoder, view->attn_gate, token_count, buffer[B_NORM], buffer[B_Z]);
            if (status == Q36_OK) status = encode_matmul_tensor(model, encoder, view->beta, token_count, buffer[B_NORM], buffer[B_BETA]);
            if (status == Q36_OK) status = encode_matmul_tensor(model, encoder, view->alpha, token_count, buffer[B_NORM], buffer[B_ALPHA]);
            const q36_tensor_info * conv = view->conv;
            const q36_tensor_info * dt = view->dt;
            const q36_tensor_info * a = view->a;
            if (conv == NULL || dt == NULL || a == NULL) status = Q36_ERR_FORMAT;
            if (status == Q36_OK) {
                const uint64_t ci=(uint64_t)(conv-model->index.tensors), di=(uint64_t)(dt-model->index.tensors), ai=(uint64_t)(a-model->index.tensors);
                [encoder setComputePipelineState:model->pipelines[43]];
                [encoder setBuffer:buffer[B_QKV] offset:0 atIndex:0]; [encoder setBuffer:model->resident[ci] offset:0 atIndex:1];
                [encoder setBuffer:buffer[B_AUX] offset:0 atIndex:2]; [encoder setBuffer:model->conv_state[layer] offset:0 atIndex:3];
                [encoder setBytes:&token_count length:sizeof(token_count) atIndex:4];
                [encoder dispatchThreads:MTLSizeMake(Q36_QKV_WIDTH,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
                [encoder setComputePipelineState:model->pipelines[44]]; [encoder setBuffer:buffer[B_AUX] offset:0 atIndex:0];
                [encoder setBytes:&token_count length:sizeof(token_count) atIndex:1];
                [encoder dispatchThreadgroups:MTLSizeMake(4U,token_count,1U) threadsPerThreadgroup:MTLSizeMake(32U,4U,1U)];
                [encoder setComputePipelineState:model->pipelines[45]];
                [encoder setBuffer:buffer[B_AUX] offset:0 atIndex:0]; [encoder setBuffer:buffer[B_BETA] offset:0 atIndex:1];
                [encoder setBuffer:buffer[B_ALPHA] offset:0 atIndex:2]; [encoder setBuffer:model->resident[di] offset:0 atIndex:3];
                [encoder setBuffer:model->resident[ai] offset:0 atIndex:4]; [encoder setBuffer:model->gdn_state[layer] offset:0 atIndex:5];
                /* GDN emits 4096 floats/token, before the 2048-wide output projection.
                   Convolution has consumed QKV, so reuse its 8192-wide storage;
                   B_ATTN only has room for the projected 2048-wide result. */
                [encoder setBuffer:buffer[B_QKV] offset:0 atIndex:6]; [encoder setBytes:&token_count length:sizeof(token_count) atIndex:7];
                [encoder dispatchThreadgroups:MTLSizeMake(32U,32U,1U) threadsPerThreadgroup:MTLSizeMake(32U,4U,1U)];
                const q36_tensor_info * sn = view->ssm_norm;
                if (sn == NULL) status = Q36_ERR_FORMAT;
                else {
                    const uint64_t si=(uint64_t)(sn-model->index.tensors);
                    [encoder setComputePipelineState:model->pipelines[46]];
                    [encoder setBuffer:buffer[B_QKV] offset:0 atIndex:0]; [encoder setBuffer:model->resident[si] offset:0 atIndex:1];
                    [encoder setBuffer:buffer[B_Z] offset:0 atIndex:2]; [encoder setBuffer:buffer[B_AUX] offset:0 atIndex:3];
                    [encoder setBytes:&token_count length:sizeof(token_count) atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(8U,token_count,1U) threadsPerThreadgroup:MTLSizeMake(32U,4U,1U)];
                    status = encode_matmul_tensor(model, encoder, view->ssm_output, token_count, buffer[B_AUX], buffer[B_ATTN]);
                }
            }
        }
        if (status == Q36_OK) {
            uint32_t count = token_count * Q36_EMBED;
            [encoder setComputePipelineState:model->pipelines[42]]; [encoder setBuffer:buffer[B_HIDDEN] offset:0 atIndex:0];
            [encoder setBuffer:buffer[B_ATTN] offset:0 atIndex:1]; [encoder setBytes:&count length:sizeof(count) atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(count,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
            status = encode_batch_rms_tensor(model, encoder, view->post_norm, token_count, Q36_EMBED, buffer[B_HIDDEN], buffer[B_NORM]);
            if (status == Q36_OK) status = encode_matmul_tensor(model, encoder, view->router, token_count, buffer[B_NORM], buffer[B_ROUTER]);
            if (status == Q36_OK) {
                [encoder setComputePipelineState:model->pipelines[49]]; [encoder setBuffer:buffer[B_ROUTER] offset:0 atIndex:0];
                [encoder setBuffer:buffer[B_SELECTED] offset:0 atIndex:1]; [encoder setBuffer:buffer[B_WEIGHTS] offset:0 atIndex:2];
                [encoder setBytes:&token_count length:sizeof(token_count) atIndex:3];
                [encoder dispatchThreads:MTLSizeMake(token_count,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
            }
        }
        if (status != Q36_OK) break;
        [encoder setComputePipelineState:model->pipelines[55]];[encoder setBuffer:buffer[B_SELECTED] offset:0 atIndex:0];
        [encoder setBuffer:buffer[B_INVERSE] offset:0 atIndex:1];[encoder setBuffer:buffer[B_ROUTE_IDS] offset:0 atIndex:2];
        [encoder setBytes:&token_count length:sizeof(token_count) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(Q36_EXPERTS,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
        uint32_t expert_slots[Q36_EXPERTS]={0U};
        bool expert_ready[Q36_EXPERTS]={false};uint32_t active_experts[Q36_EXPERTS]={0U},active_count=0U,submitted=0U;
        if(model->execution_regime==Q36_EXECUTION_CONSTRAINED){status=finish_command(command,encoder);command=nil;encoder=nil;
            if(prior_pin_count!=0U){unpin_experts(model,prior_pins,prior_pin_count);prior_pin_count=0U;}
            if(status==Q36_OK){const uint32_t * counts=(const uint32_t *)[buffer[B_INVERSE] contents];
                for(uint32_t expert=0U;expert<Q36_EXPERTS;++expert)if(counts[expert]!=0U)active_experts[active_count++]=expert;
                uint32_t compact_slots[Q36_EXPERTS]={0U};bool compact_ready[Q36_EXPERTS]={false};
                status=start_expert_loads(model,layer,active_experts,active_count,compact_slots,compact_ready,&submitted);
                if(status==Q36_OK)for(uint32_t i=0U;i<active_count;++i){const uint32_t expert=active_experts[i];
                    expert_slots[expert]=compact_slots[i];expert_ready[expert]=compact_ready[i];prior_pins[i]=compact_slots[i];}
                if(status==Q36_OK)prior_pin_count=active_count;}}
        const q36_tensor_info * eg=view->expert_gate,*eu=view->expert_up,*ed=view->expert_down;
        if(status==Q36_OK)status=validate_expert_matrix(eg);if(status==Q36_OK)status=validate_expert_matrix(eu);if(status==Q36_OK)status=validate_expert_matrix(ed);
        if(model->execution_regime==Q36_EXECUTION_RESIDENT){if(status==Q36_OK)status=encode_expert_matmul_id(model,encoder,eg,token_count,false,buffer[B_NORM],buffer[B_INVERSE],buffer[B_ROUTE_IDS],buffer[B_GATE]);
            if(status==Q36_OK)status=encode_expert_matmul_id(model,encoder,eu,token_count,false,buffer[B_NORM],buffer[B_INVERSE],buffer[B_ROUTE_IDS],buffer[B_UP]);}
        else if(status==Q36_OK){command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
            for(uint32_t i=0U;i<active_count&&status==Q36_OK;++i){const uint32_t expert=active_experts[i];if(expert_ready[expert])
                status=encode_streamed_prefill_expert(model,encoder,view,expert_slots[expert],expert,token_count,buffer[B_NORM],buffer[B_INVERSE],
                    buffer[B_ROUTE_IDS],buffer[B_GATE],buffer[B_UP],buffer[B_ACTIVATION],buffer[B_DOWN]);}
            if(status==Q36_OK)status=encode_streamed_shared(model,encoder,view,token_count,buffer[B_NORM]);
            [encoder endEncoding];[command commit];command=nil;encoder=nil;
            for(uint32_t remaining=0U;remaining<submitted;++remaining){uint32_t job_index=UINT32_MAX,phase=0U;
                const q36_status loaded_status=wait_loaded_phase(model,false,&job_index,&phase);
                const q36_load_job * loaded=job_index<model->loader_job_count?&model->loader_jobs[job_index]:NULL;
                if(status==Q36_OK&&loaded_status!=Q36_OK)status=loaded_status;
                if(status==Q36_OK&&atomic_load(&model->cancelled))status=Q36_ERR_CANCELLED;
                if(status==Q36_OK&&(loaded==NULL||phase!=Q36_PHASE_COMBINED))status=Q36_ERR_FORMAT;
                if(status==Q36_OK){status=begin_loaded_phase_command(model,job_index,phase,&command,&encoder);
                    if(status==Q36_OK){status=encode_streamed_prefill_expert(model,encoder,view,loaded->slot,loaded->expert,token_count,buffer[B_NORM],buffer[B_INVERSE],
                            buffer[B_ROUTE_IDS],buffer[B_GATE],buffer[B_UP],buffer[B_ACTIVATION],buffer[B_DOWN]);
                        [encoder endEncoding];[command commit];command=nil;encoder=nil;}
                    else release_loaded_phase(model,job_index,phase);}
                else if(loaded!=NULL)release_loaded_phase(model,job_index,phase);}
            if(status!=Q36_OK){command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
                (void)finish_command(command,encoder);unpin_experts(model,prior_pins,prior_pin_count);prior_pin_count=0U;return status;}
            if(status==Q36_OK){command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];}}
        if(status==Q36_OK){uint32_t count=(uint32_t)routes*Q36_EXPERT_WIDTH;[encoder setComputePipelineState:model->pipelines[52]];
            [encoder setBuffer:buffer[B_GATE] offset:0 atIndex:0];[encoder setBuffer:buffer[B_UP] offset:0 atIndex:1];[encoder setBuffer:buffer[B_ACTIVATION] offset:0 atIndex:2];
            [encoder setBytes:&count length:sizeof(count) atIndex:3];if(model->execution_regime==Q36_EXECUTION_RESIDENT)[encoder dispatchThreads:MTLSizeMake(count,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];}
        if(model->execution_regime==Q36_EXECUTION_RESIDENT){if(status==Q36_OK)status=encode_expert_matmul_id(model,encoder,ed,token_count,true,buffer[B_ACTIVATION],buffer[B_INVERSE],buffer[B_ROUTE_IDS],buffer[B_DOWN]);}
        uint32_t shape[2]={Q36_EMBED,token_count};
        if(status==Q36_OK){[encoder setComputePipelineState:model->pipelines[57]];
            [encoder setBuffer:buffer[B_MOE] offset:0 atIndex:0];[encoder setBuffer:buffer[B_DOWN] offset:0 atIndex:1];
            [encoder setBuffer:buffer[B_WEIGHTS] offset:0 atIndex:2];[encoder setBytes:shape length:sizeof(shape) atIndex:3];
            [encoder dispatchThreads:MTLSizeMake(Q36_EMBED,token_count,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
            if(model->execution_regime==Q36_EXECUTION_RESIDENT)status=token_count==1U?
                encode_matvec_tensor(model,encoder,view->shared_gate,buffer[B_NORM],buffer[B_GATE]):
                encode_matmul_tensor(model,encoder,view->shared_gate,token_count,buffer[B_NORM],buffer[B_GATE]);
            if(status==Q36_OK&&model->execution_regime==Q36_EXECUTION_RESIDENT)status=token_count==1U?
                encode_matvec_tensor(model,encoder,view->shared_up,buffer[B_NORM],buffer[B_UP]):
                encode_matmul_tensor(model,encoder,view->shared_up,token_count,buffer[B_NORM],buffer[B_UP]);
        }
        if(status==Q36_OK&&model->execution_regime==Q36_EXECUTION_RESIDENT){uint32_t count=token_count*Q36_EXPERT_WIDTH;[encoder setComputePipelineState:model->pipelines[52]];
            [encoder setBuffer:buffer[B_GATE] offset:0 atIndex:0];[encoder setBuffer:buffer[B_UP] offset:0 atIndex:1];[encoder setBuffer:buffer[B_ACTIVATION] offset:0 atIndex:2];
            [encoder setBytes:&count length:sizeof(count) atIndex:3];[encoder dispatchThreads:MTLSizeMake(count,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
            status=token_count==1U?
                encode_matvec_tensor(model,encoder,view->shared_down,buffer[B_ACTIVATION],buffer[B_DOWN]):
                encode_matmul_tensor(model,encoder,view->shared_down,token_count,buffer[B_ACTIVATION],buffer[B_DOWN]);
            if(status==Q36_OK)status=token_count==1U?
                encode_matvec_tensor(model,encoder,view->shared_input_gate,buffer[B_NORM],buffer[B_SCALAR]):
                encode_matmul_tensor(model,encoder,view->shared_input_gate,token_count,buffer[B_NORM],buffer[B_SCALAR]);
        }
        if(status==Q36_OK){shape[0]=Q36_EMBED;shape[1]=token_count;[encoder setComputePipelineState:model->pipelines[53]];
            id<MTLBuffer> shared_down=model->execution_regime==Q36_EXECUTION_RESIDENT?buffer[B_DOWN]:model->stream_shared[3];
            id<MTLBuffer> shared_scalar=model->execution_regime==Q36_EXECUTION_RESIDENT?buffer[B_SCALAR]:model->stream_shared[4];
            [encoder setBuffer:buffer[B_MOE] offset:0 atIndex:0];[encoder setBuffer:shared_down offset:0 atIndex:1];
            [encoder setBuffer:shared_scalar offset:0 atIndex:2];
            [encoder setBytes:shape length:sizeof(shape) atIndex:3];[encoder dispatchThreads:MTLSizeMake(Q36_EMBED,token_count,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
            uint32_t count=token_count*Q36_EMBED;[encoder setComputePipelineState:model->pipelines[42]];[encoder setBuffer:buffer[B_HIDDEN] offset:0 atIndex:0];
            [encoder setBuffer:buffer[B_MOE] offset:0 atIndex:1];[encoder setBytes:&count length:sizeof(count) atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(count,1U,1U) threadsPerThreadgroup:MTLSizeMake(256U,1U,1U)];
        }
        if(model->execution_regime==Q36_EXECUTION_CONSTRAINED&&atomic_load(&model->cancelled)){status=finish_command(command,encoder);command=nil;encoder=nil;
            if(prior_pin_count!=0U)unpin_experts(model,prior_pins,prior_pin_count);return status==Q36_OK?Q36_ERR_CANCELLED:status;}
    }
    if(status==Q36_OK){status=encode_batch_rms_tensor(model,encoder,model->output_norm,token_count,Q36_EMBED,buffer[B_HIDDEN],buffer[B_NORM]);
        const q36_tensor_info * output=model->output;
        if(status==Q36_OK && output!=NULL)status=encode_matmul_view(model,encoder,output,0U,Q36_EMBED,Q36_VOCAB,1U,buffer[B_NORM],(uint64_t)(token_count-1U)*Q36_EMBED*sizeof(float),buffer[B_LOGITS],0U);
        else if(output==NULL)status=Q36_ERR_FORMAT;
        if(status==Q36_OK)status=finish_command(command,encoder);command=nil;encoder=nil;
    }
    if(prior_pin_count!=0U){unpin_experts(model,prior_pins,prior_pin_count);prior_pin_count=0U;}
    if(status==Q36_OK&&model->execution_regime==Q36_EXECUTION_CONSTRAINED&&atomic_load(&model->stream_command_failed))status=Q36_ERR_IO;
    if(status==Q36_OK){if(next_token!=NULL){const float * values=[buffer[B_LOGITS] contents];uint32_t best=0U;for(uint32_t i=1U;i<Q36_VOCAB;++i)if(values[i]>values[best])best=i;
            *next_token=best;}model->position+=token_count;model->rope_position+=rope_advance;model->current_logits=buffer[B_LOGITS];}
    if(encoder!=nil)[encoder endEncoding];
    return status;
}

q36_status q36_model_prefill_tokens(q36_model * model, const uint32_t * tokens,
                                    uint32_t token_count, uint32_t * next_token) {
    if (model == NULL || next_token == NULL) return Q36_ERR_ARGUMENT;
    if(!begin_inference(model))return Q36_ERR_BUSY;
    const q36_status status=prefill_inputs_impl(model,tokens,NULL,NULL,token_count,token_count,next_token);
    end_inference(model);return status;
}

q36_status q36_gate_v_prefill_embeddings(q36_model * model, const float * embeddings,
                                         uint32_t token_count, uint32_t grid_width,
                                         uint32_t grid_height) {
    if (model == NULL || embeddings == NULL || token_count == 0U || token_count > 512U ||
        grid_width == 0U || grid_height == 0U ||
        (uint64_t) grid_width * grid_height != token_count ||
        model->position > model->context_capacity || token_count > model->context_capacity - model->position) {
        return Q36_ERR_ARGUMENT;
    }
    const uint32_t rope_advance = grid_width > grid_height ? grid_width : grid_height;
    if (model->rope_position > UINT32_MAX - rope_advance ||
        model->rope_position > UINT32_MAX - grid_width || model->rope_position > UINT32_MAX - grid_height) {
        return Q36_ERR_RANGE;
    }
    if (!begin_inference(model)) return Q36_ERR_BUSY;
    uint32_t positions[4U * 512U];
    const uint32_t base = model->rope_position;
    for (uint32_t i = 0U; i < token_count; ++i) {
        positions[i] = base;
        positions[token_count + i] = base + i / grid_width;
        positions[2U * token_count + i] = base + i % grid_width;
        positions[3U * token_count + i] = 0U;
    }
    const q36_status status = prefill_inputs_impl(model, NULL, embeddings, positions,
                                                   token_count, rope_advance, NULL);
    end_inference(model);
    return status;
}

static q36_status compare_rows(q36_model * model,const q36_tensor_info * tensor,uint64_t view_offset,
                               const float * input,const float * actual,const uint32_t * rows,size_t row_count,
                               float absolute,float relative){
    const uint32_t row_bytes=row_bytes_for(tensor->type,(uint32_t)tensor->dimensions[0]);
    const uint64_t item=(uint64_t)(tensor-model->index.tensors);
    const uint8_t * weights=(const uint8_t *)[model->resident[item] contents]+view_offset;
    for(size_t i=0U;i<row_count;++i){const float expected=scalar_dot_row(tensor,weights+(uint64_t)rows[i]*row_bytes,input);
        const float error=fabsf(actual[rows[i]]-expected),limit=absolute+relative*fabsf(expected);
        if(!isfinite(actual[rows[i]])||error>limit){(void)fprintf(stderr,"q36: kernel %s row %u expected %.9g actual %.9g limit %.9g\n",
            tensor->name,rows[i],expected,actual[rows[i]],limit);return Q36_ERR_FORMAT;}}
    return Q36_OK;
}

q36_status q36_model_kernel_self_test(q36_model * model){
    if(model==NULL||model->execution_regime!=Q36_EXECUTION_RESIDENT||model->resident==NULL)return Q36_ERR_ARGUMENT;
    float * input=(float *)[model->prefill[B_NORM] contents];for(uint32_t i=0U;i<Q36_EMBED;++i)input[i]=((float)(i%17U)-8.0F)/32.0F;
    const uint32_t q8_rows[4]={0U,1U,63U,8191U},q6_rows[4]={0U,1U,63U,Q36_VOCAB-1U},q4_rows[4]={0U,1U,63U,511U};
    const q36_tensor_info * q8=model->layers[0].qkv,*q6=model->output,*q4=model->layers[0].expert_gate;
    q36_status status=Q36_OK;id<MTLCommandBuffer> command=[model->queue commandBuffer];id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
    status=encode_matvec_tensor(model,encoder,q8,model->prefill[B_NORM],model->prefill[B_QKV]);
    if(status==Q36_OK)status=finish_command(command,encoder);else [encoder endEncoding];
    if(status==Q36_OK)status=compare_rows(model,q8,0U,input,(const float *)[model->prefill[B_QKV] contents],q8_rows,4U,2.0e-3F,2.0e-4F);
    command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
    if(status==Q36_OK)status=encode_matmul_tensor(model,encoder,q8,1U,model->prefill[B_NORM],model->prefill[B_QKV]);
    if(status==Q36_OK)status=finish_command(command,encoder);else [encoder endEncoding];
    if(status==Q36_OK)status=compare_rows(model,q8,0U,input,(const float *)[model->prefill[B_QKV] contents],q8_rows,4U,0.08F,0.003F);
    command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
    if(status==Q36_OK)status=encode_matvec_tensor(model,encoder,q6,model->prefill[B_NORM],model->prefill[B_LOGITS]);
    if(status==Q36_OK)status=finish_command(command,encoder);else [encoder endEncoding];
    if(status==Q36_OK)status=compare_rows(model,q6,0U,input,(const float *)[model->prefill[B_LOGITS] contents],q6_rows,4U,2.0e-3F,2.0e-4F);
    command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
    if(status==Q36_OK)status=encode_matmul_tensor(model,encoder,q6,1U,model->prefill[B_NORM],model->prefill[B_LOGITS]);
    if(status==Q36_OK)status=finish_command(command,encoder);else [encoder endEncoding];
    if(status==Q36_OK)status=compare_rows(model,q6,0U,input,(const float *)[model->prefill[B_LOGITS] contents],q6_rows,4U,0.08F,0.003F);
    uint32_t * counts=(uint32_t *)[model->prefill[B_INVERSE] contents],*ids=(uint32_t *)[model->prefill[B_ROUTE_IDS] contents];
    memset(counts,0,Q36_EXPERTS*sizeof(*counts));counts[0]=1U;ids[0]=0U;
    command=[model->queue commandBuffer];encoder=[command computeCommandEncoder];
    if(status==Q36_OK)status=encode_expert_matmul_id(model,encoder,q4,1U,false,model->prefill[B_NORM],model->prefill[B_INVERSE],
                                                     model->prefill[B_ROUTE_IDS],model->prefill[B_GATE]);
    if(status==Q36_OK)status=finish_command(command,encoder);else [encoder endEncoding];
    if(status==Q36_OK)status=compare_rows(model,q4,0U,input,(const float *)[model->prefill[B_GATE] contents],q4_rows,4U,0.08F,0.003F);
    return status;
}

q36_status q36_model_tokenize_bytes_internal(q36_model * model,const uint8_t * utf8,size_t bytes,
                                             uint32_t * tokens,uint32_t capacity,uint32_t * token_count){
    if(model==NULL||(bytes!=0U&&utf8==NULL)||token_count==NULL||(capacity!=0U&&tokens==NULL))return Q36_ERR_ARGUMENT;
    if(bytes>UINT32_MAX)return Q36_ERR_RANGE;
    if(bytes>UINT32_MAX/2U)return Q36_ERR_RANGE;
    char ** symbols=calloc(bytes==0U?1U:bytes*2U,sizeof(*symbols));if(symbols==NULL)return Q36_ERR_MEMORY;uint32_t count=0U;
    for(size_t i=0U;i<bytes;++i){const bool whitespace=utf8[i]==' '||utf8[i]=='\t'||utf8[i]=='\r'||utf8[i]=='\n';
        const bool previous_whitespace=i>0U&&(utf8[i-1U]==' '||utf8[i-1U]=='\t'||utf8[i-1U]=='\r'||utf8[i-1U]=='\n');
        const bool next_nonspace=i+1U<bytes&&utf8[i+1U]!=' '&&utf8[i+1U]!='\t'&&utf8[i+1U]!='\r'&&utf8[i+1U]!='\n';
        if(whitespace&&((i>0U&&!previous_whitespace)||(previous_whitespace&&next_nonspace)))symbols[count++]=NULL;
        char encoded[5];(void)utf8_write(byte_codepoint((unsigned char)utf8[i]),encoded);
        symbols[count]=text_duplicate(encoded);if(symbols[count]==NULL){for(uint32_t j=0U;j<count;++j)free(symbols[j]);free(symbols);return Q36_ERR_MEMORY;}++count;}
    for(;;){uint32_t best_rank=UINT32_MAX,best_index=UINT32_MAX;
        for(uint32_t i=0U;i+1U<count;++i){if(symbols[i]==NULL||symbols[i+1U]==NULL)continue;const size_t a=strlen(symbols[i]),b=strlen(symbols[i+1U]);char * pair=malloc(a+b+2U);
            if(pair==NULL){best_index=UINT32_MAX;best_rank=UINT32_MAX;goto token_memory;}
            memcpy(pair,symbols[i],a);pair[a]=' ';memcpy(pair+a+1U,symbols[i+1U],b+1U);
            const uint32_t rank=table_lookup(model->index.tokenizer_merges,model->merge_slots,model->tokenizer_slot_count,pair);free(pair);
            if(rank<best_rank){best_rank=rank;best_index=i;}}
        if(best_index==UINT32_MAX)break;
        char * left=text_duplicate(symbols[best_index]),*right=text_duplicate(symbols[best_index+1U]);if(left==NULL||right==NULL){free(left);free(right);goto token_memory;}
        uint32_t write=0U;for(uint32_t read=0U;read<count;){
            if(read+1U<count&&symbols[read]!=NULL&&symbols[read+1U]!=NULL&&strcmp(symbols[read],left)==0&&strcmp(symbols[read+1U],right)==0){const size_t a=strlen(symbols[read]),b=strlen(symbols[read+1U]);
                char * merged=malloc(a+b+1U);if(merged==NULL){free(left);free(right);goto token_memory;}memcpy(merged,symbols[read],a);memcpy(merged+a,symbols[read+1U],b+1U);
                free(symbols[read]);free(symbols[read+1U]);symbols[write++]=merged;read+=2U;
            }else symbols[write++]=symbols[read++];}
        count=write;free(left);free(right);
    }
    uint32_t output_count=0U;for(uint32_t i=0U;i<count;++i)if(symbols[i]!=NULL)++output_count;
    *token_count=output_count;if(output_count>capacity){for(uint32_t i=0U;i<count;++i)free(symbols[i]);free(symbols);return Q36_ERR_RANGE;}
    uint32_t output_index=0U;for(uint32_t i=0U;i<count;++i)if(symbols[i]!=NULL){const uint32_t token=table_lookup(model->index.tokenizer_tokens,model->vocab_slots,model->tokenizer_slot_count,symbols[i]);
        if(token==UINT32_MAX){for(uint32_t j=0U;j<count;++j)free(symbols[j]);free(symbols);return Q36_ERR_FORMAT;}tokens[output_index++]=token;}
    for(uint32_t i=0U;i<count;++i)free(symbols[i]);free(symbols);return Q36_OK;
token_memory:
    for(uint32_t i=0U;i<count;++i)free(symbols[i]);free(symbols);return Q36_ERR_MEMORY;
}

q36_status q36_model_tokenize(q36_model * model,const char * utf8,uint32_t * tokens,
                              uint32_t capacity,uint32_t * token_count){
    if(utf8==NULL)return Q36_ERR_ARGUMENT;
    return q36_model_tokenize_bytes_internal(model,(const uint8_t *)utf8,strlen(utf8),tokens,capacity,token_count);
}

q36_status q36_model_token_piece_bytes_internal(q36_model * model,uint32_t token,uint8_t * utf8,
                                                uint32_t capacity,uint32_t * byte_count){
    if(model==NULL||token>=Q36_VOCAB||byte_count==NULL||(capacity!=0U&&utf8==NULL))return Q36_ERR_ARGUMENT;
    const char * piece=model->index.tokenizer_tokens[token];uint32_t needed=0U;
    for(size_t i=0U;piece[i]!='\0';){uint32_t cp=0U;const uint32_t width=utf8_read(piece+i,&cp);int byte=-1;
        for(uint32_t b=0U;b<256U;++b)if(byte_codepoint(b)==cp){byte=(int)b;break;}
        if(byte>=0)++needed;else needed+=width;i+=width;}
    *byte_count=needed;if(needed>capacity)return Q36_ERR_RANGE;
    needed=0U;for(size_t i=0U;piece[i]!='\0';){uint32_t cp=0U;const uint32_t width=utf8_read(piece+i,&cp);int byte=-1;
        for(uint32_t b=0U;b<256U;++b)if(byte_codepoint(b)==cp){byte=(int)b;break;}
        if(byte>=0)utf8[needed++]=(uint8_t)byte;else{memcpy(utf8+needed,piece+i,width);needed+=width;}i+=width;}
    return Q36_OK;
}

q36_status q36_tokenizer_open_internal(const char *path, q36_tokenizer **result) {
    if (path == NULL || result == NULL) return Q36_ERR_ARGUMENT;
    q36_tokenizer *tokenizer = calloc(1U, sizeof(*tokenizer));
    if (tokenizer == NULL) return Q36_ERR_MEMORY;
    tokenizer->index.descriptor = -1;
    q36_status status = q36_gguf_open(path, &tokenizer->index);
    if (status == Q36_OK && (tokenizer->index.file_size != UINT64_C(20419565568) ||
        tokenizer->index.tensor_count != 733U)) status = Q36_ERR_FORMAT;
    if (status == Q36_OK) status = build_tokenizer_tables(&tokenizer->index,
        &tokenizer->vocab_slots, &tokenizer->merge_slots, &tokenizer->slot_count);
    if (status == Q36_OK) {
        for (uint32_t token = 0U; token < Q36_VOCAB; ++token)
            if (strlen(tokenizer->index.tokenizer_tokens[token]) >
                Q36_TOKENIZER_ENCODED_TOKEN_BYTES) { status = Q36_ERR_FORMAT; break; }
    }
    if (status == Q36_OK) {
        for (uint32_t byte = 0U; byte < 256U; ++byte) {
            char encoded[5];
            (void)utf8_write(byte_codepoint(byte), encoded);
            tokenizer->byte_tokens[byte] = table_lookup(tokenizer->index.tokenizer_tokens,
                tokenizer->vocab_slots, tokenizer->slot_count, encoded);
            if (tokenizer->byte_tokens[byte] == UINT32_MAX) { status = Q36_ERR_FORMAT; break; }
        }
    }
    if (status == Q36_OK) {
        tokenizer->nodes = calloc(Q36_TOKENIZER_NODE_CAPACITY, sizeof(*tokenizer->nodes));
        tokenizer->heap = calloc(Q36_TOKENIZER_NODE_CAPACITY, sizeof(*tokenizer->heap));
        if (tokenizer->nodes == NULL || tokenizer->heap == NULL) status = Q36_ERR_MEMORY;
    }
    if (status != Q36_OK) {
        q36_tokenizer_close_internal(tokenizer);
        return status;
    }
    if (tokenizer->index.descriptor >= 0) (void)close(tokenizer->index.descriptor);
    tokenizer->index.descriptor = -1;
    free(tokenizer->index.tensors);
    tokenizer->index.tensors = NULL;
    tokenizer->index.tensor_count = 0U;
    free(tokenizer->index.name_slots);
    tokenizer->index.name_slots = NULL;
    tokenizer->index.name_slot_count = 0U;
    *result = tokenizer;
    return Q36_OK;
}

void q36_tokenizer_close_internal(q36_tokenizer *tokenizer) {
    if (tokenizer == NULL) return;
    free(tokenizer->vocab_slots);
    free(tokenizer->merge_slots);
    free(tokenizer->nodes);
    free(tokenizer->heap);
    q36_gguf_close(&tokenizer->index);
    free(tokenizer);
}

static uint32_t tokenizer_merge_rank(q36_tokenizer *tokenizer, uint32_t left, uint32_t right,
                                     uint32_t *merged) {
    const char *left_text = tokenizer->index.tokenizer_tokens[left];
    const char *right_text = tokenizer->index.tokenizer_tokens[right];
    const size_t left_size = strlen(left_text), right_size = strlen(right_text);
    char pair[2U * Q36_TOKENIZER_ENCODED_TOKEN_BYTES + 2U];
    if (left_size > Q36_TOKENIZER_ENCODED_TOKEN_BYTES ||
        right_size > Q36_TOKENIZER_ENCODED_TOKEN_BYTES ||
        left_size + right_size + 2U > sizeof(pair)) return UINT32_MAX;
    memcpy(pair, left_text, left_size);
    pair[left_size] = ' ';
    memcpy(pair + left_size + 1U, right_text, right_size + 1U);
    const uint32_t rank = table_lookup(tokenizer->index.tokenizer_merges,
                                       tokenizer->merge_slots, tokenizer->slot_count, pair);
    if (rank == UINT32_MAX || merged == NULL) return rank;
    memcpy(pair + left_size, right_text, right_size + 1U);
    *merged = table_lookup(tokenizer->index.tokenizer_tokens, tokenizer->vocab_slots,
                           tokenizer->slot_count, pair);
    return *merged == UINT32_MAX ? UINT32_MAX : rank;
}

static bool tokenizer_codepoint_in_ranges(uint32_t codepoint,
                                          const q36_codepoint_range *ranges,
                                          size_t count) {
    size_t lower = 0U, upper = count;
    while (lower < upper) {
        const size_t middle = lower + (upper - lower) / 2U;
        if (codepoint < ranges[middle].first) upper = middle;
        else if (codepoint >= ranges[middle].end) lower = middle + 1U;
        else return true;
    }
    return false;
}

enum { Q36_CP_LETTER_MARK = 1U, Q36_CP_NUMBER = 2U, Q36_CP_WHITESPACE = 4U };

static unsigned tokenizer_codepoint_flags(uint32_t codepoint) {
    if (tokenizer_codepoint_in_ranges(codepoint, q36_letter_mark_ranges,
            sizeof(q36_letter_mark_ranges) / sizeof(q36_letter_mark_ranges[0])))
        return Q36_CP_LETTER_MARK;
    if (tokenizer_codepoint_in_ranges(codepoint, q36_number_ranges,
            sizeof(q36_number_ranges) / sizeof(q36_number_ranges[0])))
        return Q36_CP_NUMBER;
    size_t lower = 0U, upper = sizeof(q36_whitespace_codepoints) /
        sizeof(q36_whitespace_codepoints[0]);
    while (lower < upper) {
        const size_t middle = lower + (upper - lower) / 2U;
        if (codepoint < q36_whitespace_codepoints[middle]) upper = middle;
        else if (codepoint > q36_whitespace_codepoints[middle]) lower = middle + 1U;
        else return Q36_CP_WHITESPACE;
    }
    return 0U;
}

static size_t tokenizer_decode_codepoint(const uint8_t *bytes, size_t size, size_t position,
                                         uint32_t *codepoint) {
    const uint8_t first = bytes[position];
    if (first < 0x80U) { *codepoint = first; return 1U; }
    if (first < 0xe0U && position + 1U < size) {
        *codepoint = ((uint32_t)(first & 0x1fU) << 6U) | (bytes[position + 1U] & 0x3fU);
        return 2U;
    }
    if (first < 0xf0U && position + 2U < size) {
        *codepoint = ((uint32_t)(first & 0x0fU) << 12U) |
            ((uint32_t)(bytes[position + 1U] & 0x3fU) << 6U) |
            (bytes[position + 2U] & 0x3fU);
        return 3U;
    }
    *codepoint = ((uint32_t)(first & 0x07U) << 18U) |
        ((uint32_t)(bytes[position + 1U] & 0x3fU) << 12U) |
        ((uint32_t)(bytes[position + 2U] & 0x3fU) << 6U) |
        (bytes[position + 3U] & 0x3fU);
    return 4U;
}

static unsigned tokenizer_flags_at(const uint8_t *bytes, size_t size, size_t position,
                                   uint32_t *codepoint, size_t *width) {
    if (position >= size) {
        *codepoint = UINT32_MAX;
        *width = 0U;
        return 0U;
    }
    *width = tokenizer_decode_codepoint(bytes, size, position, codepoint);
    return tokenizer_codepoint_flags(*codepoint);
}

static uint32_t tokenizer_ascii_lower(uint32_t codepoint) {
    return codepoint >= 'A' && codepoint <= 'Z' ? codepoint + ('a' - 'A') : codepoint;
}

static size_t tokenizer_qwen35_segment_end(const uint8_t *bytes, size_t size, size_t start) {
    uint32_t codepoint = 0U;
    size_t width = 0U;
    const unsigned flags = tokenizer_flags_at(bytes, size, start, &codepoint, &width);

    if (codepoint == '\'' && start + width < size) {
        uint32_t next = 0U; size_t next_width = 0U;
        (void)tokenizer_flags_at(bytes, size, start + width, &next, &next_width);
        next = tokenizer_ascii_lower(next);
        if (next == 's' || next == 't' || next == 'm' || next == 'd')
            return start + width + next_width;
        if (start + width + next_width < size) {
            uint32_t third = 0U; size_t third_width = 0U;
            (void)tokenizer_flags_at(bytes, size, start + width + next_width,
                                     &third, &third_width);
            third = tokenizer_ascii_lower(third);
            if ((next == 'r' && third == 'e') || (next == 'v' && third == 'e') ||
                (next == 'l' && third == 'l')) return start + width + next_width + third_width;
        }
    }

    uint32_t next_codepoint = 0U; size_t next_width = 0U;
    const unsigned next_flags = tokenizer_flags_at(bytes, size, start + width,
                                                    &next_codepoint, &next_width);
    if (codepoint != '\r' && codepoint != '\n' && (flags & Q36_CP_NUMBER) == 0U &&
        ((flags | next_flags) & Q36_CP_LETTER_MARK) != 0U) {
        size_t position = start + width;
        while (position < size) {
            uint32_t following = 0U; size_t following_width = 0U;
            const unsigned following_flags = tokenizer_flags_at(bytes, size, position,
                                                                 &following, &following_width);
            if ((following_flags & Q36_CP_LETTER_MARK) == 0U) break;
            position += following_width;
        }
        return position;
    }

    if ((flags & Q36_CP_NUMBER) != 0U) return start + width;

    const unsigned punctuation_flags = codepoint == ' ' ? next_flags : flags;
    if ((punctuation_flags & (Q36_CP_WHITESPACE | Q36_CP_LETTER_MARK | Q36_CP_NUMBER)) == 0U &&
        (codepoint != ' ' || next_width != 0U)) {
        size_t position = start + (codepoint == ' ' ? width : 0U);
        while (position < size) {
            uint32_t following = 0U; size_t following_width = 0U;
            const unsigned following_flags = tokenizer_flags_at(bytes, size, position,
                                                                 &following, &following_width);
            if ((following_flags & (Q36_CP_WHITESPACE | Q36_CP_LETTER_MARK |
                                    Q36_CP_NUMBER)) != 0U) break;
            position += following_width;
        }
        while (position < size) {
            uint32_t following = 0U; size_t following_width = 0U;
            (void)tokenizer_flags_at(bytes, size, position, &following, &following_width);
            if (following != '\r' && following != '\n') break;
            position += following_width;
        }
        return position;
    }

    size_t position = start, before_last = start, last_newline_end = 0U;
    size_t whitespace_count = 0U;
    while (position < size) {
        uint32_t following = 0U; size_t following_width = 0U;
        const unsigned following_flags = tokenizer_flags_at(bytes, size, position,
                                                             &following, &following_width);
        if ((following_flags & Q36_CP_WHITESPACE) == 0U) break;
        before_last = position;
        position += following_width;
        if (following == '\r' || following == '\n') last_newline_end = position;
        ++whitespace_count;
    }
    if (last_newline_end != 0U) return last_newline_end;
    if (whitespace_count > 1U && position < size) return before_last;
    return whitespace_count != 0U ? position : start + width;
}

static bool tokenizer_heap_less(const q36_tokenizer *tokenizer, uint32_t left, uint32_t right) {
    const q36_bpe_node *a = &tokenizer->nodes[left], *b = &tokenizer->nodes[right];
    return a->rank < b->rank || (a->rank == b->rank && left < right);
}

static void tokenizer_heap_swap(q36_tokenizer *tokenizer, uint32_t a, uint32_t b) {
    const uint32_t left = tokenizer->heap[a], right = tokenizer->heap[b];
    tokenizer->heap[a] = right; tokenizer->heap[b] = left;
    tokenizer->nodes[left].heap_position = b;
    tokenizer->nodes[right].heap_position = a;
}

static void tokenizer_heap_up(q36_tokenizer *tokenizer, uint32_t position) {
    while (position != 0U) {
        const uint32_t parent = (position - 1U) / 2U;
        if (!tokenizer_heap_less(tokenizer, tokenizer->heap[position], tokenizer->heap[parent]))
            break;
        tokenizer_heap_swap(tokenizer, position, parent);
        position = parent;
    }
}

static void tokenizer_heap_down(q36_tokenizer *tokenizer, uint32_t position) {
    for (;;) {
        const uint32_t left = position * 2U + 1U;
        if (left >= tokenizer->heap_size) return;
        const uint32_t right = left + 1U;
        uint32_t best = left;
        if (right < tokenizer->heap_size &&
            tokenizer_heap_less(tokenizer, tokenizer->heap[right], tokenizer->heap[left]))
            best = right;
        if (!tokenizer_heap_less(tokenizer, tokenizer->heap[best], tokenizer->heap[position]))
            return;
        tokenizer_heap_swap(tokenizer, position, best);
        position = best;
    }
}

static void tokenizer_heap_remove(q36_tokenizer *tokenizer, uint32_t node) {
    const uint32_t position = tokenizer->nodes[node].heap_position;
    if (position == UINT32_MAX) return;
    tokenizer->nodes[node].heap_position = UINT32_MAX;
    --tokenizer->heap_size;
    if (position == tokenizer->heap_size) return;
    tokenizer->heap[position] = tokenizer->heap[tokenizer->heap_size];
    tokenizer->nodes[tokenizer->heap[position]].heap_position = position;
    if (position != 0U && tokenizer_heap_less(tokenizer, tokenizer->heap[position],
                                              tokenizer->heap[(position - 1U) / 2U]))
        tokenizer_heap_up(tokenizer, position);
    else
        tokenizer_heap_down(tokenizer, position);
}

static void tokenizer_heap_insert(q36_tokenizer *tokenizer, uint32_t node) {
    const uint32_t position = tokenizer->heap_size++;
    tokenizer->heap[position] = node;
    tokenizer->nodes[node].heap_position = position;
    tokenizer_heap_up(tokenizer, position);
}

static void tokenizer_refresh_candidate(q36_tokenizer *tokenizer, const uint8_t *bytes,
                                        size_t byte_count, size_t window_start, uint32_t left) {
    (void)bytes; (void)byte_count; (void)window_start;
    tokenizer_heap_remove(tokenizer, left);
    q36_bpe_node *node = &tokenizer->nodes[left];
    node->rank = UINT32_MAX;
    if (node->next == UINT32_MAX) return;
    node->rank = tokenizer_merge_rank(tokenizer, node->token,
                                      tokenizer->nodes[node->next].token, NULL);
    if (node->rank != UINT32_MAX) tokenizer_heap_insert(tokenizer, left);
}

static q36_status tokenizer_window(q36_tokenizer *tokenizer, const uint8_t *bytes,
                                   size_t byte_count, size_t start, size_t end) {
    const size_t length = end - start;
    if (length == 0U || length > Q36_TOKENIZER_NODE_CAPACITY) return Q36_ERR_ARGUMENT;
    tokenizer->heap_size = 0U;
    for (uint32_t i = 0U; i < (uint32_t)length; ++i) {
        q36_bpe_node *node = &tokenizer->nodes[i];
        node->token = tokenizer->byte_tokens[bytes[start + i]];
        node->span = 1U;
        node->previous = i == 0U ? UINT32_MAX : i - 1U;
        node->next = i + 1U == (uint32_t)length ? UINT32_MAX : i + 1U;
        node->rank = UINT32_MAX;
        node->heap_position = UINT32_MAX;
    }
    for (uint32_t i = 0U; i + 1U < (uint32_t)length; ++i) {
        q36_bpe_node *node = &tokenizer->nodes[i];
        node->rank = tokenizer_merge_rank(tokenizer, node->token,
                                          tokenizer->nodes[i + 1U].token, NULL);
        if (node->rank != UINT32_MAX) tokenizer->heap[tokenizer->heap_size++] = i;
    }
    for (uint32_t i = tokenizer->heap_size / 2U; i > 0U; --i) tokenizer_heap_down(tokenizer, i - 1U);
    for (uint32_t i = 0U; i < tokenizer->heap_size; ++i)
        tokenizer->nodes[tokenizer->heap[i]].heap_position = i;

    while (tokenizer->heap_size != 0U) {
        const uint32_t left = tokenizer->heap[0];
        q36_bpe_node *left_node = &tokenizer->nodes[left];
        const uint32_t right = left_node->next;
        if (right == UINT32_MAX) return Q36_ERR_FORMAT;
        q36_bpe_node *right_node = &tokenizer->nodes[right];
        uint32_t merged = UINT32_MAX;
        if (tokenizer_merge_rank(tokenizer, left_node->token, right_node->token, &merged) ==
            UINT32_MAX) return Q36_ERR_FORMAT;
        tokenizer_heap_remove(tokenizer, right);
        tokenizer_heap_remove(tokenizer, left);
        left_node->token = merged;
        left_node->span += right_node->span;
        left_node->next = right_node->next;
        if (right_node->next != UINT32_MAX)
            tokenizer->nodes[right_node->next].previous = left;
        const uint32_t previous = left_node->previous;
        if (previous != UINT32_MAX)
            tokenizer_refresh_candidate(tokenizer, bytes, byte_count, start, previous);
        tokenizer_refresh_candidate(tokenizer, bytes, byte_count, start, left);
    }
    return Q36_OK;
}

q36_status q36_tokenizer_encode_internal(q36_tokenizer *tokenizer, const uint8_t *utf8,
                                         size_t byte_count, uint32_t *tokens,
                                         uint32_t capacity, uint32_t *token_count) {
    if (tokenizer == NULL || token_count == NULL || (byte_count != 0U && utf8 == NULL) ||
        (capacity != 0U && tokens == NULL) || byte_count > Q36_MAX_TEXT_INPUT_BYTES)
        return Q36_ERR_ARGUMENT;
    uint32_t output_count = 0U;
    size_t segment_start = 0U;
    while (segment_start < byte_count) {
        const size_t segment_end = tokenizer_qwen35_segment_end(utf8, byte_count, segment_start);
        if (segment_end <= segment_start || segment_end > byte_count) return Q36_ERR_FORMAT;
        size_t position = segment_start;
        while (position < segment_end) {
            const size_t committed_end = segment_end - position > Q36_TOKENIZER_WINDOW_BYTES ?
                position + Q36_TOKENIZER_WINDOW_BYTES : segment_end;
            const size_t lookahead = segment_end - committed_end > Q36_TOKENIZER_LOOKAHEAD_BYTES ?
                Q36_TOKENIZER_LOOKAHEAD_BYTES : segment_end - committed_end;
            const size_t loaded_end = committed_end + lookahead;
            q36_status status = tokenizer_window(tokenizer, utf8, byte_count, position, loaded_end);
            if (status != Q36_OK) return status;
            size_t byte_position = position;
            uint32_t node = 0U;
            while (node != UINT32_MAX) {
                const q36_bpe_node *item = &tokenizer->nodes[node];
                const size_t token_end = byte_position + item->span;
                if (loaded_end != segment_end && token_end > committed_end) break;
                if (tokens != NULL && output_count < capacity) tokens[output_count] = item->token;
                if (output_count == UINT32_MAX) return Q36_ERR_RANGE;
                ++output_count;
                byte_position = token_end;
                node = item->next;
            }
            if (byte_position == position) return Q36_ERR_FORMAT;
            position = byte_position;
        }
        segment_start = segment_end;
    }
    *token_count = output_count;
    return output_count > capacity ? Q36_ERR_RANGE : Q36_OK;
}

q36_status q36_tokenizer_piece_internal(q36_tokenizer *tokenizer, uint32_t token,
                                        uint8_t *bytes, uint32_t capacity,
                                        uint32_t *byte_count) {
    if (tokenizer == NULL) return Q36_ERR_ARGUMENT;
    q36_model adapter = {0};
    adapter.index = tokenizer->index;
    return q36_model_token_piece_bytes_internal(&adapter, token, bytes, capacity, byte_count);
}

q36_status q36_model_bind_tokenizer_internal(q36_model *model, q36_tokenizer *tokenizer) {
    if (model == NULL || tokenizer == NULL || model->tokenizer_borrowed) return Q36_ERR_ARGUMENT;
    for (uint64_t i = 0U; i < model->index.tokenizer_token_count; ++i)
        free(model->index.tokenizer_tokens[i]);
    for (uint64_t i = 0U; i < model->index.tokenizer_merge_count; ++i)
        free(model->index.tokenizer_merges[i]);
    free(model->index.tokenizer_tokens);
    free(model->index.tokenizer_merges);
    free(model->index.chat_template);
    free(model->vocab_slots);
    free(model->merge_slots);
    model->index.tokenizer_tokens = tokenizer->index.tokenizer_tokens;
    model->index.tokenizer_token_count = tokenizer->index.tokenizer_token_count;
    model->index.tokenizer_merges = tokenizer->index.tokenizer_merges;
    model->index.tokenizer_merge_count = tokenizer->index.tokenizer_merge_count;
    model->index.chat_template = tokenizer->index.chat_template;
    model->vocab_slots = tokenizer->vocab_slots;
    model->merge_slots = tokenizer->merge_slots;
    model->tokenizer_slot_count = tokenizer->slot_count;
    model->tokenizer_borrowed = true;
    return Q36_OK;
}

q36_status q36_model_token_piece(q36_model * model,uint32_t token,char * utf8,uint32_t capacity,uint32_t * byte_count){
    if(model==NULL||token>=Q36_VOCAB||byte_count==NULL||(capacity!=0U&&utf8==NULL))return Q36_ERR_ARGUMENT;
    uint32_t needed=0U;q36_status status=q36_model_token_piece_bytes_internal(model,token,NULL,0U,&needed);
    if(status!=Q36_ERR_RANGE&&status!=Q36_OK)return status;*byte_count=needed;
    if(needed>=capacity)return Q36_ERR_RANGE;
    status=q36_model_token_piece_bytes_internal(model,token,(uint8_t *)utf8,needed,&needed);
    if(status==Q36_OK)utf8[needed]='\0';return status;
}

static q36_status append_text_tokens(q36_model * model,const char * text,uint32_t * tokens,uint32_t capacity,uint32_t * used){
    uint32_t count=0U;q36_status status=q36_model_tokenize(model,text,tokens+*used,capacity-*used,&count);
    if(status==Q36_OK)*used+=count;return status;
}

q36_status q36_model_format_user_chat(q36_model * model,const char * prompt,uint32_t * tokens,
                                      uint32_t capacity,uint32_t * token_count){
    if(model==NULL||prompt==NULL||token_count==NULL||(capacity!=0U&&tokens==NULL))return Q36_ERR_ARGUMENT;
    const size_t body=strlen(prompt);if(body>SIZE_MAX-6U)return Q36_ERR_RANGE;char * user=malloc(body+6U);if(user==NULL)return Q36_ERR_MEMORY;
    memcpy(user,"user\n",5U);memcpy(user+5U,prompt,body);user[body+5U]='\0';
    uint32_t needed=0U,count=0U;q36_status status=q36_model_tokenize(model,user,NULL,0U,&count);if(status!=Q36_ERR_RANGE&&status!=Q36_OK){free(user);return status;}
    needed=1U+count+1U;uint32_t tail_count=0U;status=q36_model_tokenize(model,"\n",NULL,0U,&tail_count);if(status!=Q36_ERR_RANGE&&status!=Q36_OK){free(user);return status;}
    needed+=tail_count+1U;uint32_t assistant_count=0U;status=q36_model_tokenize(model,"assistant\n",NULL,0U,&assistant_count);
    if(status!=Q36_ERR_RANGE&&status!=Q36_OK){free(user);return status;}needed+=assistant_count;*token_count=needed;
    if(needed>capacity){free(user);return Q36_ERR_RANGE;}uint32_t used=0U;tokens[used++]=248045U;
    status=append_text_tokens(model,user,tokens,capacity,&used);if(status==Q36_OK)tokens[used++]=248046U;
    if(status==Q36_OK)status=append_text_tokens(model,"\n",tokens,capacity,&used);if(status==Q36_OK)tokens[used++]=248045U;
    if(status==Q36_OK)status=append_text_tokens(model,"assistant\n",tokens,capacity,&used);free(user);return status;
}

q36_status q36_model_get_metrics(q36_model * model,q36_metrics * metrics){if(model==NULL||metrics==NULL)return Q36_ERR_ARGUMENT;
    metrics->budget_bytes=model->budget_bytes;metrics->ledger_bytes=model->ledger_bytes;
    metrics->baseline_footprint=model->baseline_footprint;metrics->current_footprint=physical_footprint();
    metrics->peak_footprint=peak_physical_footprint();vm_statistics64_data_t vm={0};uint32_t page_size=0U;
    if(vm_snapshot(&vm,&page_size)){metrics->swapins_delta=vm.swapins-model->initial_swapins;metrics->swapouts_delta=vm.swapouts-model->initial_swapouts;
        metrics->pageouts_delta=vm.pageouts-model->initial_pageouts;metrics->throttled_pages_delta=(uint64_t)vm.throttled_count-model->initial_throttled;
        metrics->vm_free_pages=vm.free_count;metrics->vm_page_size=page_size;
    }else{metrics->swapins_delta=UINT64_MAX;metrics->swapouts_delta=UINT64_MAX;metrics->pageouts_delta=UINT64_MAX;
        metrics->throttled_pages_delta=UINT64_MAX;metrics->vm_free_pages=UINT64_MAX;metrics->vm_page_size=0U;}
    metrics->expert_cache_slots=model->expert_capacity;metrics->position=model->position;return Q36_OK;}

q36_status q36_model_resource_plan_internal(q36_model *model,
                                            q36_resource_plan_t *plan,
                                            uint32_t *physical_position,
                                            uint32_t *logical_rope_position,
                                            uint32_t *expert_slots_used) {
    if (model == NULL || plan == NULL || physical_position == NULL ||
        logical_rope_position == NULL || expert_slots_used == NULL) return Q36_ERR_ARGUMENT;
    *plan = model->resource_plan;
    *physical_position = model->position;
    *logical_rope_position = model->rope_position;
    *expert_slots_used = model->expert_used;
    return Q36_OK;
}

void q36_model_cancel(q36_model * model){if(model==NULL)return;atomic_store(&model->cancelled,true);
    if(!model->loader_mutex_initialized)return;pthread_mutex_lock(&model->loader_mutex);model->loader_cancel=true;
    for(uint32_t i=0U;i<model->loader_job_count;++i){q36_load_job * job=&model->loader_jobs[i];if(job->state==0U){
            job->prefix_status=Q36_ERR_CANCELLED;job->down_status=Q36_ERR_CANCELLED;
            job->prefix_ready=true;job->down_ready=true;job->worker=UINT32_MAX;job->state=2U;
            if(model->loader_remaining!=0U)--model->loader_remaining;}}
    pthread_cond_broadcast(&model->loader_done);pthread_cond_broadcast(&model->loader_work);pthread_mutex_unlock(&model->loader_mutex);}

void q36_model_clear_cancel_internal(q36_model *model) {
    if (model == NULL) return;
    atomic_store(&model->cancelled, false);
    if (model->loader_mutex_initialized) {
        pthread_mutex_lock(&model->loader_mutex);
        model->loader_cancel = false;
        pthread_mutex_unlock(&model->loader_mutex);
    }
}

q36_status q36_model_generation_state_internal(q36_model *model,
                                               const float **logits,
                                               uint32_t *vocabulary_size,
                                               uint32_t *eos_token) {
    if (model == NULL || logits == NULL || vocabulary_size == NULL || eos_token == NULL ||
        model->position == 0U || model->current_logits == nil) return Q36_ERR_ARGUMENT;
    *logits = (const float *)[model->current_logits contents];
    *vocabulary_size = Q36_VOCAB;
    *eos_token = model->index.eos_token_id;
    return Q36_OK;
}

q36_status q36_model_reset(q36_model * model) {
    if(model==NULL)return Q36_ERR_ARGUMENT;
    if(!begin_inference(model))return Q36_ERR_BUSY;
    for(uint32_t layer=0U;layer<Q36_LAYERS;++layer){
        if(model->conv_state[layer]!=nil)memset([model->conv_state[layer] contents],0,3U*Q36_QKV_WIDTH*sizeof(float));
        if(model->gdn_state[layer]!=nil)memset([model->gdn_state[layer] contents],0,32U*128U*128U*sizeof(float));
    }
    model->position=0U;model->rope_position=0U;model->current_logits=nil;
    atomic_store(&model->cancelled,false);
    if(model->loader_mutex_initialized){pthread_mutex_lock(&model->loader_mutex);model->loader_cancel=false;pthread_mutex_unlock(&model->loader_mutex);}
    end_inference(model);
    return Q36_OK;
}

static q36_status forward_token_impl(q36_model * model, uint32_t token, uint32_t * next_token) {
    if (model == NULL || next_token == NULL || token >= Q36_VOCAB ||
        model->position >= model->context_capacity) return Q36_ERR_ARGUMENT;
    if(atomic_load(&model->cancelled))return Q36_ERR_CANCELLED;
    if (model->resident != NULL) {
        return forward_resident_depth0(model, token, next_token);
    }
    float hidden[Q36_EMBED];
    float normalized[Q36_EMBED];
    float attention[Q36_EMBED];
    float moe[Q36_EMBED];
    float norm_weight[Q36_EMBED];
    q36_status status = embedding(model, token, hidden);
    char name[96];
    for (uint32_t layer = 0U; status == Q36_OK && layer < Q36_LAYERS; ++layer) {
        (void) snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", layer);
        status = read_f32(model, name, norm_weight, Q36_EMBED);
        if (status != Q36_OK) break;
        rms_norm(hidden, norm_weight, normalized, Q36_EMBED);
        status = (layer + 1U) % 4U == 0U
            ? layer_attention_depth0(model, layer, normalized, attention)
            : layer_gdn_depth0(model, layer, normalized, attention);
        for (uint32_t i = 0U; status == Q36_OK && i < Q36_EMBED; ++i) hidden[i] += attention[i];
        (void) snprintf(name, sizeof(name), "blk.%u.post_attention_norm.weight", layer);
        if (status == Q36_OK) status = read_f32(model, name, norm_weight, Q36_EMBED);
        if (status == Q36_OK) rms_norm(hidden, norm_weight, normalized, Q36_EMBED);
        if (status == Q36_OK) status = layer_moe(model, layer, normalized, moe);
        for (uint32_t i = 0U; status == Q36_OK && i < Q36_EMBED; ++i) hidden[i] += moe[i];
    }
    if (status == Q36_OK) status = read_f32(model, "output_norm.weight", norm_weight, Q36_EMBED);
    if (status == Q36_OK) rms_norm(hidden, norm_weight, normalized, Q36_EMBED);
    float *logits = (float *)[model->prefill[B_LOGITS] contents];
    if (status == Q36_OK) status = matvec(model, "output.weight", normalized, logits);
    if (status == Q36_OK) {
        uint32_t best = 0U;
        for (uint32_t i = 1U; i < Q36_VOCAB; ++i) if (logits[i] > logits[best]) best = i;
        *next_token = best;
    }
    return status;
}

q36_status q36_model_forward_token(q36_model * model, uint32_t token, uint32_t * next_token) {
    if(model==NULL)return Q36_ERR_ARGUMENT;
    if(!begin_inference(model))return Q36_ERR_BUSY;
    const q36_status status=forward_token_impl(model,token,next_token);
    end_inference(model);return status;
}

void q36_model_close(q36_model * model) {
    if (model == NULL) return;
    if(model->loader_mutex_initialized&&model->loader_done_initialized){pthread_mutex_lock(&model->loader_mutex);
        while(model->pending_publications!=0U)pthread_cond_wait(&model->loader_done,&model->loader_mutex);pthread_mutex_unlock(&model->loader_mutex);}
    if(model->loader_mutex_initialized&&model->loader_started!=0U){pthread_mutex_lock(&model->loader_mutex);model->loader_stop=true;
        pthread_cond_broadcast(&model->loader_work);pthread_mutex_unlock(&model->loader_mutex);
        for(uint32_t i=0U;i<model->loader_started;++i)(void)pthread_join(model->loader_threads[i],NULL);}
    if(model->loader_done_initialized)pthread_cond_destroy(&model->loader_done);
    if(model->loader_work_initialized)pthread_cond_destroy(&model->loader_work);
    if(model->loader_mutex_initialized)pthread_mutex_destroy(&model->loader_mutex);
    if (model->resident != NULL) {
        for (uint64_t item = 0U; item < model->index.tensor_count; ++item) [model->resident[item] release];
        free(model->resident);
    }
    for (uint32_t layer = 0U; layer < Q36_LAYERS; ++layer) {
        [model->conv_state[layer] release];
        [model->gdn_state[layer] release];
        [model->key_cache[layer] release];
        [model->value_cache[layer] release];
    }
    for (size_t item = 0U; item < sizeof(model->scratch) / sizeof(model->scratch[0]); ++item) {
        [model->scratch[item] release];
    }
    for(size_t item=0U;item<B_COUNT;++item)[model->prefill[item] release];
    if(model->expert_prefix_cache!=NULL)for(uint32_t i=0U;i<model->expert_capacity;++i)[model->expert_prefix_cache[i] release];
    if(model->expert_down_cache!=NULL)for(uint32_t i=0U;i<model->expert_capacity;++i)[model->expert_down_cache[i] release];
    free(model->expert_prefix_cache);free(model->expert_down_cache);[model->expert_cache_arguments release];
    [model->expert_cache_encoder release];[model->expert_cache_heap release];
    for(uint32_t i=0U;i<5U;++i)[model->stream_shared[i] release];
    free(model->expert_tags);free(model->expert_ages);free(model->expert_pins);free(model->expert_generations);free(model->expert_locations);
    if (model->tokenizer_borrowed) {
        model->vocab_slots = NULL; model->merge_slots = NULL;
        model->index.tokenizer_tokens = NULL; model->index.tokenizer_token_count = 0U;
        model->index.tokenizer_merges = NULL; model->index.tokenizer_merge_count = 0U;
        model->index.chat_template = NULL;
    }
    free(model->vocab_slots);free(model->merge_slots);
    for (int slot = 0; slot < 64; ++slot) [model->pipelines[slot] release];
    [model->stream_route_misses release];[model->stream_route_generations release];[model->stream_route_slots release];
    [model->gpu_expert_generations release];[model->gpu_expert_locations release];
    [model->queue release];
    [model->device release];
    q36_gguf_close(&model->index);
    free(model);
}

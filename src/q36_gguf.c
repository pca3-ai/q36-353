#include "q36_gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12
};

typedef struct q36_reader {
    int fd;
    uint64_t offset;
    uint64_t size;
} q36_reader;

static uint64_t name_hash(const char * name) {
    uint64_t hash=UINT64_C(1469598103934665603);
    for(const unsigned char * item=(const unsigned char *)name;*item!='\0';++item){hash^=*item;hash*=UINT64_C(1099511628211);}
    return hash;
}

static bool add_u64(uint64_t a, uint64_t b, uint64_t * result) {
    if (a > UINT64_MAX - b) {
        return false;
    }
    *result = a + b;
    return true;
}

static bool multiply_u64(uint64_t a, uint64_t b, uint64_t * result) {
    if (a != 0U && b > UINT64_MAX / a) {
        return false;
    }
    *result = a * b;
    return true;
}

static q36_status read_exact(q36_reader * reader, void * destination, size_t length) {
    uint64_t end = 0U;
    if (!add_u64(reader->offset, (uint64_t) length, &end) || end > reader->size) {
        return Q36_ERR_RANGE;
    }
    size_t complete = 0U;
    while (complete < length) {
        const ssize_t count = pread(reader->fd, (unsigned char *) destination + complete,
                                    length - complete, (off_t) (reader->offset + complete));
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Q36_ERR_IO;
        }
        if (count == 0) {
            return Q36_ERR_IO;
        }
        complete += (size_t) count;
    }
    reader->offset = end;
    return Q36_OK;
}

static q36_status skip_exact(q36_reader * reader, uint64_t length) {
    uint64_t end = 0U;
    if (!add_u64(reader->offset, length, &end) || end > reader->size) {
        return Q36_ERR_RANGE;
    }
    reader->offset = end;
    return Q36_OK;
}

static q36_status read_u32(q36_reader * reader, uint32_t * value) {
    return read_exact(reader, value, sizeof(*value));
}

static q36_status read_u64(q36_reader * reader, uint64_t * value) {
    return read_exact(reader, value, sizeof(*value));
}

static q36_status skip_string(q36_reader * reader) {
    uint64_t length = 0U;
    q36_status status = read_u64(reader, &length);
    return status == Q36_OK ? skip_exact(reader, length) : status;
}

static q36_status read_string(q36_reader * reader, char * text, size_t capacity) {
    uint64_t length = 0U;
    q36_status status = read_u64(reader, &length);
    if (status != Q36_OK) {
        return status;
    }
    if (capacity == 0U || length >= capacity) {
        return Q36_ERR_RANGE;
    }
    status = read_exact(reader, text, (size_t) length);
    if (status == Q36_OK) {
        text[length] = '\0';
    }
    return status;
}

static q36_status read_allocated_string(q36_reader * reader,char ** text){
    uint64_t length=0U;q36_status status=read_u64(reader,&length);
    if(status!=Q36_OK||length>SIZE_MAX-1U)return status==Q36_OK?Q36_ERR_RANGE:status;
    char * value=malloc((size_t)length+1U);if(value==NULL)return Q36_ERR_MEMORY;
    status=read_exact(reader,value,(size_t)length);if(status!=Q36_OK){free(value);return status;}
    value[length]='\0';*text=value;return Q36_OK;
}

static q36_status read_string_array(q36_reader * reader,char *** values,uint64_t * value_count){
    uint32_t element_type=0U;uint64_t count=0U;q36_status status=read_u32(reader,&element_type);
    if(status==Q36_OK)status=read_u64(reader,&count);if(status!=Q36_OK)return status;
    if(element_type!=GGUF_TYPE_STRING||count>SIZE_MAX/sizeof(char *))return Q36_ERR_FORMAT;
    char ** result=calloc((size_t)count,sizeof(*result));if(result==NULL)return Q36_ERR_MEMORY;
    uint64_t complete=0U;for(;complete<count;++complete){status=read_allocated_string(reader,&result[complete]);if(status!=Q36_OK)break;}
    if(status!=Q36_OK){for(uint64_t i=0U;i<complete;++i)free(result[i]);free(result);return status;}
    *values=result;*value_count=count;return Q36_OK;
}

static q36_status skip_value(q36_reader * reader, uint32_t type, unsigned depth) {
    static const uint8_t scalar_sizes[] = {1U, 1U, 2U, 2U, 4U, 4U, 4U, 1U};
    if (type <= GGUF_TYPE_BOOL) {
        return skip_exact(reader, scalar_sizes[type]);
    }
    if (type == GGUF_TYPE_STRING) {
        return skip_string(reader);
    }
    if (type >= GGUF_TYPE_UINT64 && type <= GGUF_TYPE_FLOAT64) {
        return skip_exact(reader, 8U);
    }
    if (type != GGUF_TYPE_ARRAY || depth >= 2U) {
        return Q36_ERR_FORMAT;
    }
    uint32_t element_type = 0U;
    uint64_t count = 0U;
    q36_status status = read_u32(reader, &element_type);
    if (status != Q36_OK) {
        return status;
    }
    status = read_u64(reader, &count);
    if (status != Q36_OK) {
        return status;
    }
    if (element_type <= GGUF_TYPE_BOOL) {
        uint64_t bytes = 0U;
        if (!multiply_u64(count, scalar_sizes[element_type], &bytes)) {
            return Q36_ERR_RANGE;
        }
        return skip_exact(reader, bytes);
    }
    if (element_type >= GGUF_TYPE_UINT64 && element_type <= GGUF_TYPE_FLOAT64) {
        uint64_t bytes = 0U;
        if (!multiply_u64(count, 8U, &bytes)) {
            return Q36_ERR_RANGE;
        }
        return skip_exact(reader, bytes);
    }
    for (uint64_t item = 0U; item < count; ++item) {
        status = skip_value(reader, element_type, depth + 1U);
        if (status != Q36_OK) {
            return status;
        }
    }
    return Q36_OK;
}

static q36_status tensor_byte_count(q36_tensor_info * tensor) {
    uint64_t elements = 1U;
    for (uint32_t dimension = 0U; dimension < tensor->dimension_count; ++dimension) {
        if (!multiply_u64(elements, tensor->dimensions[dimension], &elements)) {
            return Q36_ERR_RANGE;
        }
    }
    uint64_t block = 0U;
    uint64_t bytes = 0U;
    switch (tensor->type) {
        case 0U: block = 1U; bytes = 4U; break;
        case 1U: block = 1U; bytes = 2U; break;
        case 8U: block = 32U; bytes = 34U; break;
        case 12U: block = 256U; bytes = 144U; break;
        case 14U: block = 256U; bytes = 210U; break;
        default: return Q36_ERR_FORMAT;
    }
    if (elements % block != 0U || !multiply_u64(elements / block, bytes, &tensor->byte_count)) {
        return Q36_ERR_FORMAT;
    }
    return Q36_OK;
}

void q36_gguf_close(q36_gguf_index * index) {
    if (index == NULL) {
        return;
    }
    if (index->descriptor >= 0) {
        (void) close(index->descriptor);
    }
    free(index->tensors);
    for(uint64_t i=0U;i<index->tokenizer_token_count;++i)free(index->tokenizer_tokens[i]);
    for(uint64_t i=0U;i<index->tokenizer_merge_count;++i)free(index->tokenizer_merges[i]);
    free(index->tokenizer_tokens);free(index->tokenizer_merges);free(index->chat_template);
    free(index->name_slots);
    memset(index, 0, sizeof(*index));
    index->descriptor = -1;
}

q36_status q36_gguf_open(const char * path, q36_gguf_index * index) {
    if (path == NULL || index == NULL) {
        return Q36_ERR_ARGUMENT;
    }
    memset(index, 0, sizeof(*index));
    index->descriptor = -1;
    const int descriptor = open(path, O_RDONLY);
    if (descriptor < 0) {
        return Q36_ERR_IO;
    }
    struct stat information;
    if (fstat(descriptor, &information) != 0 || information.st_size < 0) {
        (void) close(descriptor);
        return Q36_ERR_IO;
    }
    index->descriptor = descriptor;
    index->file_size = (uint64_t) information.st_size;
    index->alignment = 32U;
    q36_reader reader = { descriptor, 0U, index->file_size };
    uint32_t magic = 0U;
    uint32_t version = 0U;
    q36_status status = read_u32(&reader, &magic);
    if (status == Q36_OK) status = read_u32(&reader, &version);
    if (status == Q36_OK) status = read_u64(&reader, &index->tensor_count);
    if (status == Q36_OK) status = read_u64(&reader, &index->metadata_count);
    if (status != Q36_OK || magic != 0x46554747U || version != 3U ||
        index->tensor_count == 0U || index->tensor_count > 100000U || index->metadata_count > 1000000U) {
        q36_gguf_close(index);
        return Q36_ERR_FORMAT;
    }
    for (uint64_t item = 0U; item < index->metadata_count; ++item) {
        char key[128];
        status = read_string(&reader, key, sizeof(key));
        uint32_t type = 0U;
        if (status == Q36_OK) status = read_u32(&reader, &type);
        if (status != Q36_OK) break;
        if (strcmp(key, "general.alignment") == 0 && type == GGUF_TYPE_UINT32) {
            status = read_u32(&reader, &index->alignment);
        } else if(strcmp(key,"tokenizer.ggml.tokens")==0&&type==GGUF_TYPE_ARRAY){
            status=read_string_array(&reader,&index->tokenizer_tokens,&index->tokenizer_token_count);
        } else if(strcmp(key,"tokenizer.ggml.merges")==0&&type==GGUF_TYPE_ARRAY){
            status=read_string_array(&reader,&index->tokenizer_merges,&index->tokenizer_merge_count);
        } else if(strcmp(key,"tokenizer.chat_template")==0&&type==GGUF_TYPE_STRING){
            status=read_allocated_string(&reader,&index->chat_template);
        } else if(strcmp(key,"tokenizer.ggml.bos_token_id")==0&&type==GGUF_TYPE_UINT32){
            status=read_u32(&reader,&index->bos_token_id);
        } else if(strcmp(key,"tokenizer.ggml.eos_token_id")==0&&type==GGUF_TYPE_UINT32){
            status=read_u32(&reader,&index->eos_token_id);
        } else {
            status = skip_value(&reader, type, 0U);
        }
        if (status != Q36_OK) break;
    }
    if (status != Q36_OK || index->alignment == 0U ||
        (index->alignment & (index->alignment - 1U)) != 0U) {
        q36_gguf_close(index);
        return Q36_ERR_FORMAT;
    }
    if (index->tensor_count > SIZE_MAX / sizeof(*index->tensors)) {
        q36_gguf_close(index);
        return Q36_ERR_RANGE;
    }
    index->tensors = calloc((size_t) index->tensor_count, sizeof(*index->tensors));
    if (index->tensors == NULL) {
        q36_gguf_close(index);
        return Q36_ERR_MEMORY;
    }
    for (uint64_t item = 0U; item < index->tensor_count; ++item) {
        q36_tensor_info * tensor = &index->tensors[item];
        status = read_string(&reader, tensor->name, sizeof(tensor->name));
        if (status == Q36_OK) status = read_u32(&reader, &tensor->dimension_count);
        if (status != Q36_OK || tensor->dimension_count == 0U || tensor->dimension_count > Q36_GGUF_MAX_DIMS) {
            status = Q36_ERR_FORMAT;
            break;
        }
        for (uint32_t dimension = 0U; dimension < tensor->dimension_count; ++dimension) {
            status = read_u64(&reader, &tensor->dimensions[dimension]);
            if (status != Q36_OK || tensor->dimensions[dimension] == 0U) break;
        }
        if (status == Q36_OK) status = read_u32(&reader, &tensor->type);
        if (status == Q36_OK) status = read_u64(&reader, &tensor->relative_offset);
        if (status == Q36_OK) status = tensor_byte_count(tensor);
        if (status != Q36_OK || tensor->relative_offset % index->alignment != 0U) break;
    }
    uint64_t aligned = 0U;
    if (status == Q36_OK && add_u64(reader.offset, index->alignment - 1U, &aligned)) {
        index->data_offset = aligned & ~((uint64_t) index->alignment - 1U);
    } else {
        status = Q36_ERR_RANGE;
    }
    for (uint64_t item = 0U; status == Q36_OK && item < index->tensor_count; ++item) {
        uint64_t absolute = 0U;
        uint64_t end = 0U;
        if (!add_u64(index->data_offset, index->tensors[item].relative_offset, &absolute) ||
            !add_u64(absolute, index->tensors[item].byte_count, &end) || end > index->file_size) {
            status = Q36_ERR_RANGE;
        }
    }
    uint32_t slot_count=1U;
    while(status==Q36_OK && (uint64_t)slot_count<index->tensor_count*2U){
        if(slot_count>UINT32_MAX/2U){status=Q36_ERR_RANGE;break;}slot_count*=2U;
    }
    if(status==Q36_OK){index->name_slots=calloc(slot_count,sizeof(*index->name_slots));
        if(index->name_slots==NULL)status=Q36_ERR_MEMORY;else index->name_slot_count=slot_count;}
    for(uint32_t item=0U;status==Q36_OK && (uint64_t)item<index->tensor_count;++item){
        uint32_t slot=(uint32_t)(name_hash(index->tensors[item].name)&(uint64_t)(slot_count-1U));
        while(index->name_slots[slot]!=0U)slot=(slot+1U)&(slot_count-1U);
        index->name_slots[slot]=item+1U;
    }
    if (status != Q36_OK) {
        q36_gguf_close(index);
    }
    return status;
}

const q36_tensor_info * q36_gguf_find(const q36_gguf_index * index, const char * name) {
    if (index == NULL || name == NULL) {
        return NULL;
    }
    if(index->name_slots==NULL||index->name_slot_count==0U)return NULL;
    uint32_t slot=(uint32_t)(name_hash(name)&(uint64_t)(index->name_slot_count-1U));
    for(uint32_t probe=0U;probe<index->name_slot_count;++probe){const uint32_t item=index->name_slots[slot];
        if(item==0U)return NULL;if(strcmp(index->tensors[item-1U].name,name)==0)return &index->tensors[item-1U];
        slot=(slot+1U)&(index->name_slot_count-1U);}
    return NULL;
}

const char * q36_status_string(q36_status status) {
    switch (status) {
        case Q36_OK: return "ok";
        case Q36_ERR_ARGUMENT: return "invalid argument";
        case Q36_ERR_IO: return "I/O failure";
        case Q36_ERR_FORMAT: return "invalid or unsupported GGUF";
        case Q36_ERR_RANGE: return "range overflow or truncation";
        case Q36_ERR_MEMORY: return "allocation failure";
        case Q36_ERR_UNSUPPORTED: return "unsupported configuration";
        case Q36_ERR_CANCELLED: return "cancelled";
        case Q36_ERR_BUSY: return "concurrent inference rejected";
    }
    return "unknown status";
}

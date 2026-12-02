#ifndef Q36_GGUF_H
#define Q36_GGUF_H

#include <stddef.h>
#include <stdint.h>

#define Q36_GGUF_MAX_DIMS 4U
#define Q36_GGUF_MAX_NAME 128U

typedef enum q36_status {
    Q36_OK = 0,
    Q36_ERR_ARGUMENT,
    Q36_ERR_IO,
    Q36_ERR_FORMAT,
    Q36_ERR_RANGE,
    Q36_ERR_MEMORY,
    Q36_ERR_UNSUPPORTED,
    Q36_ERR_CANCELLED,
    Q36_ERR_BUSY
} q36_status;

typedef struct q36_tensor_info {
    char name[Q36_GGUF_MAX_NAME];
    uint64_t dimensions[Q36_GGUF_MAX_DIMS];
    uint64_t relative_offset;
    uint64_t byte_count;
    uint32_t dimension_count;
    uint32_t type;
} q36_tensor_info;

typedef struct q36_gguf_index {
    int descriptor;
    uint64_t file_size;
    uint64_t data_offset;
    uint64_t metadata_count;
    uint64_t tensor_count;
    uint32_t alignment;
    q36_tensor_info * tensors;
    uint32_t * name_slots;
    uint32_t name_slot_count;
    char ** tokenizer_tokens;
    uint64_t tokenizer_token_count;
    char ** tokenizer_merges;
    uint64_t tokenizer_merge_count;
    char * chat_template;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
} q36_gguf_index;

q36_status q36_gguf_open(const char * path, q36_gguf_index * index);
void q36_gguf_close(q36_gguf_index * index);
const q36_tensor_info * q36_gguf_find(const q36_gguf_index * index, const char * name);
const char * q36_status_string(q36_status status);

#endif

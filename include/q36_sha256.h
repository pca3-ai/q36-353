#ifndef Q36_SHA256_H
#define Q36_SHA256_H

#include <stdint.h>

#include "q36_gguf.h"

q36_status q36_sha256_fd(int descriptor, uint8_t digest[32]);

#endif

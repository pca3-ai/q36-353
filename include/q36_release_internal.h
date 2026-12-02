#ifndef Q36_RELEASE_INTERNAL_H
#define Q36_RELEASE_INTERNAL_H

#include "q36.h"

#include <stdbool.h>
#include <stdint.h>

enum { Q36_RELEASE_ARTIFACT_COUNT = 3 };

typedef struct q36_release_artifacts {
    int directory_fd;
    int manifest_fd;
    int artifact_fds[Q36_RELEASE_ARTIFACT_COUNT];
} q36_release_artifacts;

q36_status_t q36_release_verify(const char *directory,
                                q36_release_artifacts *artifacts,
                                q36_diagnostic_t *diagnostic);
void q36_release_close(q36_release_artifacts *artifacts);
q36_status_t q36_release_write_receipt(const char *directory,
                                       q36_diagnostic_t *diagnostic);

extern const uint8_t q36_release_manifest_sha256[32];
extern const uint8_t q36_release_language_sha256[32];
extern const uint8_t q36_release_projector_sha256[32];
extern const char q36_release_build_id[];
extern const char q36_release_language_revision[];
extern const char q36_release_source_revision[];

#endif

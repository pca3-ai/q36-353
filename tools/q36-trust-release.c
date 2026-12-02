#include "q36_release_internal.h"

#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        (void)fprintf(stderr, "usage: q36-trust-release ABSOLUTE_RELEASE_DIRECTORY\n");
        return 2;
    }
    q36_diagnostic_t diagnostic = {0};
    const q36_status_t status = q36_release_write_receipt(argv[1], &diagnostic);
    if (status != Q36_STATUS_OK) {
        (void)fprintf(stderr, "q36-trust-release: %s (stage=%u system=%d)\n",
                      diagnostic.message, (unsigned)diagnostic.stage, diagnostic.system_code);
        return 1;
    }
    return 0;
}

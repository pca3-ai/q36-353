#include "q36_release_internal.h"
#include "q36_sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

const char q36_release_build_id[] = "q36-inference-library-v1-2026-09-24-r9";
const char q36_release_language_revision[] = "3d8df365c4f151fb00629e8d9f2a2b6a4f8b441a";
const char q36_release_source_revision[] = "0f1684b24c35b538d77aae39ecc8061f3626cb61";
const uint8_t q36_release_manifest_sha256[32] = {
    0xeb,0xac,0xe3,0x71,0xe1,0x73,0xe6,0x6c,0xa7,0x90,0x36,0xb0,0xe0,0x1e,0x71,0xe2,
    0x91,0xc9,0x70,0x73,0x4a,0x97,0x1b,0x52,0xfe,0xd0,0xbe,0x55,0x95,0x0e,0xa4,0x8d
};
const uint8_t q36_release_language_sha256[32] = {
    0x67,0x1e,0x47,0xe0,0xec,0x53,0xc6,0x65,0xd0,0x48,0xb9,0x8c,0x3e,0xcb,0xfd,0x52,
    0x36,0xb5,0xca,0x9c,0x3e,0x02,0xed,0x19,0xfc,0x8f,0x81,0xf7,0xb8,0x51,0x40,0xc7
};
const uint8_t q36_release_projector_sha256[32] = {
    0x90,0x4c,0xbf,0x8c,0x8e,0x87,0x62,0x20,0x06,0x6a,0xb3,0xbf,0x67,0x6c,0x7e,0xfa,
    0x40,0xf3,0xda,0x37,0x22,0x76,0xfd,0xaf,0x8b,0x01,0xd2,0xfb,0x2a,0x37,0xa5,0x1d
};
static const uint8_t q36_release_metal_sha256[32] = {
    0x7a,0x1c,0x79,0x14,0x99,0x1e,0x44,0x64,0x7c,0xdd,0x3b,0x1e,0x1f,0x76,0x36,0x90,
    0x6e,0xf1,0xfb,0x0d,0x9c,0x15,0xfd,0x2a,0xa7,0x6b,0x12,0x1b,0xbb,0x00,0x41,0xce
};

typedef struct q36_receipt_entry {
    uint64_t device, inode, size, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
    uint8_t sha256[32];
} q36_receipt_entry;

typedef struct q36_receipt {
    uint8_t magic[8];
    uint32_t version;
    uint32_t entry_count;
    uint8_t manifest_sha256[32];
    q36_receipt_entry entries[Q36_RELEASE_ARTIFACT_COUNT];
} q36_receipt;

static const char *const artifact_names[Q36_RELEASE_ARTIFACT_COUNT] = {
    "Qwen3.6-35B-A3B-Q4_K_M.gguf",
    "mmproj-Qwen3.6-35B-A3B-Q8_0.gguf",
    "q36_decode.metal"
};
static const uint64_t artifact_sizes[Q36_RELEASE_ARTIFACT_COUNT] = {
    UINT64_C(20419565568), UINT64_C(614194304), UINT64_C(88218)
};
static const uint8_t *const artifact_digests[Q36_RELEASE_ARTIFACT_COUNT] = {
    q36_release_language_sha256, q36_release_projector_sha256, q36_release_metal_sha256
};

static q36_status_t fail(q36_diagnostic_t *diagnostic, q36_status_t status,
                         q36_stage_t stage, int code, uint64_t required,
                         uint64_t available, const char *message) {
    if (diagnostic != NULL) {
        memset(diagnostic, 0, sizeof(*diagnostic));
        diagnostic->status = status;
        diagnostic->stage = stage;
        diagnostic->system_code = code;
        diagnostic->required_bytes = required;
        diagnostic->available_bytes = available;
        (void)snprintf(diagnostic->message, sizeof(diagnostic->message), "%s", message);
    }
    return status;
}

static q36_stage_t artifact_stage(unsigned index) {
    return index == 0U ? Q36_STAGE_LANGUAGE_ARTIFACT :
           index == 1U ? Q36_STAGE_VISION_ARTIFACT : Q36_STAGE_METAL_RESOURCE;
}

static void receipt_entry_from_stat(q36_receipt_entry *entry, const struct stat *value,
                                    const uint8_t digest[32]) {
    entry->device = (uint64_t)value->st_dev;
    entry->inode = (uint64_t)value->st_ino;
    entry->size = (uint64_t)value->st_size;
    entry->mtime_sec = (uint64_t)value->st_mtimespec.tv_sec;
    entry->mtime_nsec = (uint64_t)value->st_mtimespec.tv_nsec;
    entry->ctime_sec = (uint64_t)value->st_ctimespec.tv_sec;
    entry->ctime_nsec = (uint64_t)value->st_ctimespec.tv_nsec;
    memcpy(entry->sha256, digest, 32U);
}

static bool receipt_entry_matches(const q36_receipt_entry *entry, const struct stat *value,
                                  const uint8_t digest[32]) {
    q36_receipt_entry actual = {0};
    receipt_entry_from_stat(&actual, value, digest);
    return memcmp(entry, &actual, sizeof(actual)) == 0;
}

void q36_release_close(q36_release_artifacts *artifacts) {
    if (artifacts == NULL) return;
    if (artifacts->manifest_fd >= 0) (void)close(artifacts->manifest_fd);
    for (unsigned i = 0U; i < Q36_RELEASE_ARTIFACT_COUNT; ++i)
        if (artifacts->artifact_fds[i] >= 0) (void)close(artifacts->artifact_fds[i]);
    if (artifacts->directory_fd >= 0) (void)close(artifacts->directory_fd);
    artifacts->directory_fd = -1;
    artifacts->manifest_fd = -1;
    for (unsigned i = 0U; i < Q36_RELEASE_ARTIFACT_COUNT; ++i) artifacts->artifact_fds[i] = -1;
}

static q36_status_t q36_release_verify_impl(const char *directory,
                                            q36_release_artifacts *artifacts,
                                            bool permit_receipt,
                                            q36_diagnostic_t *diagnostic) {
    if (directory == NULL || artifacts == NULL)
        return fail(diagnostic, Q36_STATUS_INVALID_ARGUMENT, Q36_STAGE_MANIFEST, 0U, 0U, 0U,
                    "release directory and artifact output are required");
    memset(artifacts, 0, sizeof(*artifacts));
    artifacts->directory_fd = -1;
    artifacts->manifest_fd = -1;
    for (unsigned i = 0U; i < Q36_RELEASE_ARTIFACT_COUNT; ++i) artifacts->artifact_fds[i] = -1;
    artifacts->directory_fd = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (artifacts->directory_fd < 0)
        return fail(diagnostic, Q36_STATUS_IO, Q36_STAGE_MANIFEST, errno, 0U, 0U,
                    "release directory could not be opened");
    artifacts->manifest_fd = openat(artifacts->directory_fd, "q36-release-manifest.json",
                                    O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (artifacts->manifest_fd < 0) {
        const int code = errno; q36_release_close(artifacts);
        return fail(diagnostic, Q36_STATUS_IO, Q36_STAGE_MANIFEST, code, 0U, 0U,
                    "matched release manifest is missing or unreadable");
    }
    struct stat manifest_stat = {0};
    uint8_t digest[32];
    if (fstat(artifacts->manifest_fd, &manifest_stat) != 0) {
        const int code = errno; q36_release_close(artifacts);
        return fail(diagnostic, Q36_STATUS_IO, Q36_STAGE_MANIFEST, code, 0U, 0U,
                    "matched release manifest metadata could not be read");
    }
    const q36_status manifest_hash_status = q36_sha256_fd(artifacts->manifest_fd, digest);
    if (manifest_hash_status != Q36_OK) {
        const int code = errno; q36_release_close(artifacts);
        return fail(diagnostic, Q36_STATUS_IO, Q36_STAGE_MANIFEST, code,
                    UINT64_C(1272), 0U, "matched release manifest could not be hashed");
    }
    if ((uint64_t)manifest_stat.st_size != UINT64_C(1272) ||
        memcmp(digest, q36_release_manifest_sha256, 32U) != 0) {
        const uint64_t actual = manifest_stat.st_size < 0 ? 0U : (uint64_t)manifest_stat.st_size;
        q36_release_close(artifacts);
        return fail(diagnostic, Q36_STATUS_ARTIFACT_MISMATCH, Q36_STAGE_MANIFEST, 0U,
                    UINT64_C(1272), actual, "matched release manifest identity is incorrect");
    }
    struct stat artifact_stats[Q36_RELEASE_ARTIFACT_COUNT];
    for (unsigned i = 0U; i < Q36_RELEASE_ARTIFACT_COUNT; ++i) {
        artifacts->artifact_fds[i] = openat(artifacts->directory_fd, artifact_names[i],
                                            O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (artifacts->artifact_fds[i] < 0) {
            const int code = errno; const q36_stage_t stage = artifact_stage(i);
            q36_release_close(artifacts);
            return fail(diagnostic, Q36_STATUS_IO, stage, code, artifact_sizes[i], 0U,
                        "required matched-release artifact is missing or unreadable");
        }
        if (fstat(artifacts->artifact_fds[i], &artifact_stats[i]) != 0) {
            const int code = errno; const q36_stage_t stage = artifact_stage(i);
            q36_release_close(artifacts);
            return fail(diagnostic, Q36_STATUS_IO, stage, code, artifact_sizes[i], 0U,
                        "required artifact metadata could not be read");
        }
        const uint64_t actual = artifact_stats[i].st_size < 0 ? 0U : (uint64_t)artifact_stats[i].st_size;
        if (!S_ISREG(artifact_stats[i].st_mode) || actual != artifact_sizes[i]) {
            const q36_stage_t stage = artifact_stage(i); q36_release_close(artifacts);
            return fail(diagnostic, Q36_STATUS_ARTIFACT_MISMATCH, stage, 0U,
                        artifact_sizes[i], actual, "required artifact size or file type is incorrect");
        }
    }
    q36_receipt receipt = {0};
    const int receipt_fd = permit_receipt ?
        openat(artifacts->directory_fd, ".q36-trust-receipt",
               O_RDONLY | O_CLOEXEC | O_NOFOLLOW) : -1;
    bool receipt_valid = false;
    if (permit_receipt && receipt_fd >= 0) {
        const ssize_t got = pread(receipt_fd, &receipt, sizeof(receipt), 0);
        (void)close(receipt_fd);
        receipt_valid = got == (ssize_t)sizeof(receipt) &&
            memcmp(receipt.magic, "Q36TRST", 8U) == 0 && receipt.version == 1U &&
            receipt.entry_count == Q36_RELEASE_ARTIFACT_COUNT &&
            memcmp(receipt.manifest_sha256, q36_release_manifest_sha256, 32U) == 0;
        for (unsigned i = 0U; receipt_valid && i < Q36_RELEASE_ARTIFACT_COUNT; ++i)
            receipt_valid = receipt_entry_matches(&receipt.entries[i], &artifact_stats[i],
                                                   artifact_digests[i]);
    }
    if (!receipt_valid) {
        static const unsigned verification_order[Q36_RELEASE_ARTIFACT_COUNT] = {2U, 1U, 0U};
        for (unsigned item = 0U; item < Q36_RELEASE_ARTIFACT_COUNT; ++item) {
            const unsigned i = verification_order[item];
            const q36_status hash_status = q36_sha256_fd(artifacts->artifact_fds[i], digest);
            if (hash_status != Q36_OK || memcmp(digest, artifact_digests[i], 32U) != 0) {
                const q36_stage_t stage = artifact_stage(i); q36_release_close(artifacts);
                return fail(diagnostic, hash_status == Q36_OK ? Q36_STATUS_ARTIFACT_MISMATCH : Q36_STATUS_IO,
                            stage, hash_status == Q36_OK ? 0 : errno, artifact_sizes[i], artifact_sizes[i],
                            hash_status == Q36_OK ? "required artifact digest is incorrect" :
                                                   "required artifact could not be hashed");
            }
        }
    }
    if (diagnostic != NULL) memset(diagnostic, 0, sizeof(*diagnostic));
    return Q36_STATUS_OK;
}

q36_status_t q36_release_verify(const char *directory, q36_release_artifacts *artifacts,
                                q36_diagnostic_t *diagnostic) {
    return q36_release_verify_impl(directory, artifacts, true, diagnostic);
}

q36_status_t q36_release_write_receipt(const char *directory, q36_diagnostic_t *diagnostic) {
    q36_release_artifacts artifacts;
    q36_status_t status = q36_release_verify_impl(directory, &artifacts, false, diagnostic);
    if (status != Q36_STATUS_OK) return status;
    q36_receipt receipt = {0};
    memcpy(receipt.magic, "Q36TRST", 8U);
    receipt.version = 1U;
    receipt.entry_count = Q36_RELEASE_ARTIFACT_COUNT;
    memcpy(receipt.manifest_sha256, q36_release_manifest_sha256, 32U);
    for (unsigned i = 0U; i < Q36_RELEASE_ARTIFACT_COUNT; ++i) {
        struct stat value = {0};
        if (fstat(artifacts.artifact_fds[i], &value) != 0) {
            const int code = errno; q36_release_close(&artifacts);
            return fail(diagnostic, Q36_STATUS_IO, artifact_stage(i), code, 0U, 0U,
                        "trusted-installation receipt metadata could not be read");
        }
        receipt_entry_from_stat(&receipt.entries[i], &value, artifact_digests[i]);
    }
    const int output = openat(artifacts.directory_fd, ".q36-trust-receipt.tmp",
                              O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (output < 0) {
        const int code = errno; q36_release_close(&artifacts);
        return fail(diagnostic, Q36_STATUS_IO, Q36_STAGE_MANIFEST, code, sizeof(receipt), 0U,
                    "trusted-installation receipt could not be created");
    }
    size_t complete = 0U;
    while (complete < sizeof(receipt)) {
        const ssize_t wrote = write(output, (const uint8_t *)&receipt + complete,
                                    sizeof(receipt) - complete);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) break;
        complete += (size_t)wrote;
    }
    int saved = errno;
    bool synced = false;
    if (complete == sizeof(receipt)) {
        synced = fsync(output) == 0;
        if (!synced) saved = errno;
    }
    (void)close(output);
    if (!synced || renameat(artifacts.directory_fd, ".q36-trust-receipt.tmp",
                            artifacts.directory_fd, ".q36-trust-receipt") != 0 ||
        fsync(artifacts.directory_fd) != 0) {
        const int code = synced ? errno : saved;
        (void)unlinkat(artifacts.directory_fd, ".q36-trust-receipt.tmp", 0);
        q36_release_close(&artifacts);
        return fail(diagnostic, Q36_STATUS_IO, Q36_STAGE_MANIFEST, code, sizeof(receipt), 0U,
                    "trusted-installation receipt could not be committed");
    }
    q36_release_close(&artifacts);
    if (diagnostic != NULL) memset(diagnostic, 0, sizeof(*diagnostic));
    return Q36_STATUS_OK;
}

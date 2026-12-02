SHELL := /bin/sh
CC := xcrun clang
PYTHON ?= python3

include q36-release.lock

Q36_RELEASE ?= $(CURDIR)/q36-release
LIB_CFLAGS := -std=c17 -O3 -Wall -Wextra -Wpedantic -Wconversion -Werror -Iinclude
APP_CFLAGS := -std=c17 -fobjc-arc -fblocks -O2 -Wall -Wextra -Wpedantic -Wconversion -Werror -Wno-gnu-conditional-omitted-operand -Iinclude
LIB_FRAMEWORKS := -framework Foundation -framework Metal
APP_FRAMEWORKS := $(LIB_FRAMEWORKS) -framework Network -framework ImageIO -framework CoreGraphics
LIB_OBJECTS := $(addprefix build/,q36_gguf.o q36_sha256.o q36_release.o q36_sampler.o q36_engine.o q36_vision.o q36_api.o)

.PHONY: all check verify-baseline setup-model release model-check acceptance package clean
.DELETE_ON_ERROR:

all: build/q36-local

build:
	mkdir -p $@

build/%.o: src/%.c Makefile | build
	$(CC) $(LIB_CFLAGS) -MMD -MP -c $< -o $@

build/q36_engine.o build/q36_vision.o: PRODUCTION := -DQ36_PRODUCTION
build/%.o: src/%.m Makefile | build
	$(CC) $(LIB_CFLAGS) $(PRODUCTION) -fno-objc-arc -MMD -MP -c $< -o $@

build/libq36.a: $(LIB_OBJECTS)
	ZERO_AR_DATE=1 xcrun ar rcs $@ $^

build/q36-local: src/q36_local.m include/q36.h build/libq36.a Makefile
	$(CC) $(APP_CFLAGS) $< build/libq36.a $(APP_FRAMEWORKS) -o $@

build/q36-local-self-test: src/q36_local.m include/q36.h build/libq36.a Makefile
	$(CC) $(APP_CFLAGS) -DQ36_SELF_TEST=1 $< build/libq36.a $(APP_FRAMEWORKS) -o $@

build/q36-trust-release: tools/q36-trust-release.c build/q36_release.o build/q36_sha256.o Makefile
	$(CC) $(LIB_CFLAGS) $< build/q36_release.o build/q36_sha256.o -o $@

build/q36-attention-softmax-fixture: tests/q36-attention-softmax-fixture.m Makefile | build
	$(CC) $(LIB_CFLAGS) -fno-objc-arc $< $(LIB_FRAMEWORKS) -o $@

build/q36-%: tests/q36-%.c build/libq36.a Makefile
	$(CC) $(LIB_CFLAGS) $< build/libq36.a $(LIB_FRAMEWORKS) -o $@

check: build/q36-local build/q36-local-self-test build/q36-sampler-fixtures build/q36-memory-budget build/q36-attention-softmax-fixture
	./build/q36-local-self-test --self-test
	./build/q36-sampler-fixtures
	./build/q36-memory-budget
	./build/q36-attention-softmax-fixture kernels/q36_decode.metal

verify-baseline: build/q36-local
	@printf '%s  %s\n' "$(header_sha256)" include/q36.h "$(repro_archive_sha256)" build/libq36.a \
		"$(manifest_sha256)" release/q36-release-manifest.json "$(metal_sha256)" kernels/q36_decode.metal \
		"$(executable_sha256)" build/q36-local | shasum -a 256 -c -

setup-model: MODEL_ARTIFACT_DIRECTORY ?= $(CURDIR)/model-artifacts
setup-model: build/libq36.a build/q36-trust-release
	sh tools/setup-model.sh "$(MODEL_ARTIFACT_DIRECTORY)" "$(Q36_RELEASE)"

release: build/libq36.a build/q36-trust-release
	sh tools/build-static-release.sh "$(MODEL_ARTIFACT_DIRECTORY)" "$(Q36_RELEASE)"

model-check: build/q36-vision-fixture build/q36-prefill-workspace
	./build/q36-vision-fixture "$(Q36_RELEASE)/mmproj-Qwen3.6-35B-A3B-Q8_0.gguf"
	./build/q36-prefill-workspace "$(Q36_RELEASE)"

acceptance: build/q36-local
	$(PYTHON) tests/acceptance.py --executable build/q36-local --release-dir "$(Q36_RELEASE)"

package: build/q36-local
	@test -n "$(PACKAGE_DIR)" || { echo "PACKAGE_DIR is required" >&2; exit 1; }
	@test -f "$(Q36_RELEASE)/.q36-trust-receipt" && test ! -w "$(Q36_RELEASE)" || \
		{ echo "Q36_RELEASE must be an assembled, read-only release" >&2; exit 1; }
	mkdir -p "$(PACKAGE_DIR)/bin"
	@set -e; temp=$$(mktemp "$(PACKAGE_DIR)/bin/.q36-local.XXXXXXXX"); \
		trap 'rm -f "$$temp"' EXIT; trap 'exit 1' HUP INT TERM; \
		install -m 0755 build/q36-local "$$temp"; \
		mv -f "$$temp" "$(PACKAGE_DIR)/bin/q36-local"

clean:
	rm -rf build

-include $(LIB_OBJECTS:.o=.d)

# q36-353

q36-353 is a PCA³ educational reference implementation for local Qwen3.6
inference on Apple Silicon. This tree includes the q36 inference library, its
Metal kernels, and the application. The executable is named `q36-local` and provides:

- an interactive streaming `chat` command;
- an OpenAI-compatible `serve` command for Chat Completions;
- reasoning/final-answer separation;
- client-defined tool-call transport without arbitrary tool execution;
- PNG/JPEG still-image input; and
- explicit memory and context controls.

The product is intentionally single-user and serial: one model, one sequence,
and one active inference request.

For the engineering philosophy behind the project, read Ren Wu’s
[PCA³ for the Agentic Era](PCA3_MANIFESTO.md).

## System requirements

- arm64 macOS 26 or later;
- Apple Silicon passing the q36 Metal 4, Metal tensor, argument-buffer, and
  shared-storage capability checks;
- Apple Command Line Tools with a macOS 26 SDK, and Python 3 for HTTP acceptance; and
- sufficient unified memory for the selected budget and context.

M4 16 GB and M5 32 GiB are the library's initial certification machines.
Support is determined by public capability and resource admission rather than
chip-name branching.

The 262,144-token capacity is capacity-qualified but not full-length
inference-certified. The product default is 32,768 tokens.

## Build from source

```sh
make -j4
make check
```

This builds the static library at `build/libq36.a` and links it into
`build/q36-local`. The build uses native macOS frameworks and treats warnings
as errors. No model files or downloads are needed for these commands.
`make check` runs the application self-tests and library fixtures, including
the attention kernel on Metal.

For byte-for-byte comparison, run `make verify-baseline` with Apple Clang
`21.0.0 (clang-2100.1.1.101)` and the macOS 26.5 SDK. The expected executable
hash and deterministic archive hash are in [q36-release.lock](q36-release.lock).
The deterministic archive uses the same object files as the accepted r9
archive with timestamps and ownership fields normalized. Other compiler or SDK
versions can produce different binary hashes. Run the functional checks on the
resulting build.

## Acquire and assemble the matched model release

Download the two GGUFs from the [pinned ggml-org revision](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/tree/3d8df365c4f151fb00629e8d9f2a2b6a4f8b441a).
The download is about 21 GB total. If the filesystem cannot clone the files
when assembling the release, allow another 21 GB for the copies.

```sh
mkdir -p model-artifacts
base=https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/3d8df365c4f151fb00629e8d9f2a2b6a4f8b441a
language=Qwen3.6-35B-A3B-Q4_K_M.gguf
projector=mmproj-Qwen3.6-35B-A3B-Q8_0.gguf

curl -fL -o "model-artifacts/$language.part" "$base/$language" &&
  mv "model-artifacts/$language.part" "model-artifacts/$language" &&
  curl -fL -o "model-artifacts/$projector.part" "$base/$projector" &&
  mv "model-artifacts/$projector.part" "model-artifacts/$projector" &&
  make release MODEL_ARTIFACT_DIRECTORY="$PWD/model-artifacts"
```

`make release` assembles `$PWD/q36-release` using the locally built archive,
header, Metal source, manifest, and notices. It checks the sizes and SHA-256
digests of both GGUFs before it creates a receipt for the installation and
makes the release read-only. To use a different location, set `Q36_RELEASE`
to a new absolute directory under an existing parent. For a copy on another
machine, assemble the release there to generate a local receipt.

Run the model-backed fixtures and neutral HTTP acceptance:

```sh
make model-check
make acceptance
```

Set `Q36_RELEASE` on both commands if the release is in a custom location.
The HTTP acceptance runs on loopback, compares deterministic JSON and SSE
output and usage, and checks overlap rejection, cancellation, and slot reuse.

The optional [16 GiB Apple M4 benchmark](benchmarks/m4/README.md) includes the
pilot results and commands for comparing this release with llama.cpp on the
same Mac.

## Interactive CLI

```sh
./build/q36-local chat \
  --release-dir "$PWD/q36-release" \
  --memory-bytes 10000000000 \
  --context 32768
```

The default memory profile is `shared-machine`. Available profiles are
`conservative`, `shared-machine`, `aggressive`, and `entire-machine`.
An explicit `--memory-bytes` value is never silently reduced.

Use `/help` in the chat session for interactive commands.

## HTTP server

```sh
./build/q36-local serve \
  --release-dir "$PWD/q36-release" \
  --memory-bytes 10000000000 \
  --context 32768 \
  --host 127.0.0.1 \
  --port 8080
```

List models:

```sh
curl http://127.0.0.1:8080/v1/models
```

Create a completion:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.6-35b-a3b-q4-k-m",
    "messages": [{"role": "user", "content": "Explain binary search briefly."}],
    "temperature": 0,
    "max_tokens": 256,
    "reasoning_budget": 96,
    "reasoning_budget_message": "Answer now."
  }'
```

Set `"stream": true` for SSE. Reasoning is emitted in
`reasoning_content`; final text is emitted in `content`. See
[`docs/API.md`](docs/API.md) for the bounded protocol contract.

`serve` defaults to loopback. Binding to `0.0.0.0` exposes an
unauthenticated endpoint to every machine that can reach the port. Use
non-loopback binding only on a trusted network and never expose it directly to
the public internet.

## Package assembly

To install the executable beside a matched release, assemble the release
directly in the package directory, then install the executable.

```sh
package="$PWD/dist/q36-local-package"
mkdir -p "$package"
make release MODEL_ARTIFACT_DIRECTORY="$PWD/model-artifacts" Q36_RELEASE="$package/q36-release"
make package Q36_RELEASE="$package/q36-release" PACKAGE_DIR="$package"
```

The resulting layout is:

```text
q36-local-package/
├── bin/q36-local
└── q36-release/
```

## Deliberate limitations

- One active sequence and one inference request at a time.
- Genuine overlap is rejected with HTTP 429; there is no scheduler or queue.
- HTTP conversation state is supplied by the client on every request.
- Client tool definitions are never executed by the server.
- Remote image URLs are unsupported.
- Authentication, TLS, health endpoints, structured-output enforcement,
  multi-model operation, and distributed execution are outside the current
  product.
- EOS, cancellation, context limits, or the total token limit can end a
  request before visible final-answer text.
- Higher memory budgets depend on current host headroom and can cause macOS
  compression or swap.

## Security and notices

Read the [security policy](SECURITY.md) before deploying the server and the
[matched-release third-party notices](THIRD_PARTY_NOTICES.md) before
redistributing a binary or matched release.

Project software licensing is pending. The model artifacts and third-party
components have their own terms.

# 16 GiB Apple M4 benchmark

This end-to-end benchmark compares pca3-q36-353 r9 and llama.cpp on the same Mac.
It measures time to first visible text, client-observed decode rate, response
completion, and host swap activity across a fixed three-turn conversation.

## Reference pilot

One pair ran on December 1, 2026, on an Apple M4 Mac mini with 16 GiB of
unified memory and macOS 26.6.2 (25G83), on AC power. Both engines used the
same pinned Q4_K_M model and Q8_0 projector and reported an effective
4,096-token context. The q36 engine budget was 8,000,000,000 bytes. llama.cpp
used automatic device placement and its automatic model load mode. Both
completed all three turns. [Pinned artifact manifest](../../release/q36-release-manifest.json) · [llama.cpp v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0)

| Measure | pca3-q36-353 r9 | llama.cpp v1.1.0 |
| --- | ---: | ---: |
| Server ready (s) | 1.84 | 57.44 |
| Turn 1 first visible text (s) | 7.01 | 33.37 |
| Turn 2 first visible text (s) | 12.87 | 70.30 |
| Turn 3 first visible text (s) | 19.09 | 112.00 |
| Turn 1 / 2 / 3 total time (s) | 11.97 / 28.14 / 33.49 | 66.46 / 112.19 / 164.16 |
| Turn 1 / 2 / 3 client decode (tok/s) | 6.86 / 10.03 / 9.52 | 1.18 / 2.60 / 1.18 |
| Turn 1 / 2 / 3 prompt/completion tokens | 65/35, 140/154, 230/138 | 64/39, 143/109, 237/62 |
| Completed turns | 3/3 | 3/3 |
| Cumulative system-wide swapout writes (GiB) | 0 | 64.1 |

Both engines preserved the core facts across turns and applied the date
correction. Both returned three bullets on the first turn, which requested
four. q36 exceeded the requested word count on turn 2, and llama.cpp fell
below it on turn 3. The llama.cpp log suggested `--load-mode none` because
it used CPU tensor placement with mmap. The table describes the single pilot
with automatic placement and load mode. It leaves tuned variants and
repeatability to subsequent runs.

## Prepare the two builds

Use a 16 GiB M4 on AC power, Apple Command Line Tools with a macOS 26 SDK,
Git, CMake, and Python 3. Run each server separately on the benchmark host.
Close other inference workloads and let the host settle after compilation.
Start from the pca3-q36-353 repository root after [assembling the pinned model release](../../README.md#acquire-and-assemble-the-matched-model-release).
Use the same release directory for both engines. When preparing a release on
another Mac, assemble it on the benchmark host to generate its local receipt.

```sh
ROOT=$PWD
BENCH="$ROOT/benchmarks/m4"
RELEASE="$ROOT/q36-release"  # Adjust if you assembled the release elsewhere.
RUN=$(mktemp -d "${TMPDIR:-/tmp}/q36-m4.XXXXXXXX")

make -j4
git clone --depth 1 --branch v1.1.0 https://github.com/ggml-org/llama.cpp.git "$RUN/llama.cpp"
test "$(git -C "$RUN/llama.cpp" rev-parse HEAD)" = 171527522610996f5f0acf12334e185156ca8f44

cmake -S "$RUN/llama.cpp" -B "$RUN/llama-build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=26.0 -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_OPENSSL=OFF -DCMAKE_C_FLAGS=-mcpu=apple-m4 -DCMAKE_CXX_FLAGS=-mcpu=apple-m4
cmake --build "$RUN/llama-build" --target llama-server --parallel 8
LLAMA="$RUN/llama-build/bin/llama-server"

{
  sw_vers
  system_profiler SPHardwareDataType | grep -E 'Model Identifier:|Chip:|Memory:'
  pmset -g batt
  xcrun clang --version
  xcrun --sdk macosx --show-sdk-version
  "$LLAMA" --version
  shasum -a 256 "$ROOT/build/q36-local" "$LLAMA" "$RELEASE/"*.gguf
} > "$RUN/host-and-build.txt" 2>&1
```

Check the commit before using the build. The public tag may report
`1.1.0-dev` due to its default CMake version label. The pilot used Apple Clang
21.0.0 and the macOS 26.5 SDK. With those tools, `make verify-baseline`
checks the exact q36 executable. Compare the GGUF hashes to the pins in
[q36-release.lock](../../q36-release.lock). [llama.cpp server options at v1.1.0](https://github.com/ggml-org/llama.cpp/blob/v1.1.0/tools/server/README.md)

## Run one pair

[The runner](benchmark.py) uses loopback HTTP, verifies effective context,
warms each engine with a short question, then sends the same three measured
requests. Follow-up turns use fixed assistant history. The runner sets greedy
sampling, a 192-token cap, and thinking disabled. For llama.cpp it also sets
Q4_0 KV, Flash Attention, no KV rotation, no speculation, and no prompt cache
reuse. The text workload loads the projector in both engines to match q36's
release configuration.

```sh
run_one() {
  engine=$1
  pair=$2
  case "$engine" in
    q36) server="$ROOT/build/q36-local" ;;
    llama) server="$LLAMA" ;;
    *) return 2 ;;
  esac
  status=0
  caffeinate -i python3 "$BENCH/benchmark.py" --engine "$engine" \
    --server "$server" --release "$RELEASE" --out "$RUN/$pair/$engine" || status=$?
  printf '%s %s exit=%s\n' "$pair" "$engine" "$status"
  sleep 10
}

run_one q36 p1
run_one llama p1
python3 "$BENCH/compare.py" "$RUN/p1"
```

The comparison command prints which turns finished, flags output capped by
the token limit, and shows the paired metrics. Each sample also retains its
launch arguments, server log, request JSON, SSE stream, token usage, and
memory snapshots. Startup includes model load. The runner allows up to 240 s
for readiness and 120 s for a socket operation, and checks a 360 s turn
limit as stream lines arrive.

## Repeat and interpret

Add the following runs for four balanced pairs. Each run starts a fresh
server. macOS file caches can remain warm between processes.

```sh
run_one llama p2
run_one q36 p2
run_one llama p3
run_one q36 p3
run_one q36 p4
run_one llama p4
python3 "$BENCH/compare.py" "$RUN/p1" "$RUN/p2" "$RUN/p3" "$RUN/p4"
```

Compare turns with the same submitted history and context. Keep effective
context, prompt and completion counts, and finish reasons alongside the
numbers. For client decode, the runner divides reported completion tokens
after the first token by elapsed time between the first and last visible
chunks. The rate includes streaming behavior and can vary with answer length.
Swapout writes are cumulative system-wide counters from server launch through
shutdown, including warm-up. `vm.swapusage` separately records swap occupancy.

Use a separate set of pairs for different context, memory, or placement
settings. The runner accepts `--q36-budget` and `--llama-cpu-moe` for those
experiments. Check replies for the requested facts, format, and date
correction before drawing a usability conclusion.

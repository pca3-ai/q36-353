#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: build-static-release.sh MODEL_ARTIFACT_DIRECTORY OUTPUT_DIRECTORY" >&2
    exit 2
fi

source_directory=$1
output_directory=$2
case "$source_directory:$output_directory" in
    /*:/*) ;;
    *) echo "both directories must be absolute" >&2; exit 2 ;;
esac
repository_directory=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
language=Qwen3.6-35B-A3B-Q4_K_M.gguf
projector=mmproj-Qwen3.6-35B-A3B-Q8_0.gguf

mkdir "$output_directory"
# The runtime requires the directory to be read-only. Seal it only after verification.
trap 'rm -rf "$output_directory"' EXIT
trap 'exit 1' HUP INT TERM
mkdir "$output_directory/include" "$output_directory/lib" "$output_directory/LICENSES"
cp "$repository_directory/include/q36.h" "$output_directory/include/q36.h"
cp "$repository_directory/build/libq36.a" "$output_directory/lib/libq36.a"
cp "$repository_directory/kernels/q36_decode.metal" "$output_directory/q36_decode.metal"
cp "$repository_directory/release/q36-release-manifest.json" "$output_directory/q36-release-manifest.json"
cp "$repository_directory/LICENSE" "$output_directory/LICENSE"
cp "$repository_directory/THIRD_PARTY_NOTICES.md" "$output_directory/THIRD_PARTY_NOTICES.md"
cp "$repository_directory/LICENSES/Apache-2.0.txt" "$output_directory/LICENSES/Apache-2.0.txt"
cp "$repository_directory/LICENSES/llama.cpp-MIT.txt" "$output_directory/LICENSES/llama.cpp-MIT.txt"
cp -cL "$source_directory/$language" "$output_directory/$language"
cp -cL "$source_directory/$projector" "$output_directory/$projector"
find "$output_directory" -type f -exec chmod 0444 {} +
# This verifies the manifest and the exact sizes and digests of both GGUFs and Metal source.
"$repository_directory/build/q36-trust-release" "$output_directory"
chmod 0444 "$output_directory/.q36-trust-receipt"
chmod 0555 "$output_directory/include" "$output_directory/lib" "$output_directory/LICENSES"
chmod 0555 "$output_directory"
trap - EXIT HUP INT TERM
